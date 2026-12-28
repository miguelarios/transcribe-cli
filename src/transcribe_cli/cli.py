"""transcribe CLI — modular transcription with pluggable providers."""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import signal
import sys
import threading
import time
from pathlib import Path

import click

from transcribe_cli import __version__
from transcribe_cli.merge import (
    FFMPEG_MISSING,
    MergeError,
    expand_inputs,
    find_ffmpeg,
    has_glob,
    merged_audio,
    plan,
    sources_for,
)


def _is_url(value: str) -> bool:
    return value.startswith("http://") or value.startswith("https://")


# Total seconds --doctor waits for its network checks, however many addresses a
# host resolves to. httpx's own timeout applies to each address and each step, so
# it does not bound the total. This leaves room for a full 10 s step (one dead
# address, or a slow answer) plus DNS, TCP and TLS on a link with 600 ms round trips.
_DOCTOR_NETWORK_LIMIT = 15.0


def _doctor_check_key(api_key: str) -> tuple[str, str]:
    import httpx

    try:
        resp = httpx.get(
            "https://api.assemblyai.com/v2/transcript",
            params={"limit": 1},
            headers={"authorization": api_key},
            timeout=10,
        )
    except httpx.LocalProtocolError:
        # The original message quotes the header value, which is the API key.
        return "warn", ("could not reach AssemblyAI: the API key contains characters "
                        "not allowed in an HTTP header (such as a trailing newline)")
    except Exception as e:  # network unreachable, DNS, timeout, ...
        return "warn", f"could not reach AssemblyAI: {e}"
    if resp.status_code == 200:
        return "pass", "API key accepted by AssemblyAI"
    if resp.status_code == 401:
        return "fail", "API key rejected by AssemblyAI (401)"
    return "warn", f"unexpected response from AssemblyAI: {resp.status_code}"


def _doctor_check_update() -> tuple[str, str]:
    import httpx

    try:
        resp = httpx.get("https://pypi.org/pypi/transcriber-cli/json", timeout=10)
        latest = resp.json()["info"]["version"]
    except Exception as e:
        return "warn", f"could not check PyPI for updates: {e}"
    if str(latest) == __version__:
        return "pass", f"up to date ({__version__})"
    return "warn", f"update available: {__version__} -> {latest}"


def _start_check(func, *args) -> tuple[threading.Thread, list[tuple[str, str]]]:
    """Run func in the background; its result is appended to the returned list."""
    result: list[tuple[str, str]] = []
    # Daemon, so a check that is still hanging cannot hold up process exit.
    thread = threading.Thread(target=lambda: result.append(func(*args)), daemon=True)
    thread.start()
    return thread, result


def _run_doctor(api_key: str | None, fmt: str, offline: bool) -> int:
    """Diagnose setup/environment issues. Returns process exit code."""
    from transcribe_cli.providers import list_providers as _list

    checks: list[dict] = []

    def check(name: str, status: str, message: str):
        checks.append({"name": name, "status": status, "message": message})
        if fmt != "json":
            click.echo(f"[{status:>4}] {name}: {message}")

    # API key present
    if api_key:
        check("api_key", "pass", "API key found")
    else:
        check("api_key", "fail",
              "No API key. Set ASSEMBLYAI_API_KEY env var or pass --api-key.")

    # SDK installed
    try:
        import assemblyai

        sdk_version = getattr(assemblyai, "__version__", "unknown")
        check("sdk", "pass", f"assemblyai SDK {sdk_version} installed")
    except ImportError:
        check("sdk", "fail", "assemblyai SDK not installed")

    # ffmpeg (only needed to merge several recordings)
    try:
        find_ffmpeg()
        check("ffmpeg", "pass", "ffmpeg found (needed only to merge several files)")
    except MergeError:
        check("ffmpeg", "warn", FFMPEG_MISSING)

    # Providers registered and available
    available = [p["name"] for p in _list() if p["available"]]
    if available:
        check("providers", "pass", f"available: {', '.join(available)}")
    else:
        check("providers", "fail", "no providers available")

    # Network checks
    if offline:
        check("key_valid", "skip", "skipped (--offline)")
        check("update", "skip", "skipped (--offline)")
    else:
        # Import before the clock starts, and once rather than in both threads.
        import httpx  # noqa: F401

        deadline = time.monotonic() + _DOCTOR_NETWORK_LIMIT
        key_check = _start_check(_doctor_check_key, api_key) if api_key else None
        update_check = _start_check(_doctor_check_update)

        def report(name: str, started, on_timeout: str):
            thread, result = started
            thread.join(max(0.0, deadline - time.monotonic()))
            check(name, *(result[0] if result else ("warn", on_timeout)))

        if key_check:
            report("key_valid", key_check, "could not reach AssemblyAI: timed out")
        else:
            check("key_valid", "skip", "skipped (no API key)")
        report("update", update_check, "could not check PyPI for updates: timed out")

    summary = {
        "passed": sum(1 for c in checks if c["status"] == "pass"),
        "warned": sum(1 for c in checks if c["status"] == "warn"),
        "failed": sum(1 for c in checks if c["status"] == "fail"),
        "skipped": sum(1 for c in checks if c["status"] == "skip"),
    }
    ok = summary["failed"] == 0

    if fmt == "json":
        click.echo(json.dumps(
            {"ok": ok, "summary": summary, "checks": checks}, indent=2))
    else:
        click.echo(
            f"\n{summary['passed']} passed, {summary['warned']} warned, "
            f"{summary['failed']} failed, {summary['skipped']} skipped"
        )
    return 0 if ok else 1


def _transcribe_merged(provider, inputs, order, options, multichannel, verbose, merged_from):
    """Merge several recordings into one temp file, transcribe it, delete it.

    Fills the list ``merged_from`` before the upload, so that it can be reported
    if the run fails: only this run knows where each file starts.
    """
    ffmpeg, ffprobe = find_ffmpeg()
    items = plan(inputs, order, ffprobe)
    sources = sources_for(items)
    merged_from += [s.to_dict() for s in sources]
    if verbose:
        click.echo(f"Merging {len(items)} files ({order} order):", err=True)
        for s in sources:
            click.echo(f"  {_fmt_offset(s.start)}  {s.file}", err=True)
    with merged_audio(items, ffmpeg=ffmpeg, channels=2 if multichannel else 1) as merged:
        if verbose:
            click.echo("Transcribing merged audio...", err=True)
        result = provider.timed_transcribe(merged, **options)
    result.metadata["merged_from"] = merged_from
    return result


def _fmt_offset(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


AGENT_EPILOG = """\b
Note for AI/LLM agents:
  Use -f json for structured output (errors also emit JSON on stdout), or
  -f ndjson for one JSON object per segment (stream/grep-friendly).
  Use --summary to keep context small: prints metadata JSON (word/token counts,
  speakers, duration) and writes the full transcript to a file instead of stdout.
  Pair --summary with -o <path> to control where the transcript lands.
  Use --dry-run to validate flags and preview the resolved provider config
  as JSON without an API key, network, or credits.
  Use --doctor [-f json] [--offline] to diagnose setup (API key, SDK, network).
  Use --progress-jsonl [path] for JSONL progress events (long jobs are not hung).
  If a run fails after the upload, do not start over: stderr (and the -f json
  error, as transcript_id and resume) gives a --from-id command that fetches the
  result without a new job. Also use --from-id <id> -f <fmt> for another format.
  Transcript goes to stdout; progress/timing (-v) goes to stderr.
  Exit codes: 0 success, 1 error, 130 interrupted (143 SIGTERM, 129 SIGHUP).
  Set ASSEMBLYAI_API_KEY env var instead of passing --api-key.
  Use --list-providers -f json to discover available providers.
  Several files, a folder or a glob are merged (ffmpeg) and transcribed as one;
  -f json metadata.merged_from gives each file's start/end in the transcript.
"""


# Options that make sense with --from-id. The rest only affect a new job.
FROM_ID_OPTIONS = {
    "from_id", "api_key", "output_format", "output", "summary_mode",
    "channel_names", "progress_jsonl", "verbose",
}


def _check_from_id_usage(ctx: click.Context):
    """Reject arguments that --from-id would otherwise silently ignore."""
    if ctx.params["audio"]:
        raise click.UsageError("Give either AUDIO or --from-id, not both.")
    extra = [
        p.opts[-1] for p in ctx.command.params
        if p.name not in FROM_ID_OPTIONS
        and ctx.get_parameter_source(p.name) is click.core.ParameterSource.COMMANDLINE
    ]
    if extra:
        raise click.UsageError(
            f"Cannot use {', '.join(extra)} with --from-id: "
            "it only applies when a new job is submitted."
        )


def _check_writable(path: str, option: str):
    """Fail before a paid job if path can't be written, without touching it."""
    target = Path(path)
    problem = None
    try:
        target.stat()
        if target.is_dir():
            problem = "it is a directory"
        elif not os.access(target, os.W_OK):
            problem = "permission denied"
    except FileNotFoundError:
        parent = Path(os.path.realpath(target)).parent
        if not parent.is_dir():
            problem = f"no such directory: {parent}"
        elif not os.access(parent, os.W_OK | os.X_OK):
            problem = f"directory is not writable: {parent}"
    except OSError as e:
        problem = e.strerror
    if problem:
        raise click.UsageError(f"Cannot write {option} {path}: {problem}")


def _exit_on_termination():
    """Turn SIGTERM and SIGHUP into SystemExit, so that the job id is reported."""
    def _exit(signum, _frame):
        raise SystemExit(128 + signum)

    for name in ("SIGTERM", "SIGHUP"):  # Windows has no SIGHUP
        signum = getattr(signal, name, None)
        # Leave ignored signals alone: nohup ignores SIGHUP
        if signum is not None and signal.getsignal(signum) is signal.SIG_DFL:
            with contextlib.suppress(ValueError):  # not in the main thread
                signal.signal(signum, _exit)


def _resume_command(job_id, fmt, output, summary_mode, channel_names) -> str:
    """The command that fetches job_id with this run's output options."""
    cmd = ["transcribe", "--from-id", job_id]
    if fmt != "text":
        cmd += ["-f", fmt]
    if output:
        cmd += ["-o", output]
    if summary_mode:
        cmd.append("--summary")
    for name in channel_names:
        cmd += ["--channel-names", name]
    return shlex.join(cmd)


def _jsonable(obj):
    """JSON serializer for SDK objects (enums, pydantic models)."""
    if hasattr(obj, "dict"):
        return obj.dict()
    if hasattr(obj, "value"):
        return obj.value
    return str(obj)


def _format_content(result, fmt: str) -> str:
    """Render a TranscriptionResult in the requested output format."""
    if fmt == "json":
        return json.dumps(result.to_dict(), indent=2, ensure_ascii=False)
    if fmt == "ndjson":
        return result.to_ndjson()
    if fmt == "srt":
        return result.to_srt()
    if fmt == "vtt":
        return result.to_vtt()
    return result.to_text()


def _emit_result(result, fmt: str, output: str | None, verbose: bool):
    """Format and write the transcription result."""
    content = _format_content(result, fmt)

    if output:
        Path(output).write_text(content, encoding="utf-8")
        if verbose:
            click.echo(f"Written to {output}", err=True)
    else:
        click.echo(content)

    if verbose:
        model = result.metadata.get("speech_model_used")
        click.echo(
            f"[{result.provider}"
            + (f" {model}" if model else "")
            + "] "
            f"{result.elapsed_seconds:.1f}s elapsed"
            + (f", {result.duration_seconds:.0f}s audio" if result.duration_seconds else "")
            + (f", {result.language}" if result.language else ""),
            err=True,
        )


@click.command(context_settings={"help_option_names": ["-h", "--help"]},
               epilog=AGENT_EPILOG)
@click.argument("audio", nargs=-1)
@click.option("--from-id", default=None, metavar="ID",
              help="Fetch an existing transcript by id instead of submitting AUDIO: "
                   "no upload, no new job. Waits if it is still processing.")
@click.option("--api-key", default=None, envvar="ASSEMBLYAI_API_KEY",
              help="AssemblyAI API key.  [env: ASSEMBLYAI_API_KEY]")
@click.option("-f", "--format", "output_format",
              type=click.Choice(["text", "json", "ndjson", "srt", "vtt"]),
              default="text", show_default=True,
              help="Output format.")
@click.option("-o", "--output", type=click.Path(), default=None,
              help="Write output to file instead of stdout.")
@click.option("--summary", "summary_mode", is_flag=True, default=False,
              help="Output metadata summary only; save full transcript to temp file.")
# Speaker/Diarization
@click.option("--speaker-labels", is_flag=True, default=False, show_default=True,
              help="Enable speaker diarization. [API: speaker_labels]")
@click.option("--speakers-expected", type=click.IntRange(min=1), default=None,
              help="Exact number of speakers. [API: speakers_expected]")
@click.option("--min-speakers", type=click.IntRange(min=1), default=None,
              help="Min speakers (use with --max-speakers). [API: speaker_options.min_speakers_expected]")
@click.option("--max-speakers", type=click.IntRange(min=1), default=None,
              help="Max speakers (use with --min-speakers). [API: speaker_options.max_speakers_expected]")
@click.option("--speaker-id-type", type=click.Choice(["role", "name"]), default=None,
              help="Speaker identification mode. [API: speech_understanding.speaker_identification.speaker_type]")
@click.option("--speaker-names", multiple=True,
              help="Known speaker names/roles (repeatable, 35 char max). [API: speech_understanding.speaker_identification.known_values]")
# Analysis
@click.option("--entities", is_flag=True, default=False, show_default=True,
              help="Detect names, locations, dates, etc. [API: entity_detection]")
@click.option("--sentiment", is_flag=True, default=False, show_default=True,
              help="Sentiment analysis per utterance. [API: sentiment_analysis]")
@click.option("--topics", is_flag=True, default=False, show_default=True,
              help="IAB topic detection. [API: iab_categories]")
@click.option("--auto-chapters", is_flag=True, default=False, show_default=True,
              help="Generate chapters with headlines. [API: speech_understanding.summarization]")
@click.option("--summarize", is_flag=True, default=False, show_default=True,
              help="Generate a summary of each topic. [API: speech_understanding.summarization]")
@click.option("--summary-model",
              type=click.Choice(["informative", "conversational", "catchy"]),
              default="informative",
              help="No effect: AssemblyAI retired it. Kept so existing commands still run.")
@click.option("--summary-type",
              type=click.Choice(["bullets", "bullets_verbose", "gist", "headline", "paragraph"]),
              default="bullets", show_default=True,
              help="Summary format (use with --summarize). bullets_verbose is now the "
                   "same as paragraph; gist and headline give one headline per topic.")
@click.option("--content-safety", is_flag=True, default=False, show_default=True,
              help="Enable content moderation. [API: content_safety]")
# Language
@click.option("--language", default=None,
              help="Language code (e.g., 'en_us'). Default: detected automatically. [API: language_code]")
@click.option("--language-detection", is_flag=True, default=False, show_default=True,
              help="Auto-detect language. [API: language_detection]")
# Advanced
@click.option("--prompt", default=None,
              help="Context prompt for transcription. [API: prompt]")
@click.option("--multichannel", is_flag=True, default=False, show_default=True,
              help="Enable multichannel transcription. [API: multichannel]")
@click.option("--channel-names", multiple=True,
              help="Map channel numbers to names (repeatable, order = channel number). "
                   "E.g., --channel-names Miguel --channel-names Justin")
@click.option("--redact-pii", is_flag=True, default=False, show_default=True,
              help="Redact PII from transcript. [API: redact_pii]")
@click.option("--redact-policies", multiple=True,
              help="PII policies to redact (repeatable, use with --redact-pii). "
                   "E.g., person_name, phone_number, email_address, location. "
                   "Defaults to a common-PII set. [API: redact_pii_policies]")
@click.option("--filter-profanity", is_flag=True, default=False, show_default=True,
              help="Filter profanity. [API: filter_profanity]")
@click.option("--disfluencies", is_flag=True, default=False, show_default=True,
              help="Include filler words (um, uh). [API: disfluencies]")
@click.option("--keyterms", multiple=True,
              help="Domain-specific terms to boost (repeatable). [API: keyterms_prompt]")
@click.option("--no-punctuate", is_flag=True, default=False,
              help="Disable auto punctuation. [API: punctuate=false]")
@click.option("--no-format-text", is_flag=True, default=False,
              help="Disable text formatting. [API: format_text=false]")
# Model
@click.option("--speech-model", "speech_models", multiple=True,
              help="Speech model(s) in priority order (repeatable). Default: "
                   "assemblyai-stt-3-7 with universal-2 fallback for languages "
                   "it doesn't cover. "
                   "[API: speech_models]")
@click.option("--temperature", type=click.FloatRange(0.0, 1.0), default=None,
              help="Decoding temperature 0.0-1.0 (newer models only). [API: temperature]")
@click.option("--medical", is_flag=True, default=False,
              help="Medical Mode: better accuracy on medical terms (EN, ES, DE, FR). "
                   "[API: domain=medical-v1]")
@click.option("--remove-audio-tags", is_flag=True, default=False,
              help="Strip [laughter], [music] and other bracketed tags from the transcript. "
                   "[API: remove_audio_tags=all]")
# Several files
@click.option("--order", type=click.Choice(["name", "time", "given"]), default="name",
              show_default=True,
              help="Order for several files or a folder: name (natural sort, so 2 comes "
                   "before 10), time (recording time from the file's metadata, else "
                   "modified time), or given (the order you typed them).")
# Meta
@click.option("--progress-jsonl", "progress_jsonl",
              is_flag=False, flag_value="-", default=None,
              help="Emit progress events as JSONL. Bare flag writes to stderr; "
                   "pass a path to write to a file instead.")
@click.option("--dry-run", is_flag=True, default=False,
              help="Print the resolved provider config as JSON and exit without "
                   "transcribing. No API key or network needed.")
@click.option("--doctor", is_flag=True, default=False,
              help="Diagnose setup issues (API key, SDK, connectivity) and exit. "
                   "Combine with -f json for structured output.")
@click.option("--offline", is_flag=True, default=False,
              help="Skip network checks (use with --doctor).")
@click.option("--list-providers", is_flag=True, default=False,
              help="List available transcription providers and exit.")
@click.option("-v", "--verbose", is_flag=True, default=False,
              help="Show progress and timing info on stderr.")
@click.version_option(__version__, "-V", "--version")
def cli(
    audio,
    from_id,
    api_key,
    output_format,
    output,
    summary_mode,
    speaker_labels,
    speakers_expected,
    min_speakers,
    max_speakers,
    speaker_id_type,
    speaker_names,
    entities,
    sentiment,
    topics,
    auto_chapters,
    summarize,
    summary_model,
    summary_type,
    content_safety,
    language,
    language_detection,
    prompt,
    multichannel,
    channel_names,
    redact_pii,
    redact_policies,
    filter_profanity,
    disfluencies,
    keyterms,
    no_punctuate,
    no_format_text,
    speech_models,
    temperature,
    medical,
    remove_audio_tags,
    order,
    progress_jsonl,
    dry_run,
    doctor,
    offline,
    list_providers,
    verbose,
):
    """Transcribe audio files using AssemblyAI.

    \b
    AUDIO can be a local file path or a URL to an audio/video file.
    Give several files, a folder or a glob to merge them with ffmpeg
    and transcribe them as one recording.

    \b
    Examples:
        transcribe interview.mp3
        transcribe meeting.wav --speaker-labels
        transcribe call.m4a -f json | jq '.text'
        transcribe lecture.mp3 -f srt -o lecture.srt
        transcribe https://example.com/audio.mp3
        transcribe part1.m4a part2.m4a part3.m4a --speaker-labels --medical
        transcribe ~/Recordings/checkup/ --order time
        transcribe --from-id <transcript id> -f srt
    """
    # -- Doctor mode --
    if doctor:
        sys.exit(_run_doctor(api_key, output_format, offline))

    # -- List providers mode --
    if list_providers:
        from transcribe_cli.providers import list_providers as _list

        providers = _list(quick=True)
        if output_format == "json":
            click.echo(json.dumps(providers, indent=2))
        else:
            for p in providers:
                status = "+" if p["available"] else "-"
                click.echo(f"  {status} {p['name']}")
        return

    # -- Validate input --
    if from_id is not None:
        _check_from_id_usage(click.get_current_context())
    elif not audio:
        # Bare invocation: show full help (with agent note) instead of an error
        ctx = click.get_current_context()
        click.echo(ctx.get_help())
        ctx.exit(0)

    # Validate speaker options (before file check so tests can use fake paths)
    if speakers_expected and (min_speakers or max_speakers):
        raise click.UsageError(
            "Cannot use --speakers-expected with --min-speakers/--max-speakers. "
            "Use one or the other."
        )
    if bool(min_speakers) != bool(max_speakers):
        raise click.UsageError(
            "Must specify both --min-speakers and --max-speakers together."
        )

    resume_channel_names = channel_names
    # prompt and keyterms_prompt can't be combined on pre-recorded audio;
    # the API rejects the request, so fail before uploading.
    if prompt and keyterms:
        raise click.UsageError(
            "--prompt and --keyterms can't be used together. "
            "Put the terms in your --prompt instead, or drop --prompt."
        )

    # temperature and remove_audio_tags don't exist on universal-2. Refuse
    # them when it is the only model that can run, instead of letting the
    # API drop them silently.
    if (temperature is not None or remove_audio_tags):
        if list(speech_models) == ["universal-2"]:
            raise click.UsageError(
                "--temperature and --remove-audio-tags aren't supported on universal-2."
            )

    # The API documents both as needing punctuation, and would only say so
    # after the whole upload
    if no_punctuate:
        for flag, used in (("--speaker-labels", speaker_labels), ("--sentiment", sentiment)):
            if used:
                raise click.UsageError(f"{flag} needs punctuation. Drop --no-punctuate.")

    # Validate channel-names for multichannel-only mode (no speaker diarization)
    if multichannel and not speaker_labels and not speakers_expected:
        if channel_names and len(channel_names) != 2:
            raise click.UsageError(
                "--multichannel expects exactly 2 channel names (left and right). "
                f"Got {len(channel_names)}."
            )
        if not channel_names:
            from transcribe_cli.base import DEFAULT_CHANNEL_NAMES

            channel_names = DEFAULT_CHANNEL_NAMES

    # Several files, a folder or a glob are merged into one recording.
    merge = from_id is None and (len(audio) > 1 or (not _is_url(audio[0]) and (
        Path(audio[0]).expanduser().is_dir()
        or (has_glob(audio[0]) and not Path(audio[0]).exists())
    )))
    if merge and any(_is_url(a) for a in audio):
        raise click.UsageError(
            "URLs can't be merged with other inputs. Download them first, "
            "or transcribe the URL on its own."
        )
    if merge:
        try:
            audio = [str(p) for p in expand_inputs(audio)]
        except MergeError as e:
            raise click.UsageError(str(e))
    elif from_id is None:
        audio = audio[0]
        # Validate file exists (skip for URLs)
        if not _is_url(audio) and not Path(audio).exists():
            raise click.UsageError(f"File not found: {audio}")

    options = {
        "language": language,
        "speaker_labels": speaker_labels,
        "speakers_expected": speakers_expected,
        "min_speakers": min_speakers,
        "max_speakers": max_speakers,
        "speaker_id_type": speaker_id_type,
        "speaker_names": list(speaker_names) if speaker_names else None,
        "sentiment": sentiment,
        "entities": entities,
        "topics": topics,
        "auto_chapters": auto_chapters,
        "summarize": summarize,
        "summary_model": summary_model,
        "summary_type": summary_type,
        "content_safety": content_safety,
        "multichannel": multichannel,
        "channel_names": list(channel_names) if channel_names else None,
        "redact_pii": redact_pii,
        "redact_policies": list(redact_policies) if redact_policies else None,
        "filter_profanity": filter_profanity,
        "disfluencies": disfluencies,
        "prompt": prompt,
        "keyterms": list(keyterms) if keyterms else None,
        "punctuate": not no_punctuate,
        "format_text": not no_format_text,
        "language_detection": language_detection,
        "speech_models": list(speech_models) if speech_models else None,
        "temperature": temperature,
        "medical": medical,
        "remove_audio_tags": remove_audio_tags,
    }

    # -- Dry-run mode: resolve and print the config, no API key or network --
    if dry_run:
        from transcribe_cli.providers.assemblyai import AssemblyAIProvider

        config = AssemblyAIProvider.build_config_kwargs(**options)
        if redact_policies:  # the only free-form values the SDK checks
            try:
                AssemblyAIProvider.check_config(config)
            except ValueError as e:
                if output_format in ("json", "ndjson"):
                    click.echo(json.dumps({"error": str(e)}))
                else:
                    click.echo(f"Error: {e}", err=True)
                sys.exit(1)
        payload = {"provider": "assemblyai", "audio": audio, "config": config}
        if merge:
            # Probe when ffmpeg is installed (real durations and recording
            # times); otherwise still show the order and warn.
            try:
                _, ffprobe = find_ffmpeg()
                ffmpeg_ok = True
            except MergeError:
                ffprobe, ffmpeg_ok = None, False
            try:
                items = plan(audio, order, ffprobe)
            except MergeError as e:
                raise click.UsageError(str(e))
            payload["audio"] = [str(i.path) for i in items]
            payload["merge"] = {
                "order": order,
                "ffmpeg_found": ffmpeg_ok,
                "sources": [s.to_dict() for s in sources_for(items)] if ffmpeg_ok else None,
            }
        click.echo(json.dumps(payload, indent=2, ensure_ascii=False, default=_jsonable))
        return

    # Progress events as JSONL to stderr ("-") or a file
    if progress_jsonl:
        def _emit_progress(event: dict):
            line = json.dumps(event, ensure_ascii=False)
            if progress_jsonl == "-":
                click.echo(line, err=True)
            else:
                with open(progress_jsonl, "a", encoding="utf-8") as f:
                    f.write(line + "\n")

        options["progress_callback"] = _emit_progress

    if merge:
        try:
            find_ffmpeg()
        except MergeError as e:
            raise click.UsageError(str(e))

    # Validate API key
    if not api_key:
        raise click.UsageError(
            "AssemblyAI API key required.\n"
            "Set ASSEMBLYAI_API_KEY env var or pass --api-key <key>"
        )

    if output:
        _check_writable(output, "--output")
    if progress_jsonl and progress_jsonl != "-":
        _check_writable(progress_jsonl, "--progress-jsonl")

    # -- Transcribe --
    provider = None
    merged_from: list[dict] = []

    def _report_failure(message: str, prefix: str = ""):
        """Report an error and, if a job exists, how to get its result."""
        error = {"error": message}
        job_id = getattr(provider, "job_id", None)
        if isinstance(job_id, str):
            error["transcript_id"] = job_id
            error["resume"] = _resume_command(
                job_id, output_format, output, summary_mode, resume_channel_names
            )
            if merged_from:  # --from-id can't know this
                error["merged_from"] = merged_from
        if output_format in ("json", "ndjson"):
            with contextlib.suppress(OSError):  # stdout may be gone; stderr may not
                click.echo(json.dumps(error))
        else:
            click.echo(prefix + message, err=True)
            if "merged_from" in error:
                click.echo("Merged files, by where they start in the transcript:", err=True)
                for source in merged_from:
                    click.echo(f"  {_fmt_offset(source['start'])}  {source['file']}", err=True)
        if "resume" in error:
            source = click.get_current_context().get_parameter_source("api_key")
            key_note = (
                " (add your --api-key)" if source is click.core.ParameterSource.COMMANDLINE else ""
            )
            click.echo(
                f"Transcript id: {job_id}\n"
                f"Get the result without uploading or paying again{key_note}:\n"
                f"  {error['resume']}",
                err=True,
            )

    _exit_on_termination()
    try:
        from transcribe_cli.providers import get_provider

        if verbose:
            click.echo("Loading AssemblyAI provider...", err=True)

        provider = get_provider("assemblyai", api_key=api_key)

        if from_id is not None:
            if verbose:
                click.echo(f"Fetching transcript {from_id}...", err=True)
            result = provider.timed_fetch(from_id, **options)
        elif merge:
            result = _transcribe_merged(
                provider, audio, order, options, multichannel, verbose, merged_from
            )
        else:
            if verbose:
                source = Path(audio).name if not _is_url(audio) else audio
                click.echo(f"Transcribing {source}...", err=True)
                options["log_callback"] = lambda message: click.echo(message, err=True)
            result = provider.timed_transcribe(audio, **options)

        if summary_mode:
            # Format the transcript content for the output file
            content = _format_content(result, output_format) if output else None
            click.echo(json.dumps(result.to_summary(output_path=output, output_content=content), indent=2))
        else:
            _emit_result(result, output_format, output, verbose)

    except BrokenPipeError:
        raise  # e.g. piped to head; click exits quietly
    except (ValueError, RuntimeError, OSError) as e:  # MergeError is a RuntimeError
        _report_failure(str(e), prefix="Error: ")
        sys.exit(1)
    except (KeyboardInterrupt, SystemExit) as e:
        _report_failure("Interrupted.", prefix="\n")
        sys.exit(getattr(e, "code", 130))
    except Exception as e:
        # A bug, so keep the traceback, but don't lose the paid result
        _report_failure(f"Unexpected error: {type(e).__name__}")
        raise


if __name__ == "__main__":
    cli()
