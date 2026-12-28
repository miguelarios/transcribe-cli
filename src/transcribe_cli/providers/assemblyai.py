"""AssemblyAI provider — cloud transcription with full feature support."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from importlib.util import find_spec
from pathlib import Path

from transcribe_cli.base import (
    DEFAULT_CHANNEL_NAMES,
    Segment,
    TranscriptionProvider,
    TranscriptionResult,
)
from transcribe_cli.providers import register
from transcribe_cli.video import audio_track

# Default PII policies when --redact-pii is enabled without explicit policies.
# The API requires redact_pii_policies whenever redact_pii is true; this set
# mirrors AssemblyAI's contact-center example.
DEFAULT_REDACT_POLICIES = [
    "person_name",
    "phone_number",
    "email_address",
    "account_number",
    "us_social_security_number",
    "credit_card_number",
    "credit_card_cvv",
    "credit_card_expiration",
    "date_of_birth",
]

# Default speech models. AssemblyAI-STT-3.7 is the current recommended
# pre-recorded model (32 languages); listing universal-2 second makes the API
# fall back to it for the other ~67 languages instead of failing. Setting this
# explicitly also pins behavior: requests that omit speech_models follow the
# account's default, which AssemblyAI changes over time.
# https://www.assemblyai.com/docs/getting-started/model-versions-and-deprecations
DEFAULT_SPEECH_MODELS = ["assemblyai-stt-3-7", "universal-2"]

# --summarize and --auto-chapters both use Summarization under Speech
# Understanding. AssemblyAI retired the summarization, summary_model and
# auto_chapters parameters on 2026-10-20; requests using them are rejected.
# The new feature has two formats, so map the retired ones as its guide says.
# https://www.assemblyai.com/docs/speech-understanding/migration-guides/summarization
SUMMARY_TYPES = {
    "bullets": "bullets",
    "bullets_verbose": "paragraph",
    "paragraph": "paragraph",
    "gist": "bullets",
    "headline": "bullets",
}

MEDICAL_DOMAIN = "medical-v1"


class _LazySDK:
    """Import the assemblyai SDK on first use; it is slow to load."""

    def __getattr__(self, name):
        import assemblyai

        return getattr(assemblyai, name)


aai = _LazySDK()

# Options that add something to the rendered result
RENDER_OPTIONS = (
    "speaker_labels", "multichannel", "sentiment_analysis", "entity_detection",
    "iab_categories", "content_safety",
)

PENDING_STATUSES = ("queued", "processing")

# Seconds to wait before each retry of a failed GET. The count restarts after
# every success, so a long job survives any number of separate short drops.
RETRY_DELAYS = (1, 2, 4, 8, 16)
# Give up, rather than retry too early, if the server asks for longer than this.
MAX_RETRY_AFTER = 60


def _is_transient(error: Exception) -> bool:
    import httpx
    from assemblyai.types import AssemblyAIError

    if isinstance(error, AssemblyAIError):
        status = error.status_code or 0
        return status == 429 or status >= 500
    # Protocol errors on our side, such as a malformed API key, never heal
    return isinstance(error, httpx.TransportError) and not isinstance(
        error, (httpx.LocalProtocolError, httpx.UnsupportedProtocol)
    )


def _retry_after(response) -> float:
    """Seconds requested by a Retry-After header (number or HTTP date), else 0."""
    value = response.headers.get("retry-after", "") if response is not None else ""
    if value.isdecimal():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return 0.0
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


@register
class AssemblyAIProvider(TranscriptionProvider):
    """Cloud transcription via AssemblyAI.

    Supports speaker diarization, sentiment analysis, entity detection,
    auto chapters, summarization, topic detection, and more.

    API reference: https://www.assemblyai.com/docs/api-reference/transcripts/submit
    """

    name = "assemblyai"

    # Smaller files upload about as fast as the key check answers
    _KEY_CHECK_MIN_BYTES = 1_000_000
    _KEY_CHECK_TIMEOUT_SECONDS = 3.0

    def __init__(self, *, api_key: str | None = None, **kwargs):
        self.api_key = api_key or os.environ.get("ASSEMBLYAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "AssemblyAI API key required. Set ASSEMBLYAI_API_KEY env var "
                "or pass --api-key <key>"
            )

    @staticmethod
    def check_config(config_kwargs: dict) -> None:
        """Raise ValueError if the SDK would refuse to build this request.

        The SDK itself only finds out after uploading the whole file.
        """
        try:
            config = aai.TranscriptionConfig(**config_kwargs)
            aai.types.TranscriptRequest(
                audio_url="https://example.com/audio", **config.raw.dict(exclude_none=True)
            )
        except ValueError as e:
            if not hasattr(e, "errors"):
                raise
            problems: dict[str, list[str]] = {}
            for error in e.errors():
                field, *path = error["loc"]
                value = config_kwargs.get(field)
                if path and isinstance(value, list):
                    value = value[path[0]]
                allowed = error.get("ctx", {}).get("enum_values")
                reason = (
                    f"choose from {', '.join(v.value for v in allowed)}"
                    if allowed else error["msg"]
                )
                problems.setdefault(f"{field}: {reason}", []).append(repr(value))
            raise ValueError("; ".join(
                f"Invalid value {', '.join(values)} for {problem}"
                for problem, values in problems.items()
            )) from e

    def _check_before_upload(self, audio_path: str | Path, options: dict) -> None:
        """Catch a bad option or a rejected API key before a long upload."""
        self.check_config(self.build_config_kwargs(**options))

        try:
            if os.path.getsize(audio_path) < self._KEY_CHECK_MIN_BYTES:
                return
        except OSError:  # a URL, or a file the upload will report on
            return

        aai.settings.api_key = self.api_key
        status = None
        try:
            # The client that uploads, so the connection is reused. No transcript
            # is that old, so the list is empty.
            with aai.Client.get_default().http_client.stream(
                "GET",
                "/v2/transcript",
                params={"limit": 1, "created_on": "1970-01-01"},
                timeout=self._KEY_CHECK_TIMEOUT_SECONDS,
            ) as response:
                status = response.status_code
                # Reading to the end keeps the connection open. After an error,
                # leave it unread: the upload then gets a new one, as without this.
                if status == 200:
                    response.read()
        except Exception:
            pass  # only a clear 401 counts; the upload reports any real problem
        if status == 401:
            raise RuntimeError("API key rejected by AssemblyAI (401)")

    @classmethod
    def build_config_kwargs(
        cls,
        *,
        language: str | None = None,
        speaker_labels: bool = False,
        speakers_expected: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        speaker_id_type: str | None = None,
        speaker_names: list[str] | None = None,
        sentiment: bool = False,
        entities: bool = False,
        topics: bool = False,
        auto_chapters: bool = False,
        summarize: bool = False,
        summary_type: str = "bullets",
        content_safety: bool = False,
        multichannel: bool = False,
        redact_pii: bool = False,
        redact_policies: list[str] | None = None,
        filter_profanity: bool = False,
        disfluencies: bool = False,
        prompt: str | None = None,
        keyterms: list[str] | None = None,
        punctuate: bool = True,
        format_text: bool = True,
        language_detection: bool = False,
        speech_models: list[str] | None = None,
        temperature: float | None = None,
        medical: bool = False,
        remove_audio_tags: bool = False,
        **kwargs,
    ) -> dict:
        """Resolve CLI options into AssemblyAI TranscriptionConfig kwargs.

        Classmethod so callers (e.g. --dry-run) can resolve the config
        without an API key. Unknown kwargs are ignored.
        """
        config_kwargs: dict = {
            "speaker_labels": speaker_labels,
            "sentiment_analysis": sentiment,
            "entity_detection": entities,
            "iab_categories": topics,
            "content_safety": content_safety,
            "multichannel": multichannel,
            "redact_pii": redact_pii,
            "filter_profanity": filter_profanity,
            "disfluencies": disfluencies,
            "punctuate": punctuate,
            "format_text": format_text,
        }

        # Detection is the API's default without a language. Sending false
        # without one is an error, so only ever send true.
        if language_detection:
            config_kwargs["language_detection"] = True

        if speech_models:
            config_kwargs["speech_models"] = list(speech_models)
        else:
            config_kwargs["speech_models"] = list(DEFAULT_SPEECH_MODELS)

        if temperature is not None:
            config_kwargs["temperature"] = temperature

        if medical:
            config_kwargs["domain"] = MEDICAL_DOMAIN

        if remove_audio_tags:
            config_kwargs["remove_audio_tags"] = "all"

        if redact_pii:
            # The API rejects redact_pii=true without policies
            config_kwargs["redact_pii_policies"] = redact_policies or DEFAULT_REDACT_POLICIES

        if language and not language_detection:
            config_kwargs["language_code"] = language

        if speakers_expected:
            config_kwargs["speakers_expected"] = speakers_expected

        if min_speakers and max_speakers:
            config_kwargs["speaker_options"] = aai.SpeakerOptions(
                min_speakers_expected=min_speakers,
                max_speakers_expected=max_speakers,
            )

        if prompt:
            config_kwargs["prompt"] = prompt

        if keyterms:
            config_kwargs["keyterms_prompt"] = keyterms

        # Speech understanding: the API shape requires a "request" wrapper.
        # Speaker identification also needs speaker_labels enabled.
        understanding: dict = {}
        if speaker_id_type and speaker_names:
            config_kwargs["speaker_labels"] = True
            understanding["speaker_identification"] = {
                "speaker_type": speaker_id_type,
                "known_values": speaker_names,
            }
        if summarize or auto_chapters:
            understanding["summarization"] = {
                "summary_type": SUMMARY_TYPES[summary_type] if summarize else "paragraph"
            }
        if understanding:
            config_kwargs["speech_understanding"] = {"request": understanding}

        return config_kwargs

    @staticmethod
    def _summary_metadata(
        transcript, summarize: bool, auto_chapters: bool, summary_type: str
    ) -> dict:
        """Read the per-topic summaries into the "summary" and "chapters" metadata."""
        understanding = transcript.speech_understanding
        response = understanding.response if understanding else None
        result = response.summarization if response else None
        if not result or result.status != "success":
            # The transcript itself is fine and paid for, so report instead of failing
            return {"summary_error": f"AssemblyAI returned no summary (status: "
                                     f"{result.status if result else 'missing'})"}

        sections = []
        for section in result.summary or []:
            text = "\n".join(f"- {b}" for b in section.bullets or []) or section.text or ""
            sections.append((section, section.headline or "", text))

        meta: dict = {}
        if summarize:
            if summary_type in ("gist", "headline"):
                meta["summary"] = "\n".join(headline or text for _, headline, text in sections)
            else:
                meta["summary"] = "\n\n".join(
                    f"{headline}\n{text}".strip() for _, headline, text in sections
                )
        if auto_chapters:
            meta["chapters"] = [
                {
                    "headline": headline,
                    "summary": text,
                    "gist": headline,
                    "start": section.start,
                    "end": section.end,
                }
                for section, headline, text in sections
            ]
        return meta

    @staticmethod
    def _status_str(status) -> str:
        return getattr(status, "value", None) or str(status)

    def _clean_message(self, error: Exception) -> str:
        """Describe an SDK or network error, never including the API key.

        httpx quotes the offending header when the key contains e.g. a newline.
        """
        import httpx
        from assemblyai.types import AssemblyAIError

        # Failures where the request never reached the API
        not_sent = (
            httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError,
            httpx.LocalProtocolError, httpx.UnsupportedProtocol,
        )
        message = str(error) or type(error).__name__
        for secret in (self.api_key, repr(self.api_key)[1:-1], self.api_key.strip()):
            if secret:
                message = message.replace(secret, "[API key]")
        if isinstance(error, AssemblyAIError):
            # For a non-JSON body the SDK appends the whole page and a request repr
            message, _, page = message.partition("\nReason: ")
            message = f"AssemblyAI error: {message}" + (
                f"HTTP {error.status_code}" if page else ""
            )
            maybe_accepted = (error.status_code or 0) >= 500
        elif isinstance(error, httpx.HTTPError):
            message = f"Network error talking to AssemblyAI: {message}"
            maybe_accepted = not isinstance(error, not_sent)
        else:
            maybe_accepted = True

        # httpx errors carry their request; otherwise there may be a response
        request = getattr(error, "_request", None)
        if request is None and not isinstance(error, httpx.HTTPError):
            response = aai.Client.get_default().last_response
            request = response.request if response is not None else None
            # Else the SDK rejected an option before sending the job
            if not isinstance(error, AssemblyAIError) and request is not None and (
                "/transcript" in request.url.path
            ):
                message = f"Unreadable answer from AssemblyAI: {message}"
        if (
            maybe_accepted
            and request is not None
            and request.method == "POST"
            and request.url.path.endswith("/transcript")
        ):
            message = message.rstrip(".") + (
                ". The job may have been accepted anyway: check your AssemblyAI dashboard "
                "before submitting again, and use --from-id if it is there."
            )
        return message

    def _call(self, func, *args, retry: bool = False, **kwargs):
        """Call the SDK, turning its errors into RuntimeError.

        Pass retry=True only for GETs. Retrying the submit POST after a lost
        answer could create, and bill, a second job.
        """
        # Not at the top of the file: both are slow to load
        import httpx
        from assemblyai.types import AssemblyAIError

        delays = iter(RETRY_DELAYS if retry else ())
        while True:
            try:
                return func(*args, **kwargs)
            except (AssemblyAIError, httpx.HTTPError, ValueError) as e:
                delay = next(delays, None)
                if delay is not None and _is_transient(e):
                    if isinstance(e, AssemblyAIError):
                        delay = max(delay, _retry_after(aai.Client.get_default().last_response))
                    if delay <= MAX_RETRY_AFTER:
                        time.sleep(delay)
                        continue
                raise RuntimeError(self._clean_message(e)) from e

    def _wait(self, job_id: str, callback, last_status=None):
        """Poll until the job finishes, emitting progress events if asked to."""
        client = aai.Client.get_default()
        while True:
            response = self._call(aai.api.get_transcript, client.http_client, job_id, retry=True)
            self.job_id = job_id
            if response.status not in PENDING_STATUSES:
                break
            if callback and response.status != last_status:
                callback({"event": "status", "status": self._status_str(response.status)})
            last_status = response.status
            time.sleep(aai.settings.polling_interval)

        self._last_response = response
        transcript = aai.Transcript.from_response(client=client, response=response)
        if transcript.status == aai.TranscriptStatus.error:
            if callback:
                callback({"event": "error", "error": str(transcript.error)})
            # The job itself failed, so fetching it again cannot help.
            self.job_id = None
            raise RuntimeError(f"AssemblyAI error: {transcript.error}")
        if callback:
            callback({"event": "completed", "id": transcript.id})
        return transcript

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        timestamps: bool = True,
        **options,
    ) -> TranscriptionResult:
        self._check_before_upload(audio_path, options)
        aai.settings.api_key = self.api_key
        self._install_word_skipping()

        callback = options.pop("progress_callback", None)
        log_callback = options.pop("log_callback", None)
        config_kwargs = self.build_config_kwargs(**options)
        config = aai.TranscriptionConfig(**config_kwargs)
        audio_str = str(audio_path)

        if callback and not audio_str.startswith(("http://", "https://")):
            callback({"event": "uploading", "file": audio_str})
        with audio_track(audio_str, log_callback) as track:
            transcript = self._call(aai.Transcriber().submit, track or audio_str, config=config)
            self.job_id = transcript.id  # before any cleanup, which could fail
        if callback:
            callback({
                "event": "submitted",
                "id": transcript.id,
                "status": self._status_str(transcript.status),
            })
        transcript = self._wait(transcript.id, callback, transcript.status)

        result = self._build_result(
            transcript, config_kwargs, options.get("channel_names"), timestamps
        )
        summarize, auto_chapters = options.get("summarize"), options.get("auto_chapters")
        if summarize or auto_chapters:
            result.metadata.update(self._summary_metadata(
                transcript, summarize, auto_chapters, options.get("summary_type", "bullets")
            ))
        return result

    def fetch(
        self,
        job_id: str,
        *,
        channel_names: list[str] | None = None,
        progress_callback=None,
        **kwargs,
    ) -> TranscriptionResult:
        """Render an existing transcript as the run that created it would have."""
        # The id becomes part of the request path
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", job_id):
            raise ValueError(
                f"Invalid transcript id {job_id!r}: expected only letters, digits, '-' and '_'"
            )
        aai.settings.api_key = self.api_key
        self._install_word_skipping()

        transcript = self._wait(job_id, progress_callback)
        response = self._last_response
        if response.audio_url.startswith("http://deleted_by_") or (
            # None, not empty: _skip_words empties the list of a real transcript
            response.text == "Deleted by user." and response.words is None
        ):
            # The API still reports these as completed, with a placeholder text
            self.job_id = None
            raise RuntimeError(f"Transcript {job_id} has been deleted from AssemblyAI")

        # The API returns a result only if the original run asked for it, so show
        # whatever is there. Diarized utterances may have a channel number too, so
        # that alone doesn't imply multichannel, but audio_channels does.
        config = dict.fromkeys(RENDER_OPTIONS, True)
        config["multichannel"] = bool(response.multichannel or response.audio_channels)
        if not response.speaker_labels and not response.speakers_expected:
            channel_names = channel_names or DEFAULT_CHANNEL_NAMES
        result = self._build_result(transcript, config, channel_names)
        understanding = transcript.speech_understanding
        if understanding and any(
            part and part.summarization for part in (understanding.request, understanding.response)
        ):
            # --summarize and --auto-chapters send the same request, so show both
            result.metadata.update(self._summary_metadata(transcript, True, True, "bullets"))
        return result

    def _build_result(
        self, transcript, config: dict, channel_names=None, timestamps: bool = True
    ) -> TranscriptionResult:
        """Convert a completed transcript, given the options it was submitted with."""
        speaker_labels = config.get("speaker_labels")
        multichannel = config.get("multichannel")
        sentiment = config.get("sentiment_analysis")
        entities = config.get("entity_detection")
        topics = config.get("iab_categories")
        content_safety = config.get("content_safety")

        # Build segments from utterances (if speaker_labels or multichannel) or sentences
        segments = []
        if timestamps and (speaker_labels or multichannel) and transcript.utterances:
            for utt in transcript.utterances:
                # Determine speaker label: channel name > channel number > speaker ID
                if multichannel and getattr(utt, "channel", None) is not None:
                    # API types channel as string|null, 1-indexed ("1", "2", ...)
                    ch = str(utt.channel)
                    try:
                        idx = int(ch)
                    except ValueError:
                        idx = None
                    if channel_names and idx is not None and 1 <= idx <= len(channel_names):
                        speaker = channel_names[idx - 1]
                    else:
                        speaker = f"Channel {ch}"
                else:
                    speaker = utt.speaker
                seg = Segment(
                    text=utt.text,
                    start=utt.start / 1000.0,
                    end=utt.end / 1000.0,
                    speaker=speaker,
                    confidence=utt.confidence,
                )
                if sentiment and hasattr(utt, "sentiment") and utt.sentiment:
                    seg.sentiment = utt.sentiment.value
                segments.append(seg)
        elif timestamps:
            for sent in self._call(transcript.get_sentences, retry=True):
                segments.append(
                    Segment(
                        text=sent.text,
                        start=sent.start / 1000.0,
                        end=sent.end / 1000.0,
                        confidence=sent.confidence,
                    )
                )

        # Build metadata
        meta: dict = {"id": transcript.id}
        model_used = getattr(transcript, "speech_model_used", None)
        if isinstance(model_used, str) and model_used:
            meta["speech_model_used"] = model_used
        language_confidence = getattr(transcript, "language_confidence", None)
        if isinstance(language_confidence, (int, float)):
            meta["language_confidence"] = language_confidence
        if entities and transcript.entities:
            meta["entities"] = [
                {"text": e.text, "type": e.entity_type.value, "start": e.start, "end": e.end}
                for e in transcript.entities
            ]
        if topics and transcript.iab_categories:
            if hasattr(transcript.iab_categories, "summary") and transcript.iab_categories.summary:
                meta["topics"] = {
                    topic: relevance
                    for topic, relevance in transcript.iab_categories.summary.items()
                }
        if content_safety and hasattr(transcript, "content_safety") and transcript.content_safety:
            # Through JSON, because the SDK's model holds enums, even as dict keys
            meta["content_safety"] = json.loads(transcript.content_safety.json())

        return TranscriptionResult(
            text=transcript.text or "",
            segments=segments,
            language=transcript.language_code,
            duration_seconds=float(transcript.audio_duration or 0),  # already in seconds
            metadata=meta,
        )

    @staticmethod
    def _skip_words(response) -> None:
        """httpx response hook: empty the per-word lists when the SDK parses the JSON.

        The SDK builds an object for every word, up to three times over, and
        nothing here uses them. Data of any other shape is passed on untouched.
        """

        def parse(**kwargs):
            # Restore the real method first: it is needed now, and leaving this
            # one in place would be a reference cycle that keeps the body alive.
            del response.json
            data = response.json(**kwargs)
            if isinstance(data, dict):
                items = [data]
                for key in ("utterances", "sentences"):
                    if isinstance(data.get(key), list):
                        items += data[key]
                for item in items:
                    if isinstance(item, dict) and isinstance(item.get("words"), list):
                        item["words"] = []
            return data

        response.json = parse

    @classmethod
    def _install_word_skipping(cls) -> None:
        # The default client is the one every SDK call here uses
        hooks = aai.Client.get_default().http_client.event_hooks["response"]
        if cls._skip_words not in hooks:
            hooks.append(cls._skip_words)

    @classmethod
    def is_available(cls) -> bool:
        try:
            import assemblyai  # noqa: F401
            return True
        except ImportError:
            return False

    @classmethod
    def is_installed(cls) -> bool:
        return find_spec("assemblyai") is not None

    @classmethod
    def required_extras(cls) -> str:
        # assemblyai is a core dependency, not an optional extra
        return ""
