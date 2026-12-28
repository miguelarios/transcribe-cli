"""Tests for recovering results: --from-id, retries, and failure reporting.

These run the real CLI, provider and SDK against a fake HTTP transport.
"""

import contextlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from unittest.mock import patch

import httpx
import pytest
from click.testing import CliRunner

from transcribe_cli.cli import cli
from transcribe_cli.providers.assemblyai import MAX_RETRY_AFTER, RETRY_DELAYS

KEY = "secret-key-123"
JOB = "job-1"


class FakeAPI:
    """Minimal AssemblyAI. Queue failures in .fail[kind]: exceptions or responses."""

    def __init__(self):
        self.calls = []
        self.fail = {"upload": [], "submit": [], "poll": [], "sentences": []}
        self.pending_polls = 0
        self.job = {}
        self.final = {"status": "completed"}

    def count(self, kind):
        return self.calls.count(kind)

    def __call__(self, request):
        path = request.url.path
        if request.method == "POST":
            kind = "upload" if path.endswith("/upload") else "submit"
            body = request.read()
        else:
            kind = "sentences" if path.endswith("/sentences") else "poll"
        self.calls.append(kind)
        if self.fail[kind]:
            failure = self.fail[kind].pop(0)
            if isinstance(failure, BaseException):
                if isinstance(failure, httpx.HTTPError):
                    failure.request = request
                raise failure
            return failure
        return httpx.Response(200, json=getattr(self, kind)(body if kind == "submit" else None))

    def upload(self, _):
        return {"upload_url": "https://cdn.example/x"}

    def submit(self, body):
        self.job = json.loads(body)
        return {**self.job, "id": JOB, "status": "queued"}

    def poll(self, _):
        if self.pending_polls:
            self.pending_polls -= 1
            return {**self.job, "id": JOB, "status": "processing"}
        utterances = [
            {"text": t, "start": i * 1000, "end": i * 1000 + 900, "confidence": 0.9,
             "speaker": "AB"[i], "channel": str(i + 1), "words": []}
            for i, t in enumerate(["Hi.", "Hey."])
        ]
        labelled = self.job.get("speaker_labels") or self.job.get("multichannel")
        return {
            **self.job, "id": JOB, "text": "Hi. Hey.", "audio_duration": 2,
            "language_code": "en_us", "utterances": utterances if labelled else None,
            "audio_channels": 2 if self.job.get("multichannel") else None,
            "entities": [{"text": "Hi", "entity_type": "person_name", "start": 0, "end": 9}]
            if self.job.get("entity_detection") else None,
            "speech_understanding": {
                **self.job["speech_understanding"],
                "response": {"summarization": {"status": "success", "summary": [
                    {"start": 0, "end": 1900, "headline": "Greeting", "bullets": ["Hi", "Hey"]}
                ]}},
            } if "speech_understanding" in self.job else None,
            **self.final,
        }

    def sentences(self, _):
        return {"id": JOB, "confidence": 0.9, "audio_duration": 2, "sentences": [
            {"text": "Hi. Hey.", "start": 0, "end": 1900, "confidence": 0.9, "words": []}
        ]}


@pytest.fixture
def api():
    fake = FakeAPI()
    with patch.object(httpx.HTTPTransport, "handle_request", lambda _, req: fake(req)):
        yield fake


@pytest.fixture
def sleeps():
    with patch("transcribe_cli.providers.assemblyai.time.sleep") as sleep:
        yield lambda: [c.args[0] for c in sleep.call_args_list]


@pytest.fixture
def run(api, sleeps, tmp_path):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake")

    def _run(*args, new=True):
        args = [str(audio), *args] if new else args
        return CliRunner().invoke(cli, args, env={"ASSEMBLYAI_API_KEY": KEY})

    return _run


def _without_timing(output, fmt):
    if fmt != "json":
        return output
    data = json.loads(output)
    del data["elapsed_seconds"]
    return data


@pytest.mark.parametrize("fmt", ["text", "json", "ndjson", "srt", "vtt"])
@pytest.mark.parametrize("flags", [
    [],
    ["--speaker-labels"],
    ["--multichannel"],
    ["--multichannel", "--speaker-labels"],
    ["--multichannel", "--channel-names", "Ann", "--channel-names", "Bo"],
    ["--entities", "--summarize", "--auto-chapters"],
])
def test_from_id_matches_original_run(run, api, fmt, flags):
    original = run(*flags, "-f", fmt)
    assert original.exit_code == 0
    names = flags[1:] if "--channel-names" in flags else []
    fetched = run("--from-id", JOB, "-f", fmt, *names, new=False)
    assert fetched.exit_code == 0
    assert _without_timing(fetched.stdout, fmt) == _without_timing(original.stdout, fmt)
    assert api.count("upload") == api.count("submit") == 1


def test_from_id_reports_a_failed_summary(run, api):
    api.job = {"audio_url": "x"}
    api.final["speech_understanding"] = {"request": {"summarization": {"summary_type": "bullets"}}}
    fetched = json.loads(run("--from-id", JOB, "-f", "json", new=False).stdout)
    assert "no summary" in fetched["metadata"]["summary_error"]


@pytest.mark.parametrize("understanding", [
    None,
    {},
    {"request": None, "response": None},
    {"request": {"speaker_identification": {"speaker_type": "role", "known_values": ["Host"]}},
     "response": {"speaker_identification": {"status": "success", "mapping": {"A": "Host"}}}},
])
def test_from_id_has_no_summary_error_if_none_was_asked_for(run, api, understanding):
    api.job = {"audio_url": "x"}
    api.final["speech_understanding"] = understanding
    result = run("--from-id", JOB, "-f", "json", new=False)
    assert result.exit_code == 0
    assert set(json.loads(result.stdout)["metadata"]) == {"id"}


def test_from_id_shows_a_summary_of_type_paragraph(run, api):
    api.job = {"audio_url": "x"}
    api.final["speech_understanding"] = {"response": {"summarization": {
        "status": "success",
        "summary": [{"start": 0, "end": 9, "headline": "Greeting", "text": "They greet."}],
    }}}
    meta = json.loads(run("--from-id", JOB, "-f", "json", new=False).stdout)["metadata"]
    assert meta["summary"] == "Greeting\nThey greet."
    assert [c["headline"] for c in meta["chapters"]] == ["Greeting"]
    assert "summary_error" not in meta


def test_key_check_is_not_retried_and_a_rejected_key_has_no_resume(run, api, sleeps, tmp_path):
    big = tmp_path / "big.mp3"
    big.write_bytes(bytes(1_000_000))
    api.fail["poll"] = [httpx.Response(401, json={"error": f"bad key {KEY}"})]
    result = run(str(big), "-f", "json", new=False)
    assert json.loads(result.stdout) == {"error": "API key rejected by AssemblyAI (401)"}
    assert result.stderr == ""
    assert api.calls == ["poll"]

    # Anything else is left to the upload, without waiting
    api.calls.clear()
    api.fail["poll"] = [httpx.ConnectError("dropped")]
    assert run(str(big), new=False).exit_code == 0
    assert api.calls == ["poll", "upload", "submit", "poll", "sentences"]
    assert sleeps() == []


@pytest.mark.parametrize("args", [["--from-id", "x", "a.mp3"], ["--from-id", "x"]])
def test_sdk_and_httpx_are_not_loaded_to_reject_a_command(args):
    # Subprocess: this process already imported both
    code = (
        "import sys\n"
        "import transcribe_cli.providers.assemblyai\n"
        "from transcribe_cli.cli import cli\n"
        "try: cli(sys.argv[1:])\n"
        "except SystemExit as e: assert e.code == 2, e.code\n"
        "sys.exit(bool({'assemblyai', 'httpx'} & set(sys.modules)))\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "ASSEMBLYAI_API_KEY"}
    result = subprocess.run(
        [sys.executable, "-c", code, *args], capture_output=True, text=True, env=env
    )
    assert result.returncode == 0, result.stderr


def test_from_id_waits_for_running_job(run, api):
    api.job = {"audio_url": "x"}
    api.pending_polls = 3
    result = run("--from-id", JOB, new=False)
    assert result.exit_code == 0
    assert "Hi. Hey." in result.stdout
    assert api.calls == ["poll"] * 4 + ["sentences"]


@pytest.mark.parametrize("bad", ["", "../x", "a/b", "a?b", "a#b", "a%2fb", "a b", "a\n", "-x"])
def test_from_id_rejects_ids_that_alter_the_path(run, api, bad):
    result = run("--from-id", bad, new=False)
    assert result.exit_code == 1
    assert "Invalid transcript id" in result.stderr
    assert api.calls == []


def test_from_id_unknown_id_is_a_clean_error(run, api):
    api.fail["poll"] = [httpx.Response(404, json={"error": "Transcript not found"})]
    result = run("--from-id", "nope", "-f", "json", new=False)
    assert result.exit_code == 1
    error = json.loads(result.stdout)
    assert "Transcript not found" in error["error"]
    assert "resume" not in error
    assert api.count("poll") == 1


@pytest.mark.parametrize("flags", [[], ["--speaker-labels"], ["--multichannel"],
                                   ["--entities", "--summarize", "--auto-chapters"]])
def test_from_id_shows_every_result_when_options_are_not_echoed(run, api, flags):
    original = run(*flags, "-f", "json")
    render = api.poll
    api.poll = lambda _: {k: v for k, v in render(_).items() if v is not True and v is not False}
    fetched = run("--from-id", JOB, "-f", "json", new=False)
    assert _without_timing(fetched.stdout, "json") == _without_timing(original.stdout, "json")


def test_from_id_of_diarized_audio_ignores_channel_numbers(run, api):
    api.job = {"audio_url": "x", "speaker_labels": True, "multichannel": False}
    fetched = json.loads(run("--from-id", JOB, "-f", "json", new=False).stdout)
    assert [s["speaker"] for s in fetched["segments"]] == ["A", "B"]


def test_from_id_of_deleted_transcript_is_an_error(run, api):
    api.job = {"audio_url": "http://deleted_by_user"}
    api.final = {"status": "completed", "text": "Deleted by user."}
    result = run("--from-id", JOB, new=False)
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == f"Error: Transcript {JOB} has been deleted from AssemblyAI\n"


@pytest.mark.parametrize("words, deleted", [
    (None, True),
    ([{"text": "Deleted", "start": 0, "end": 900, "confidence": 0.9}], False),
])
def test_only_a_transcript_without_words_counts_as_deleted(run, api, words, deleted):
    # The provider empties the word list of a real transcript to save time
    api.job = {"audio_url": "https://cdn.example/x"}
    api.final = {"status": "completed", "text": "Deleted by user.", "words": words}
    result = run("--from-id", JOB, new=False)
    assert ("has been deleted" in result.stderr) == deleted
    assert result.exit_code == (1 if deleted else 0)


@pytest.mark.parametrize("args, message", [
    ([__file__], "not both"),
    (["a.m4a", "b.m4a", "--order", "given"], "not both"),
    (["."], "not both"),
    (["*.m4a"], "not both"),
    (["--order", "time"], "--order"),
    (["--summarize"], "--summarize"),
    (["--speaker-labels"], "--speaker-labels"),
    (["--dry-run"], "--dry-run"),
])
def test_from_id_rejects_conflicting_arguments(run, api, args, message):
    result = run("--from-id", JOB, *args, new=False)
    assert result.exit_code == 2
    assert message in result.stderr
    assert api.calls == []


@pytest.mark.parametrize("kind", ["poll", "sentences"])
@pytest.mark.parametrize("failure", [
    httpx.RemoteProtocolError("dropped"), httpx.ConnectError("dns"), httpx.ReadTimeout("slow"),
    httpx.Response(429, json={"error": "x"}), httpx.Response(503, json={"error": "x"}),
])
def test_safe_gets_are_retried(run, api, sleeps, kind, failure):
    api.fail[kind] = [failure]
    result = run()
    assert result.exit_code == 0
    assert result.stderr == ""
    assert api.count("submit") == 1
    assert api.count(kind) == 2
    assert sleeps() == [RETRY_DELAYS[0]]


def test_retry_budget_restarts_after_a_success(run, api, sleeps):
    drops = [httpx.ReadError("x")] * len(RETRY_DELAYS)
    api.fail["poll"] = [*drops, httpx.Response(200, json=dict(
        id=JOB, status="processing", audio_url="x")), *drops]
    assert run().exit_code == 0
    assert sleeps() == [*RETRY_DELAYS, 3.0, *RETRY_DELAYS]


@pytest.mark.parametrize("header, expected", [
    (lambda: "7", 7),
    (lambda: "0", RETRY_DELAYS[0]),
    (lambda: "soon", RETRY_DELAYS[0]),
    (lambda: format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30)), 29),
])
def test_retry_after_is_honoured(run, api, sleeps, header, expected):
    api.fail["poll"] = [httpx.Response(429, headers={"retry-after": header()}, json={})]
    assert run().exit_code == 0
    assert sleeps()[0] == pytest.approx(expected, abs=1.1 if expected == 29 else 0)


def test_long_retry_after_gives_up_instead_of_retrying_early(run, api, sleeps):
    api.fail["poll"] = [
        httpx.Response(429, headers={"retry-after": str(MAX_RETRY_AFTER + 1)}, json={})
    ]
    result = run()
    assert result.exit_code == 1
    assert sleeps() == []
    assert f"--from-id {JOB}" in result.stderr


@pytest.mark.parametrize("failure", [
    httpx.RemoteProtocolError("dropped"), httpx.ReadTimeout("slow"),
    httpx.Response(503, json={"error": "busy"}), httpx.Response(429, json={"error": "busy"}),
    httpx.Response(502, text="<html>bad gateway</html>"), httpx.Response(200, text="<html>"),
])
@pytest.mark.parametrize("kind", ["upload", "submit"])
def test_posts_are_never_retried(run, api, sleeps, kind, failure):
    api.fail[kind] = [failure]
    result = run()
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert api.count(kind) == 1
    assert api.count("poll") == 0
    assert sleeps() == []
    # 429 is a refusal; anything else may have come after the job was created
    lost_answer = kind == "submit" and getattr(failure, "status_code", None) != 429
    assert ("may have been accepted" in result.stderr) == lost_answer
    assert "<html>" not in result.stderr


def test_exhausted_retries_report_id_and_resume_command(run, api, sleeps, tmp_path):
    out = str(tmp_path / "my notes.json")
    api.fail["poll"] = [httpx.ReadError("dropped")] * (len(RETRY_DELAYS) + 1)
    result = run("--multichannel", "--channel-names", "Dr O'Neil", "--channel-names", "Me",
                 "-f", "json", "-o", out)
    assert result.exit_code == 1
    assert sleeps() == list(RETRY_DELAYS)
    error = json.loads(result.stdout)
    assert error["transcript_id"] == JOB
    assert error["resume"] in result.stderr
    assert KEY not in result.output

    resumed = run(*shlex.split(error["resume"])[1:], new=False)
    assert resumed.exit_code == 0
    with open(out) as f:
        assert [s["speaker"] for s in json.load(f)["segments"]] == ["Dr O'Neil", "Me"]
    assert api.count("submit") == 1


def test_interrupt_after_submission_reports_id(run, api):
    api.fail["poll"] = [KeyboardInterrupt()]
    result = run("-f", "json")
    assert result.exit_code == 130
    assert json.loads(result.stdout) == {
        "error": "Interrupted.", "transcript_id": JOB,
        "resume": f"transcribe --from-id {JOB} -f json",
    }


needs_sighup = pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on Windows")


@pytest.mark.parametrize("name", ["SIGTERM", pytest.param("SIGHUP", marks=needs_sighup)])
def test_termination_after_submission_reports_id(run, api, name):
    signum = getattr(signal, name)
    previous = signal.signal(signum, signal.SIG_DFL)
    try:
        with patch.object(api, "poll", lambda _: signal.raise_signal(signum)):
            result = run()
    finally:
        signal.signal(signum, previous)
    assert result.exit_code == 128 + signum
    assert f"--from-id {JOB}" in result.stderr


@needs_sighup
def test_ignored_hangup_stays_ignored(run, api):
    previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)  # as nohup does
    try:
        assert run().exit_code == 0
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, previous)


def test_interrupt_before_submission_has_no_id(run, api):
    api.fail["upload"] = [KeyboardInterrupt()]
    result = run()
    assert result.exit_code == 130
    assert result.stderr == "\nInterrupted.\n"


def test_failed_job_does_not_suggest_resuming(run, api):
    api.final = {"status": "error", "error": "no speech found"}
    result = run()
    assert result.exit_code == 1
    assert "no speech found" in result.stderr
    assert "--from-id" not in result.stderr


def test_write_failure_after_submission_reports_id(run, tmp_path):
    with patch("transcribe_cli.cli.Path.write_text", side_effect=OSError(28, "No space left")):
        result = run("-o", str(tmp_path / "out.txt"))
    assert result.exit_code == 1
    assert "No space left" in result.stderr
    assert f"--from-id {JOB}" in result.stderr


def test_unexpected_error_after_submission_keeps_id_and_traceback(run):
    with patch("transcribe_cli.cli._emit_result", side_effect=TypeError("bug")):
        result = run()
    assert isinstance(result.exception, TypeError)
    assert f"--from-id {JOB}" in result.stderr


@pytest.mark.parametrize("option", ["-o", "--progress-jsonl"])
def test_unwritable_path_fails_before_the_job(run, api, tmp_path, option):
    for bad in (tmp_path, tmp_path / "missing" / "x", tmp_path / "audio.mp3" / "x",
                tmp_path / ("n" * 300)):
        result = run(option, str(bad))
        assert result.exit_code == 2
        assert "Cannot write" in result.stderr
    assert api.calls == []


def test_failed_run_leaves_output_path_untouched(run, api, tmp_path):
    existing, missing = tmp_path / "old.txt", tmp_path / "new.txt"
    existing.write_text("keep me")
    for path in (existing, missing):
        api.fail["upload"] = [httpx.ReadError("x")]
        assert run("-o", str(path)).exit_code == 1
    assert existing.read_text() == "keep me"
    assert not missing.exists()


def test_api_key_is_never_printed(run, api):
    api.fail["upload"] = [httpx.LocalProtocolError(f"Illegal header value b'{KEY}\\n'")]
    result = run("--api-key", KEY + "\n")
    assert result.exit_code == 1
    assert KEY not in result.output

    api.fail["poll"] = [httpx.Response(401, json={"error": f"bad key {KEY}"})]
    result = run("--api-key", KEY)
    assert KEY not in result.output
    assert "add your --api-key" in result.stderr


def test_option_rejected_before_submission_is_not_blamed_on_the_api(run, api):
    result = run("--redact-pii", "--redact-policies", "person_nam")
    assert result.exit_code == 1
    assert "redact_pii_policies" in result.stderr
    assert "Unreadable answer" not in result.stderr
    assert "may have been accepted" not in result.stderr
    assert api.count("submit") == 0


needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", *map(str, args)], check=True)


@pytest.fixture
def temp_folder(tmp_path, monkeypatch):
    """A private temp folder, so tests can check that nothing is left in it."""
    folder = tmp_path / "tmp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


@pytest.fixture
def recordings(tmp_path):
    folder = tmp_path / "visit"
    folder.mkdir()
    for name in ("part 1.m4a", "part 2.m4a"):
        _ffmpeg("-f", "lavfi", "-i", "sine=duration=1", folder / name)
    return folder


@needs_ffmpeg
def test_merged_recordings_can_be_resumed(run, api, recordings, temp_folder):
    api.fail["poll"] = [httpx.Response(400, json={"error": "nope"})]
    result = run(str(recordings), "-f", "json", new=False)
    assert result.exit_code == 1
    error = json.loads(result.stdout)
    # Neither the files nor the deleted merged one are needed to resume
    assert error["resume"] == f"transcribe --from-id {JOB} -f json"
    assert error["resume"] in result.stderr
    assert [s["file"] for s in error["merged_from"]] == ["part 1.m4a", "part 2.m4a"]
    assert error["merged_from"][1]["start"] == pytest.approx(1, abs=0.1)
    assert list(temp_folder.iterdir()) == []

    assert run(*shlex.split(error["resume"])[1:], new=False).exit_code == 0
    assert api.count("submit") == 1


@needs_ffmpeg
def test_interrupted_merge_lists_the_files_only_if_a_job_exists(run, api, recordings, temp_folder):
    api.fail["poll"] = [KeyboardInterrupt()]
    result = run(str(recordings), "--summary", new=False)
    assert result.exit_code == 130
    assert result.stdout == ""
    assert "  00:00:00  part 1.m4a\n  00:00:01  part 2.m4a\n" in result.stderr
    assert result.stderr.endswith(f"  transcribe --from-id {JOB} --summary\n")

    api.fail["upload"] = [KeyboardInterrupt()]
    result = run(str(recordings), new=False)
    assert result.stderr == "\nInterrupted.\n"
    assert list(temp_folder.iterdir()) == []


@needs_ffmpeg
@pytest.mark.skipif(os.name != "posix", reason="elsewhere, videos are always uploaded whole")
def test_video_can_be_resumed(run, api, tmp_path, temp_folder, monkeypatch):
    monkeypatch.setattr("transcribe_cli.video.MIN_VIDEO_BYTES", 1000)
    video = tmp_path / "visit.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=duration=2:size=640x480", "-f", "lavfi",
            "-i", "sine=duration=2", "-c:v", "mpeg4", "-b:v", "4M", "-c:a", "aac", video)
    api.fail["poll"] = [httpx.Response(400, json={"error": "nope"})]
    result = run(str(video), "-v", "-f", "srt", new=False)
    assert "Uploading only the audio track of visit.mp4" in result.stderr
    assert result.stderr.endswith(f"  transcribe --from-id {JOB} -f srt\n")
    assert list(temp_folder.iterdir()) == []

    video.unlink()
    assert run("--from-id", JOB, "-f", "srt", new=False).exit_code == 0
    assert api.count("submit") == 1


def test_failed_cleanup_of_the_video_track_keeps_the_id(run):
    @contextlib.contextmanager
    def track(path, log):
        yield None
        raise OSError(5, "Input/output error")

    with patch("transcribe_cli.providers.assemblyai.audio_track", track):
        result = run()
    assert result.exit_code == 1
    assert f"--from-id {JOB}" in result.stderr
