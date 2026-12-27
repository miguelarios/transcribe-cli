"""Tests for CLI entry point."""

import json
import subprocess
import sys
import threading

import httpx
import pytest
from click.testing import CliRunner
from unittest.mock import MagicMock, patch

from transcribe_cli import __version__
from transcribe_cli.cli import cli


@pytest.fixture
def runner():
    return CliRunner()


def test_help(runner):
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "Transcribe audio files" in result.output


def test_version(runner):
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_list_providers(runner):
    result = runner.invoke(cli, ["--list-providers"])
    assert result.exit_code == 0
    assert "assemblyai" in result.output


def test_list_providers_json(runner):
    result = runner.invoke(cli, ["--list-providers", "-f", "json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    names = [p["name"] for p in data]
    assert "assemblyai" in names


def test_no_args_shows_help_with_agent_note(runner):
    # Bare invocation prints full help + agent note (like `td`), exit 0
    result = runner.invoke(cli, [])
    assert result.exit_code == 0
    assert "Usage:" in result.output
    assert "Note for AI/LLM agents" in result.output


def test_help_includes_agent_note(runner):
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "Note for AI/LLM agents" in result.output
    assert "--summary" in result.output


def test_missing_api_key_shows_error(runner):
    with patch.dict("os.environ", {}, clear=True):
        result = runner.invoke(cli, ["nonexistent.mp3"])
        assert result.exit_code != 0


def test_ndjson_format_outputs_segment_lines(runner, tmp_path):
    from transcribe_cli.base import Segment, TranscriptionResult

    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake")
    result = TranscriptionResult(
        text="Hi. Hey.",
        segments=[
            Segment(text="Hi.", start=0.0, end=1.0, speaker="A"),
            Segment(text="Hey.", start=1.5, end=2.5, speaker="B"),
        ],
    )
    provider = MagicMock()
    provider.timed_transcribe.return_value = result
    with patch("transcribe_cli.providers.get_provider", return_value=provider):
        out = runner.invoke(cli, [str(audio), "-f", "ndjson", "--api-key", "test"])
    assert out.exit_code == 0
    lines = [json.loads(line) for line in out.output.strip().splitlines()]
    assert [line["speaker"] for line in lines] == ["A", "B"]


def test_dry_run_prints_config_without_api_key_or_network(runner, tmp_path):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake")
    with patch.dict("os.environ", {}, clear=True):
        with patch("transcribe_cli.providers.get_provider") as mock_get:
            result = runner.invoke(cli, [str(audio), "--dry-run", "--speaker-labels"])
    assert result.exit_code == 0
    mock_get.assert_not_called()
    data = json.loads(result.output)
    assert data["provider"] == "assemblyai"
    assert data["audio"].endswith("audio.mp3")
    assert data["config"]["speaker_labels"] is True


def test_dry_run_resolves_redact_policy_defaults(runner, tmp_path):
    from transcribe_cli.providers.assemblyai import DEFAULT_REDACT_POLICIES

    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake")
    result = runner.invoke(cli, [str(audio), "--dry-run", "--redact-pii"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["config"]["redact_pii_policies"] == DEFAULT_REDACT_POLICIES


def test_progress_jsonl_writes_events_to_file(runner, tmp_path):
    from transcribe_cli.base import TranscriptionResult

    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake")
    events_file = tmp_path / "events.jsonl"

    provider = MagicMock()

    def fake_timed(audio_arg, **kwargs):
        kwargs["progress_callback"]({"event": "submitted", "id": "t1"})
        kwargs["progress_callback"]({"event": "completed"})
        return TranscriptionResult(text="hi")

    provider.timed_transcribe.side_effect = fake_timed
    with patch("transcribe_cli.providers.get_provider", return_value=provider):
        result = runner.invoke(cli, [
            str(audio), "--api-key", "k", "--progress-jsonl", str(events_file),
        ])
    assert result.exit_code == 0
    lines = [json.loads(line) for line in events_file.read_text().strip().splitlines()]
    assert [e["event"] for e in lines] == ["submitted", "completed"]


def test_doctor_offline_all_pass(runner):
    with patch.dict("os.environ", {"ASSEMBLYAI_API_KEY": "test"}):
        result = runner.invoke(cli, ["--doctor", "--offline", "-f", "json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["ok"] is True
    checks = {c["name"]: c for c in data["checks"]}
    assert checks["api_key"]["status"] == "pass"
    assert checks["sdk"]["status"] == "pass"
    assert checks["providers"]["status"] == "pass"
    # Network checks are skipped offline
    assert checks["key_valid"]["status"] == "skip"
    assert checks["update"]["status"] == "skip"
    assert data["summary"]["failed"] == 0


def test_doctor_missing_api_key_fails(runner):
    with patch.dict("os.environ", {}, clear=True):
        result = runner.invoke(cli, ["--doctor", "--offline", "-f", "json"])
    assert result.exit_code == 1
    data = json.loads(result.output)
    assert data["ok"] is False
    checks = {c["name"]: c for c in data["checks"]}
    assert checks["api_key"]["status"] == "fail"


def test_doctor_reports_invalid_key_online(runner):
    fake_resp = MagicMock(status_code=401)
    with patch.dict("os.environ", {"ASSEMBLYAI_API_KEY": "bad-key"}):
        with patch("httpx.get", return_value=fake_resp):
            result = runner.invoke(cli, ["--doctor", "-f", "json"])
    assert result.exit_code == 1
    data = json.loads(result.output)
    checks = {c["name"]: c for c in data["checks"]}
    assert checks["key_valid"]["status"] == "fail"


def test_doctor_human_output(runner):
    with patch.dict("os.environ", {"ASSEMBLYAI_API_KEY": "test"}):
        result = runner.invoke(cli, ["--doctor", "--offline"])
    assert result.exit_code == 0
    assert "api_key" in result.output
    assert "pass" in result.output


def _is_pypi(url):
    return "pypi.org" in url


def _doctor_response(url):
    resp = MagicMock(status_code=200)
    resp.json.return_value = {"info": {"version": __version__}}
    return resp


def _run_online_doctor(runner, get, *args, key="test"):
    with patch.dict("os.environ", {"ASSEMBLYAI_API_KEY": key}):
        with patch("httpx.get", side_effect=get), patch(
            "transcribe_cli.merge.find_ffmpeg", return_value=("ffmpeg", "ffprobe")
        ), patch("transcribe_cli.cli.find_ffmpeg", return_value=("ffmpeg", "ffprobe"), create=True):
            return runner.invoke(cli, ["--doctor", *args])


def test_doctor_runs_network_checks_at_the_same_time(runner):
    both_started = threading.Barrier(2)

    def get(url, **kwargs):
        both_started.wait(timeout=10)  # raises if the other check has not started
        return _doctor_response(url)

    result = _run_online_doctor(runner, get)
    assert result.output.splitlines()[4:] == [
        "[pass] key_valid: API key accepted by AssemblyAI",
        f"[pass] update: up to date ({__version__})",
        "",
        "6 passed, 0 warned, 0 failed, 0 skipped",
    ]


def test_doctor_prints_each_check_as_soon_as_it_is_known(runner):
    key_valid_printed = threading.Event()
    printed_before_network = []
    lines = []

    def echo(message):
        lines.append(message)
        if "key_valid" in message:
            key_valid_printed.set()

    def get(url, **kwargs):
        if _is_pypi(url):
            assert key_valid_printed.wait(timeout=10)
        else:
            printed_before_network.extend(lines)
        return _doctor_response(url)

    with patch("transcribe_cli.cli.click.echo", side_effect=echo):
        _run_online_doctor(runner, get)
    assert [line.split()[1] for line in printed_before_network] == [
        "api_key:", "sdk:", "ffmpeg:", "providers:"]
    assert lines[5] == f"[pass] update: up to date ({__version__})"


@pytest.mark.parametrize("hanging", ["key_valid", "update"])
def test_doctor_keeps_the_finished_check_when_the_other_hangs(runner, hanging):
    release = threading.Event()

    def get(url, **kwargs):
        if _is_pypi(url) == (hanging == "update"):
            release.wait(timeout=30)
        return _doctor_response(url)

    try:
        with patch("transcribe_cli.cli._DOCTOR_NETWORK_LIMIT", 0.5):
            result = _run_online_doctor(runner, get, "-f", "json")
    finally:
        release.set()
    data = json.loads(result.output)
    assert list(data) == ["ok", "summary", "checks"]
    assert [c["name"] for c in data["checks"]] == [
        "api_key", "sdk", "ffmpeg", "providers", "key_valid", "update"]
    checks = {c["name"]: c for c in data["checks"]}
    assert checks[hanging]["status"] == "warn"
    assert checks[hanging]["message"].endswith(": timed out")
    assert data["summary"] == {"passed": 5, "warned": 1, "failed": 0, "skipped": 0}
    assert result.exit_code == 0


def test_doctor_process_exits_while_checks_hang():
    code = (
        "import time, httpx, transcribe_cli.cli as c\n"
        "httpx.get = lambda *a, **k: time.sleep(120)\n"
        "c._DOCTOR_NETWORK_LIMIT = 0.2\n"
        "c.cli(['--doctor', '--api-key', 'test'])\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0
    assert proc.stderr == ""
    assert proc.stdout.count(": timed out") == 2
    assert " 0 failed, 0 skipped" in proc.stdout


@pytest.mark.parametrize("args", [[], ["-f", "json"]])
def test_doctor_never_prints_the_api_key(runner, args):
    def get(url, headers=None, **kwargs):
        if _is_pypi(url):
            return _doctor_response(url)
        # What httpx raises for a key with a trailing newline.
        raise httpx.LocalProtocolError(
            f"Illegal header value {headers['authorization'].encode()!r}")

    result = _run_online_doctor(runner, get, *args, key="secret-key\n")
    assert "secret-key" not in result.output
    assert "trailing newline" in result.output
    assert result.exit_code == 0


def test_speaker_expected_with_range_errors(runner):
    with patch.dict("os.environ", {"ASSEMBLYAI_API_KEY": "test"}):
        result = runner.invoke(cli, [
            "test.mp3",
            "--speakers-expected", "3",
            "--min-speakers", "2",
        ])
        assert result.exit_code != 0
        assert "Cannot use" in result.output


def test_min_without_max_errors(runner):
    with patch.dict("os.environ", {"ASSEMBLYAI_API_KEY": "test"}):
        result = runner.invoke(cli, [
            "test.mp3",
            "--min-speakers", "2",
        ])
        assert result.exit_code != 0
        assert "both" in result.output.lower()


def test_prompt_with_keyterms_errors(runner, tmp_path):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake")
    result = runner.invoke(cli, [str(audio), "--dry-run", "--prompt", "x", "--keyterms", "y"])
    assert result.exit_code != 0
    assert "can't be used together" in result.output


def test_summarize_works_with_new_model_options(runner, tmp_path):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake")
    result = runner.invoke(cli, [
        str(audio), "--dry-run", "--summarize", "--remove-audio-tags",
        "--speech-model", "assemblyai-stt-3-7",
    ])
    assert result.exit_code == 0
    request = json.loads(result.output)["config"]["speech_understanding"]["request"]
    assert request == {"summarization": {"summary_type": "bullets"}}


def test_dry_run_shows_model_options(runner, tmp_path):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake")
    result = runner.invoke(cli, [
        str(audio), "--dry-run", "--speech-model", "assemblyai-stt-3-7",
        "--temperature", "0.3", "--medical", "--remove-audio-tags",
    ])
    assert result.exit_code == 0
    cfg = json.loads(result.output)["config"]
    assert cfg["speech_models"] == ["assemblyai-stt-3-7"]
    assert cfg["temperature"] == 0.3
    assert cfg["domain"] == "medical-v1"
    assert cfg["remove_audio_tags"] == "all"


def test_temperature_out_of_range_errors(runner, tmp_path):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake")
    result = runner.invoke(cli, [str(audio), "--dry-run", "--temperature", "1.5"])
    assert result.exit_code != 0


def test_ndjson_errors_emit_json(runner, tmp_path):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake")
    provider = MagicMock()
    provider.timed_transcribe.side_effect = RuntimeError("boom")
    with patch("transcribe_cli.providers.get_provider", return_value=provider):
        result = runner.invoke(cli, [str(audio), "--api-key", "k", "-f", "ndjson"])
    assert result.exit_code == 1
    assert json.loads(result.output) == {"error": "boom"}


@pytest.mark.parametrize("extra", [["--temperature", "0.2"], ["--remove-audio-tags"]])
def test_new_model_flags_refused_on_universal_2_only(runner, tmp_path, extra):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake")
    result = runner.invoke(cli, [
        str(audio), "--dry-run", "--speech-model", "universal-2", *extra])
    assert result.exit_code != 0
    assert "universal-2" in result.output


@pytest.mark.parametrize("flags, message", [
    (["--speaker-labels", "--no-punctuate"], "--speaker-labels needs punctuation"),
    (["--sentiment", "--no-punctuate"], "--sentiment needs punctuation"),
    (["--speaker-labels", "--speakers-expected", "-3"], "--speakers-expected"),
    (["--speaker-labels", "--min-speakers", "0", "--max-speakers", "2"], "--min-speakers"),
])
def test_option_mistakes_are_reported_before_upload(runner, tmp_path, flags, message):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake")
    with patch("transcribe_cli.providers.get_provider") as get_provider:
        result = runner.invoke(cli, [str(audio), "--api-key", "k", *flags])
    assert result.exit_code == 2
    assert message in result.output
    get_provider.assert_not_called()


def test_no_punctuate_alone_is_fine(runner, tmp_path):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake")
    result = runner.invoke(cli, [str(audio), "--dry-run", "--no-punctuate"])
    assert result.exit_code == 0


@pytest.mark.parametrize("args", [
    ["--list-providers"],
    ["https://example.com/a.mp3", "--dry-run"],
    ["https://example.com/a.mp3", "--dry-run", "--summarize"],
])
def test_offline_commands_do_not_import_sdk(args):
    # Subprocess: other tests import the SDK into this one
    code = (
        "import sys\n"
        "from transcribe_cli.cli import cli\n"
        "cli(sys.argv[1:], standalone_mode=False)\n"
        "sys.exit('assemblyai' in sys.modules)\n"
    )
    result = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "assemblyai" in result.stdout


def test_doctor_detects_broken_sdk(tmp_path):
    # Installed but fails to import
    (tmp_path / "assemblyai.py").write_text("raise ImportError('broken')")
    code = (
        "import sys\n"
        "sys.path.insert(0, sys.argv.pop(1))\n"
        "from transcribe_cli.cli import cli\n"
        "cli()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path),
         "--doctor", "--offline", "--api-key", "k", "-f", "json"],
        capture_output=True, text=True,
    )
    assert result.returncode == 1, result.stderr
    checks = {c["name"]: c["status"] for c in json.loads(result.stdout)["checks"]}
    assert checks["sdk"] == "fail"
    assert checks["providers"] == "fail"
