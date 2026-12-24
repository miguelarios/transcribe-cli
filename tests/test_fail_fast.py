"""Mistakes that must be reported before the recording is uploaded.

These run the real SDK against a local HTTP server.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import assemblyai as aai
import pytest
from click.testing import CliRunner

from transcribe_cli.cli import cli
from transcribe_cli.providers.assemblyai import AssemblyAIProvider

KEY = "secret-key"
BIG = AssemblyAIProvider._KEY_CHECK_MIN_BYTES
TRANSCRIPT = {
    "id": "t1", "audio_url": "https://cdn.example/x", "status": "completed", "text": "hello",
    "language_code": "en_us", "audio_duration": 1, "words": [], "webhook_auth": False,
}


@pytest.fixture
def api(monkeypatch):
    """Local API. Set .check to how it answers the key check; see .requests."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def reply(self, body, status=200):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def record(self):
            path = self.path.split("?")[0]
            server.requests.append((self.command, path, self.client_address[1]))
            return path

        def do_GET(self):
            path = self.record()
            if path.endswith("/sentences"):
                self.reply({"id": "t1", "confidence": 1, "audio_duration": 1, "sentences": []})
            elif path != "/v2/transcript":
                self.reply(TRANSCRIPT)
            elif server.check == "drop":
                self.close_connection = True
            elif server.check == "hang":
                server.released.wait(10)
                self.close_connection = True
            else:
                self.reply({"error": "no"}, server.check)
                # Like a proxy that hangs up after an error without saying so
                self.close_connection = server.check != 200

        def do_POST(self):
            path = self.record()
            if "content-length" in self.headers:
                self.rfile.read(int(self.headers["content-length"]))
            else:
                while size := int(self.rfile.readline(), 16):
                    self.rfile.read(size + 2)
                self.rfile.readline()
            self.reply({"upload_url": "https://cdn.example/x"} if "upload" in path else TRANSCRIPT)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.check, server.requests, server.released = 200, [], threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(aai.settings, "base_url", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(aai.settings, "api_key", None)
    monkeypatch.setattr(aai.Client, "_default", None)
    yield server
    server.released.set()
    server.shutdown()
    server.server_close()


@pytest.fixture
def run(tmp_path):
    def _run(*args, size=BIG):
        audio = tmp_path / "audio.mp3"
        audio.write_bytes(bytes(size))
        return CliRunner().invoke(cli, [str(audio), "--api-key", KEY, *args])

    return _run


def _paths(api):
    return [path for _, path, _ in api.requests]


def test_rejected_key_stops_before_upload(api, run):
    api.check = 401
    result = run()
    assert result.exit_code == 1
    assert result.output == "Error: API key rejected by AssemblyAI (401)\n"
    assert _paths(api) == ["/v2/transcript"]


def test_rejected_key_json_error(api, run):
    api.check = 401
    result = run("-f", "json")
    assert result.exit_code == 1
    assert json.loads(result.output) == {"error": "API key rejected by AssemblyAI (401)"}


def test_good_key_check_reuses_the_connection(api, run):
    result = run()
    assert result.exit_code == 0, result.output
    assert _paths(api)[:3] == ["/v2/transcript", "/v2/upload", "/v2/transcript"]
    assert len({port for _, _, port in api.requests}) == 1


@pytest.mark.parametrize("answer", [403, 404, 429, 500, "drop", "hang"])
def test_only_a_401_stops_the_run(api, run, monkeypatch, answer):
    monkeypatch.setattr(AssemblyAIProvider, "_KEY_CHECK_TIMEOUT_SECONDS", 0.3)
    api.check = answer
    result = run()
    assert result.exit_code == 0, result.output
    assert "hello" in result.output
    assert _paths(api)[:2] == ["/v2/transcript", "/v2/upload"]


def test_small_file_skips_the_key_check(api, run):
    assert run(size=BIG - 1).exit_code == 0
    assert _paths(api)[0] == "/v2/upload"


def test_url_skips_the_key_check(api):
    result = CliRunner().invoke(cli, ["https://example.com/a.mp3", "--api-key", KEY])
    assert result.exit_code == 0, result.output
    assert api.requests[0][0] == "POST"


@pytest.mark.parametrize("dry_run", [[], ["--dry-run"]])
def test_misspelled_policies_stop_before_any_request(api, run, dry_run):
    args = ["--redact-pii", *dry_run]
    for policy in ("person_nam", "location", "phone"):
        args += ["--redact-policies", policy]
    result = run(*args)
    assert result.exit_code == 1
    assert result.output.startswith(
        "Error: Invalid value 'person_nam', 'phone' for redact_pii_policies: choose from "
    )
    assert "person_name, " in result.output
    assert result.output.count("\n") == 1
    assert list(json.loads(run(*args, "-f", "json").output)) == ["error"]
    assert api.requests == []


def test_every_option_passes_the_config_check():
    AssemblyAIProvider.check_config(AssemblyAIProvider.build_config_kwargs(
        language="en_us", speaker_labels=True, min_speakers=2, max_speakers=3,
        speaker_id_type="role", speaker_names=["Host"], sentiment=True, entities=True,
        topics=True, auto_chapters=True, summarize=True, content_safety=True,
        multichannel=True, redact_pii=True, filter_profanity=True, disfluencies=True,
        prompt="p", keyterms=["k"], language_detection=True,
    ))
