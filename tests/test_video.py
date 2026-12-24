"""Tests for sending only the audio track of a video."""

import hashlib
import json
import os
import shutil
import signal
import stat
import subprocess
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from transcribe_cli.providers.assemblyai import AssemblyAIProvider
from transcribe_cli.video import audio_track

VIDEO = {"codec_type": "video", "codec_name": "h264", "start_time": "0.0",
         "disposition": {"attached_pic": 0}}
COVER = {"codec_type": "video", "codec_name": "mjpeg", "disposition": {"attached_pic": 1}}
AAC = {"codec_type": "audio", "codec_name": "aac", "start_time": "0.0"}


@pytest.fixture(autouse=True)
def tmp(tmp_path, monkeypatch):
    """A private temp folder, so tests can check that nothing is left in it."""
    folder = tmp_path / "tmp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "visit.mp4"
    path.write_bytes(b"v" * 1000)
    return str(path)


class FakeFFmpeg:
    """Stands in for subprocess.run, answering as ffprobe and ffmpeg."""

    def __init__(self, streams=(VIDEO, AAC), audio=b"a" * 100, returncode=0, stderr=b"", raises=None):
        self.streams, self.audio, self.returncode = list(streams), audio, returncode
        self.stderr, self.raises = stderr, raises
        self.calls, self.modes = [], []

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        if cmd[0] == "/bin/ffprobe":
            out = json.dumps({"streams": self.streams, "format": {"start_time": "0.0"}})
            return subprocess.CompletedProcess(cmd, 0, out.encode(), b"")
        dest = cmd[-1].removeprefix("file:")
        self.modes.append(stat.S_IMODE(os.stat(dest).st_mode))
        with open(dest, "wb") as f:
            f.write(self.audio)
        if self.raises:
            raise self.raises
        return subprocess.CompletedProcess(cmd, self.returncode, b"", self.stderr)


@pytest.fixture
def fake(monkeypatch):
    def install(**kwargs):
        runner = FakeFFmpeg(**kwargs)
        monkeypatch.setattr("transcribe_cli.video.shutil.which", lambda name: f"/bin/{name}")
        monkeypatch.setattr("transcribe_cli.video.subprocess.run", runner)
        return runner
    return install


def test_video_yields_private_audio_copy(video, fake, tmp):
    runner, messages = fake(), []
    with audio_track(video, messages.append) as track:
        assert track.read() == b"a" * 100
        if os.name == "posix":
            assert runner.modes == [0o600]
            assert not list(tmp.iterdir())  # already unlinked while uploading
    assert track.closed
    assert not list(tmp.iterdir())
    assert "copy" in runner.calls[1]
    assert "visit.mp4" in messages[0] and "90% smaller" in messages[0]


@pytest.mark.parametrize("setup, reason", [
    ({"streams": [VIDEO]}, "0 audio tracks"),
    ({"streams": [VIDEO, AAC, AAC]}, "2 audio tracks"),
    ({"streams": [VIDEO, {**AAC, "codec_name": "wmav2"}]}, "wmav2"),
    ({"streams": [VIDEO, {**AAC, "start_time": "3.0"}]}, "3.00s into the video"),
    ({"streams": [VIDEO, {"codec_type": "audio", "codec_name": "aac"}]}, "unexpected ffprobe"),
    ({"returncode": 1, "stderr": b"No space left on device"}, "No space left"),
    ({"stderr": b"partial file"}, "partial file"),
    ({"raises": OSError("exec failed")}, "exec failed"),
    ({"audio": b"a" * 950}, "much smaller"),
])
def test_falls_back_to_whole_file(video, fake, tmp, setup, reason):
    fake(**setup)
    messages = []
    with audio_track(video, messages.append) as track:
        assert track is None
        assert not list(tmp.iterdir())
    assert len(messages) == 1
    assert "visit.mp4 whole" in messages[0] and reason in messages[0]


def test_missing_ffmpeg_falls_back(video, monkeypatch):
    monkeypatch.setattr("transcribe_cli.video.shutil.which", lambda name: None)
    messages = []
    with audio_track(video, messages.append) as track:
        assert track is None
    assert "install ffmpeg" in messages[0]


def test_cover_art_is_not_video(tmp_path, fake):
    path = tmp_path / "song.mp4"
    path.write_bytes(b"x" * 1000)
    runner, messages = fake(streams=[AAC, COVER]), []
    with audio_track(str(path), messages.append) as track:
        assert track is None
    assert len(runner.calls) == 1 and not messages


def test_audio_extensions_and_pipes_spawn_nothing(tmp_path, fake):
    runner = fake()
    path = tmp_path / "call.M4A"
    path.write_bytes(b"x")
    paths = [str(path), "https://example.com/v.mp4"]
    if hasattr(os, "mkfifo"):
        os.mkfifo(tmp_path / "pipe")
        paths.append(str(tmp_path / "pipe"))
    for p in paths:
        with audio_track(p) as track:
            assert track is None
    assert not runner.calls


def test_interrupt_while_copying_deletes_temp(video, fake, tmp):
    fake(raises=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        with audio_track(video):
            pass
    assert not list(tmp.iterdir())


@pytest.mark.skipif(os.name != "posix", reason="POSIX signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_kill_while_copying_deletes_temp(video, tmp, monkeypatch, name):
    signum = getattr(signal, name)
    if signal.getsignal(signum) != signal.SIG_DFL:
        pytest.skip(f"{name} is already handled here")
    runner = FakeFFmpeg()

    def run(cmd, **kwargs):
        result = runner(cmd, **kwargs)
        if cmd[0] == "/bin/ffmpeg":
            os.kill(os.getpid(), signum)
        return result

    monkeypatch.setattr("transcribe_cli.video.shutil.which", lambda n: f"/bin/{n}")
    monkeypatch.setattr("transcribe_cli.video.subprocess.run", run)
    with pytest.raises(SystemExit) as exit_info:
        with audio_track(video):
            pass
    assert exit_info.value.code == 128 + signum
    assert not list(tmp.iterdir())


@pytest.mark.parametrize("error", [RuntimeError("upload dropped"), KeyboardInterrupt()])
@pytest.mark.parametrize("progress", [False, True])
@patch("transcribe_cli.providers.assemblyai.aai")
def test_provider_uploads_track_and_names_original(mock_aai, video, fake, tmp, error, progress):
    fake()
    transcriber = mock_aai.Transcriber.return_value
    method = transcriber.submit if progress else transcriber.transcribe
    method.side_effect = error
    events = []
    options = {"progress_callback": events.append} if progress else {}
    with pytest.raises(type(error)):
        AssemblyAIProvider(api_key="k").transcribe(video, **options)
    sent = method.call_args.args[0]
    assert sent.closed and sent is not video
    assert not list(tmp.iterdir())
    if progress:
        assert events == [{"event": "uploading", "file": video}]


@patch("transcribe_cli.providers.assemblyai.aai")
def test_provider_sends_original_path_on_fallback(mock_aai, video, fake):
    fake(returncode=1)
    transcript = MagicMock(status="completed", text="", audio_duration=0)
    transcript.get_sentences.return_value = []
    mock_aai.Transcriber.return_value.transcribe.return_value = transcript
    AssemblyAIProvider(api_key="k").transcribe(video)
    assert mock_aai.Transcriber.return_value.transcribe.call_args.args[0] == video


# -- Real ffmpeg --

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not installed"
)


def _make_video(path, *codec, offset=0):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25:duration=5",
         "-itsoffset", str(offset), "-f", "lavfi", "-i", "sine=duration=4",
         *codec, str(path)],
        check=True,
    )
    return str(path)


def _decoded(path):
    pcm = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
         "-map", "0:a:0", "-f", "s16le", "-"],
        check=True, capture_output=True,
    ).stdout
    assert pcm
    return hashlib.md5(pcm).hexdigest()


@needs_ffmpeg
@pytest.mark.parametrize("filename, codec", [
    ("a: b.mp4", ["-c:v", "mpeg4", "-c:a", "aac"]),
    ("a.mov", ["-c:v", "mpeg4", "-b:v", "8M", "-c:a", "pcm_s16le"]),
    ("a.mkv", ["-c:v", "mpeg4", "-c:a", "aac"]),
])
def test_real_copy_decodes_identically(tmp_path, tmp, filename, codec):
    source = _make_video(tmp_path / filename, *codec)
    with audio_track(source) as track:
        assert track is not None
        (tmp_path / "sent").write_bytes(track.read())
    assert _decoded(tmp_path / "sent") == _decoded(source)
    assert not list(tmp.iterdir())


@needs_ffmpeg
def test_real_late_audio_is_sent_whole(tmp_path):
    source = _make_video(tmp_path / "late.mp4", "-c:v", "mpeg4", "-c:a", "aac", offset=3)
    messages = []
    with audio_track(source, messages.append) as track:
        assert track is None
    assert "into the video" in messages[0]


@needs_ffmpeg
def test_real_truncated_video_is_sent_whole(tmp_path):
    source = _make_video(
        tmp_path / "cut.mp4", "-c:v", "mpeg4", "-c:a", "aac", "-movflags", "+faststart")
    os.truncate(source, os.path.getsize(source) // 2)
    with audio_track(source) as track:
        assert track is None
