"""Tests for sending only the audio track of a video."""

import hashlib
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from transcribe_cli.providers.assemblyai import AssemblyAIProvider
from transcribe_cli.video import audio_track

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="elsewhere, videos are always uploaded whole"
)

VIDEO = {"codec_type": "video", "codec_name": "h264", "start_time": "0.0",
         "disposition": {"attached_pic": 0}}
COVER = {"codec_type": "video", "codec_name": "mjpeg", "disposition": {"attached_pic": 1}}
AAC = {"index": 1, "codec_type": "audio", "codec_name": "aac", "codec_tag_string": "mp4a",
       "start_time": "0.0", "disposition": {"default": 1}}
# The Spatial Audio track of an iPhone 16 video, which ffprobe gives no codec name
APAC = {"index": 2, "codec_type": "audio", "codec_tag_string": "apac", "start_time": "0.0",
        "disposition": {"default": 0}}


@pytest.fixture(autouse=True)
def tmp(tmp_path, monkeypatch):
    """A private temp folder, so tests can check that nothing is left in it."""
    folder = tmp_path / "tmp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    monkeypatch.setattr("transcribe_cli.video.MIN_VIDEO_BYTES", 1000)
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
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        if cmd[0] == "/bin/ffprobe":
            out = json.dumps({"streams": self.streams, "format": {"start_time": "0.0"}})
            return subprocess.CompletedProcess(cmd, 0, out.encode(), b"")
        kwargs["stdout"].write(self.audio)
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


def test_video_yields_unnamed_audio_copy(video, fake, tmp):
    runner, messages = fake(stderr=b"[mov @ 0x1] [warning] unknown codec"), []
    with audio_track(video, messages.append) as track:
        assert track.read() == b"a" * 100
        assert not list(tmp.iterdir())
    assert track.closed
    assert "copy" in runner.calls[1]
    assert "visit.mp4" in messages[0] and "90% smaller" in messages[0]


@pytest.mark.parametrize("setup, reason", [
    ({"streams": [VIDEO]}, "0 audio tracks"),
    ({"streams": [VIDEO, AAC, AAC]}, "2 audio tracks"),
    ({"streams": [VIDEO, {**AAC, "disposition": {"default": 0}}, APAC]}, "2 audio tracks"),
    ({"streams": [VIDEO, APAC]}, "unknown, not aac"),
    ({"streams": [VIDEO, {**AAC, "codec_name": "pcm_s16le"}]}, "pcm_s16le, not aac"),
    ({"streams": [VIDEO, {**AAC, "start_time": "3.0"}]}, "3.00s into the video"),
    ({"streams": [VIDEO, {"codec_type": "audio", "codec_name": "aac"}]}, "unexpected ffprobe"),
    ({"returncode": 1, "stderr": b"[error] No space left on device"}, "No space left"),
    ({"stderr": b"[mov @ 0x1] [error] partial file"}, "partial file"),
    ({"stderr": b"[ipod @ 0x1] [warning] Non-monotonic DTS"}, "Non-monotonic"),
    ({"raises": OSError("exec failed")}, "exec failed"),
    ({"audio": b"a" * 950}, "much smaller"),
    ({"audio": b""}, "much smaller"),
])
def test_falls_back_to_whole_file(video, fake, tmp, setup, reason):
    fake(**setup)
    messages = []
    with audio_track(video, messages.append) as track:
        assert track is None
        assert not list(tmp.iterdir())
    assert len(messages) == 1
    assert "visit.mp4 whole" in messages[0] and reason in messages[0]


def test_spatial_audio_video_sends_its_aac_track(video, fake):
    runner = fake(streams=[VIDEO, APAC, {**AAC, "index": 3}])
    with audio_track(video) as track:
        assert track is not None
    ffmpeg = runner.calls[1]
    assert ffmpeg[ffmpeg.index("-map") + 1] == "0:3"


def test_small_video_spawns_nothing(tmp_path, fake):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"v" * 999)
    runner, messages = fake(), []
    with audio_track(str(path), messages.append) as track:
        assert track is None
    assert not runner.calls and "already small" in messages[0]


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


@pytest.mark.parametrize("name", ["SIGKILL", "SIGTERM"])
def test_kill_while_copying_leaves_nothing(video, tmp, name):
    script = f"""
import json, os, signal, subprocess, tempfile
from transcribe_cli import video
def run(cmd, stdout=None, **kwargs):
    if "ffprobe" in cmd[0]:
        info = {{"streams": {[VIDEO, AAC]!r}, "format": {{"start_time": "0.0"}}}}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(info).encode(), b"")
    stdout.write(b"a" * 100)
    stdout.flush()
    os.kill(os.getpid(), signal.{name})
video.MIN_VIDEO_BYTES = 0
video.shutil.which = lambda name: "/bin/" + name
video.subprocess.run = run
tempfile.tempdir = {str(tmp)!r}
with video.audio_track({video!r}):
    pass
"""
    proc = subprocess.run([sys.executable, "-c", script])
    assert proc.returncode == -getattr(signal, name)
    assert not list(tmp.iterdir())


@pytest.mark.parametrize("error", [RuntimeError("upload dropped"), KeyboardInterrupt()])
@pytest.mark.parametrize("progress", [False, True])
@patch("transcribe_cli.providers.assemblyai.aai")
def test_provider_uploads_track_and_names_original(mock_aai, video, fake, tmp, error, progress):
    fake()
    method = mock_aai.Transcriber.return_value.submit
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
    mock_aai.Transcriber.return_value.submit.return_value = transcript
    mock_aai.Transcript.from_response.return_value = transcript
    mock_aai.api.get_transcript.return_value = transcript
    AssemblyAIProvider(api_key="k").transcribe(video)
    assert mock_aai.Transcriber.return_value.submit.call_args.args[0] == video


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


def _pcm(path):
    pcm = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
         "-map", "0:a:0", "-f", "s16le", "-"],
        check=True, capture_output=True,
    ).stdout
    assert pcm
    return pcm


def _decoded(path):
    return hashlib.md5(_pcm(path)).hexdigest()


@needs_ffmpeg
@pytest.mark.parametrize("filename, max_shift_seconds", [
    ("a: b.mp4", 0),
    ("a.mov", 0),
    # Matroska rounds times to 1 ms, so newer ffmpeg can place the copy that much later
    ("a.mkv", 0.001),
])
def test_real_copy_decodes_identically(tmp_path, tmp, filename, max_shift_seconds):
    source = _make_video(tmp_path / filename, "-c:v", "mpeg4", "-c:a", "aac")
    with audio_track(source) as track:
        assert track is not None
        (tmp_path / "sent").write_bytes(track.read())
    sent, original = _pcm(tmp_path / "sent"), _pcm(source)
    # Every original sample is there, unchanged, at most this much later
    assert 0 <= sent.find(original) <= max_shift_seconds * 44100 * 2  # 16-bit mono
    assert len(sent) - len(original) <= 2 * max_shift_seconds * 44100 * 2
    assert not list(tmp.iterdir())


@needs_ffmpeg
def test_real_trimmed_video_keeps_timing(tmp_path):
    """A lossless trim hides the cut part behind an edit list, which must survive."""
    whole = _make_video(tmp_path / "whole.mp4", "-c:v", "mpeg4", "-g", "50", "-c:a", "aac")
    source = tmp_path / "trimmed.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", "1.3", "-i", whole,
                    "-c", "copy", str(source)], check=True)
    with audio_track(str(source)) as track:
        (tmp_path / "sent").write_bytes(track.read())
    assert _decoded(tmp_path / "sent") == _decoded(source)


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


def _box(kind, body):
    return struct.pack(">I4s", len(body) + 8, kind) + body


def _boxes(data):
    """Split MP4 data into (type, body) pairs."""
    pos = 0
    while pos < len(data):
        size, kind = struct.unpack_from(">I4s", data, pos)
        yield kind, data[pos + 8:pos + size]
        pos += size


def _keep_pieces(source, dest, pieces):
    """Edit an MP4 the way phones do: list the (start, seconds) pieces to play."""
    top = list(_boxes(open(source, "rb").read()))
    assert top[-1][0] == b"moov"  # last, so that growing it moves no media data
    moov = list(_boxes(top.pop()[1]))
    movie_scale = struct.unpack_from(">I", dict(moov)[b"mvhd"], 12)[0]
    new = b""
    for kind, body in moov:
        if kind == b"trak":
            parts = [(k, b) for k, b in _boxes(body) if k != b"edts"]
            mdhd = dict(_boxes(dict(parts)[b"mdia"]))[b"mdhd"]
            scale = struct.unpack_from(">I", mdhd, 12)[0]
            edits = struct.pack(">II", 0, len(pieces)) + b"".join(
                struct.pack(">IiI", seconds * movie_scale, start * scale, 0x10000)
                for start, seconds in pieces
            )
            parts.insert(1, (b"edts", _box(b"elst", edits)))
            body = b"".join(_box(k, b) for k, b in parts)
        new += _box(kind, body)
    with open(dest, "wb") as f:
        f.write(b"".join(_box(k, b) for k, b in [*top, (b"moov", new)]))
    return str(dest)


@needs_ffmpeg
def test_real_video_with_a_piece_cut_out_is_sent_whole(tmp_path):
    """Copying would keep part of the cut piece and shift every later timestamp.

    Only ffmpeg's warning reveals this, so run it against real ffmpeg versions.
    """
    whole = _make_video(tmp_path / "whole.mp4", "-c:v", "mpeg4", "-c:a", "aac")
    one_piece = _keep_pieces(whole, tmp_path / "one.mp4", [(1, 2)])
    with audio_track(one_piece) as track:
        (tmp_path / "sent").write_bytes(track.read())
    assert _decoded(tmp_path / "sent") == _decoded(one_piece)

    two_pieces = _keep_pieces(whole, tmp_path / "two.mp4", [(0, 1), (3, 1)])
    messages = []
    with audio_track(two_pieces, messages.append) as track:
        assert track is None
    assert "monoton" in messages[0]
