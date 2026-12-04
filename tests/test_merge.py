"""Tests for merging several recordings. Uses the real ffmpeg; AssemblyAI is mocked."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from transcribe_cli.base import TranscriptionResult
from transcribe_cli.cli import cli
from transcribe_cli.merge import (
    MergeError,
    expand_inputs,
    find_ffmpeg,
    merged_audio,
    order_inputs,
    plan,
    probe,
)

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not installed"
)


def make_tone(path: Path, seconds: float, *, freq: int = 440, rate: int = 44100,
              channels: int = 1, creation_time: str | None = None) -> Path:
    """Write a real audio file with ffmpeg; the codec follows the extension."""
    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate={rate}:duration={seconds}",
        "-ac", str(channels),
    ]
    if creation_time:
        cmd += ["-metadata", f"creation_time={creation_time}"]
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    return path


def duration_of(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def stream_info(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)["streams"][0]


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def recordings(tmp_path):
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("ffmpeg not installed")
    """Three short phone-style recordings in mixed formats, numbered like iOS names."""
    folder = tmp_path / "visit"
    folder.mkdir()
    make_tone(folder / "Recording 10.m4a", 1.0, rate=48000,
              creation_time="2026-11-20T10:05:00Z")
    make_tone(folder / "Recording 2.mp3", 1.5, rate=44100,
              creation_time="2026-11-20T10:20:00Z")
    # WAV has no recording-time tag, so --order time falls back to mtime.
    wav = make_tone(folder / "Recording 9.wav", 0.5, rate=22050, channels=2)
    t = datetime(2026, 11, 20, 9, 55, tzinfo=timezone.utc).timestamp()
    os.utime(wav, (t, t))
    (folder / "notes.txt").write_text("not audio")
    (folder / ".DS_Store").write_bytes(b"\0")
    return folder


# -- Finding and ordering inputs --------------------------------------------

def test_folder_expands_to_audio_files_only(recordings):
    names = sorted(p.name for p in expand_inputs([str(recordings)]))
    assert names == ["Recording 10.m4a", "Recording 2.mp3", "Recording 9.wav"]


def test_quoted_glob_is_expanded(recordings):
    names = sorted(p.name for p in expand_inputs([str(recordings / "Recording *")]))
    assert len(names) == 3


def test_duplicates_are_dropped(recordings):
    f = str(recordings / "Recording 2.mp3")
    assert len(expand_inputs([f, f, str(recordings)])) == 3


def test_missing_file_and_empty_folder_errors(tmp_path):
    with pytest.raises(MergeError, match="File not found"):
        expand_inputs([str(tmp_path / "nope.m4a")])
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(MergeError, match="No audio files found"):
        expand_inputs([str(empty)])
    with pytest.raises(MergeError, match="No audio files match"):
        expand_inputs([str(tmp_path / "*.m4a")])


def test_name_order_is_natural(recordings):
    items = plan([str(recordings)], "name")
    assert [i.path.name for i in items] == [
        "Recording 2.mp3", "Recording 9.wav", "Recording 10.m4a",
    ]


@needs_ffmpeg
def test_time_order_uses_recording_time_from_metadata(recordings):
    _, ffprobe = find_ffmpeg()
    items = plan([str(recordings)], "time", ffprobe)
    assert [i.path.name for i in items] == [
        "Recording 9.wav", "Recording 10.m4a", "Recording 2.mp3",
    ]


def test_time_order_falls_back_to_modified_time(tmp_path):
    from transcribe_cli.merge import AudioInput

    a, b = tmp_path / "a.m4a", tmp_path / "b.m4a"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    os.utime(a, (2_000_000_000, 2_000_000_000))
    os.utime(b, (1_000_000_000, 1_000_000_000))
    ordered = order_inputs([AudioInput(a), AudioInput(b)], "time")
    assert [i.path.name for i in ordered] == ["b.m4a", "a.m4a"]


def test_given_order_is_kept(recordings):
    args = [str(recordings / n) for n in ("Recording 9.wav", "Recording 2.mp3", "Recording 10.m4a")]
    assert [i.path.name for i in plan(args, "given")] == [Path(a).name for a in args]


# -- Probing ------------------------------------------------------------------

@needs_ffmpeg
def test_probe_rejects_non_audio(tmp_path):
    _, ffprobe = find_ffmpeg()
    fake = tmp_path / "fake.m4a"
    fake.write_text("hello")
    with pytest.raises(MergeError, match="Can't read fake.m4a"):
        probe(fake, ffprobe)


@needs_ffmpeg
def test_probe_rejects_video_without_audio(tmp_path):
    _, ffprobe = find_ffmpeg()
    video = tmp_path / "silent.mp4"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", "color=c=black:s=64x64:d=0.5", "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )
    with pytest.raises(MergeError, match="no audio track"):
        probe(video, ffprobe)


def test_missing_ffmpeg_is_a_clear_error():
    with patch("transcribe_cli.merge.shutil.which", return_value=None):
        with pytest.raises(MergeError, match="brew install ffmpeg"):
            find_ffmpeg()


# -- Merging ------------------------------------------------------------------

@needs_ffmpeg
def test_merge_mixed_formats_then_cleans_up(recordings):
    ffmpeg, ffprobe = find_ffmpeg()
    items = plan([str(recordings)], "name", ffprobe)
    with merged_audio(items, ffmpeg=ffmpeg) as merged:
        assert merged.exists()
        tmp_dir = merged.parent
        assert oct(tmp_dir.stat().st_mode & 0o777) == "0o700"
        assert duration_of(merged) == pytest.approx(3.0, abs=0.1)
        info = stream_info(merged)
        assert info["codec_name"] == "flac"
        assert info["channels"] == 1
        assert info["sample_rate"] == "16000"
    assert not tmp_dir.exists()


@needs_ffmpeg
def test_merge_keeps_stereo_for_multichannel(recordings):
    ffmpeg, ffprobe = find_ffmpeg()
    items = plan([str(recordings)], "name", ffprobe)
    with merged_audio(items, ffmpeg=ffmpeg, channels=2) as merged:
        assert stream_info(merged)["channels"] == 2


@needs_ffmpeg
def test_temp_files_removed_when_transcription_fails(recordings):
    ffmpeg, ffprobe = find_ffmpeg()
    items = plan([str(recordings)], "name", ffprobe)
    seen = {}
    with pytest.raises(KeyboardInterrupt):
        with merged_audio(items, ffmpeg=ffmpeg) as merged:
            seen["dir"] = merged.parent
            raise KeyboardInterrupt
    assert not seen["dir"].exists()


# -- CLI ------------------------------------------------------------------------

def _fake_provider(seen: dict):
    def fake_transcribe(path, **options):
        path = Path(path)
        seen["path"] = path
        seen["existed"] = path.exists()
        seen["duration"] = duration_of(path)
        seen["options"] = options
        return TranscriptionResult(text="merged transcript", metadata={"id": "t1"})

    provider = MagicMock()
    provider.timed_transcribe.side_effect = fake_transcribe
    return provider


@needs_ffmpeg
def test_cli_merges_files_and_passes_medical_and_speakers(runner, recordings):
    seen: dict = {}
    files = [str(recordings / n) for n in ("Recording 10.m4a", "Recording 2.mp3")]
    with patch("transcribe_cli.providers.get_provider", return_value=_fake_provider(seen)):
        out = runner.invoke(cli, [*files, "--medical", "--speaker-labels",
                                  "-f", "json", "--api-key", "k"])
    assert out.exit_code == 0, out.output
    assert seen["existed"]
    assert seen["duration"] == pytest.approx(2.5, abs=0.1)
    assert seen["options"]["medical"] is True
    assert seen["options"]["speaker_labels"] is True
    assert not seen["path"].exists()
    assert not seen["path"].parent.exists()
    data = json.loads(out.output)
    sources = data["metadata"]["merged_from"]
    # name order: 2 before 10
    assert [s["file"] for s in sources] == ["Recording 2.mp3", "Recording 10.m4a"]
    assert sources[0]["start"] == 0
    assert sources[1]["start"] == pytest.approx(1.5, abs=0.05)


@needs_ffmpeg
def test_cli_folder_with_time_order_and_verbose(runner, recordings):
    seen: dict = {}
    with patch("transcribe_cli.providers.get_provider", return_value=_fake_provider(seen)):
        out = runner.invoke(cli, [str(recordings), "--order", "time", "-v", "--api-key", "k"])
    assert out.exit_code == 0, out.output
    assert seen["duration"] == pytest.approx(3.0, abs=0.1)
    assert "Merging 3 files (time order)" in out.output
    assert out.output.index("Recording 9.wav") < out.output.index("Recording 2.mp3")
    assert not seen["path"].exists()


@needs_ffmpeg
def test_cli_cleans_up_when_api_errors(runner, recordings):
    seen: dict = {}

    def boom(path, **options):
        seen["path"] = Path(path)
        raise RuntimeError("upload failed")

    provider = MagicMock()
    provider.timed_transcribe.side_effect = boom
    with patch("transcribe_cli.providers.get_provider", return_value=provider):
        out = runner.invoke(cli, [str(recordings), "--api-key", "k"])
    assert out.exit_code == 1
    assert "upload failed" in out.output
    assert not seen["path"].parent.exists()


def test_cli_ffmpeg_missing(runner, recordings):
    with patch("transcribe_cli.merge.shutil.which", return_value=None):
        with patch("transcribe_cli.providers.get_provider") as mock_get:
            out = runner.invoke(cli, [str(recordings), "--api-key", "k"])
    assert out.exit_code == 2
    assert "ffmpeg is needed to merge" in out.output
    mock_get.assert_not_called()


def test_cli_refuses_url_in_merge(runner, recordings):
    out = runner.invoke(cli, [str(recordings / "Recording 2.mp3"),
                              "https://example.com/a.mp3", "--api-key", "k"])
    assert out.exit_code == 2
    assert "URLs can't be merged" in out.output


def test_cli_missing_file_among_several(runner, recordings):
    out = runner.invoke(cli, [str(recordings / "Recording 2.mp3"),
                              str(recordings / "nope.m4a"), "--api-key", "k"])
    assert out.exit_code == 2
    assert "File not found" in out.output


@needs_ffmpeg
def test_cli_dry_run_shows_order_and_offsets(runner, recordings):
    with patch.dict("os.environ", {}, clear=True):
        out = runner.invoke(cli, [str(recordings), "--dry-run"])
    assert out.exit_code == 0, out.output
    data = json.loads(out.output)
    assert [Path(a).name for a in data["audio"]] == [
        "Recording 2.mp3", "Recording 9.wav", "Recording 10.m4a",
    ]
    assert data["merge"]["ffmpeg_found"] is True
    assert data["merge"]["sources"][2]["start"] == pytest.approx(2.0, abs=0.05)


def test_single_file_path_unchanged(runner, tmp_path):
    audio = tmp_path / "one.mp3"
    audio.write_bytes(b"fake")
    provider = MagicMock()
    provider.timed_transcribe.return_value = TranscriptionResult(text="hi")
    with patch("transcribe_cli.providers.get_provider", return_value=provider):
        out = runner.invoke(cli, [str(audio), "--api-key", "k"])
    assert out.exit_code == 0
    assert provider.timed_transcribe.call_args.args[0] == str(audio)
