"""Combine several audio files into one with ffmpeg, so they transcribe as one job.

Inputs can be files, folders (audio/video files directly inside them) or glob
patterns. They are ordered and probed with ffprobe. Files that match are joined with
stream copy; otherwise they are re-encoded into a single FLAC file. Either way
the result sits in a private temporary folder that is removed when the
``merged_audio`` context manager exits, whether the job succeeds, fails or is
interrupted.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

AUDIO_EXTENSIONS = {
    ".aac", ".aif", ".aiff", ".amr", ".caf", ".flac", ".m4a", ".m4b", ".mka",
    ".mov", ".mp3", ".mp4", ".mpga", ".oga", ".ogg", ".opus", ".wav", ".weba",
    ".webm", ".wma", ".3gp",
}

ORDERS = ("name", "time", "given")

# 16 kHz mono is what speech models consume anyway; stereo is kept for
# --multichannel so each channel can still be transcribed separately.
SAMPLE_RATE = 16000

FFMPEG_MISSING = (
    "ffmpeg is needed to merge several recordings, but it isn't installed or "
    "isn't on your PATH. Install it (macOS: brew install ffmpeg, Debian/Ubuntu: "
    "sudo apt install ffmpeg, Windows: winget install ffmpeg) and try again."
)


class MergeError(RuntimeError):
    """A problem finding, probing or merging the input files."""


@dataclass
class AudioInput:
    path: Path
    duration: float | None = None
    created: datetime | None = None
    codec: str | None = None
    sample_rate: int | None = None
    channels: int | None = None
    audio_only: bool = False


@dataclass
class MergedSource:
    """Where one input file landed in the merged audio."""

    file: str
    start: float
    end: float

    def to_dict(self) -> dict:
        return {"file": self.file, "start": round(self.start, 3), "end": round(self.end, 3)}


def has_glob(value: str) -> bool:
    return any(ch in value for ch in "*?[")


def find_ffmpeg() -> tuple[str, str]:
    """Return paths to ffmpeg and ffprobe, or raise MergeError."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise MergeError(FFMPEG_MISSING)
    return ffmpeg, ffprobe


def _is_audio_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS and not path.name.startswith(".")


def expand_inputs(values: list[str] | tuple[str, ...]) -> list[Path]:
    """Turn the AUDIO arguments into a flat list of files.

    A folder contributes the audio/video files directly inside it (not
    subfolders). A pattern the shell didn't expand (quoted, or on Windows) is
    expanded here. Explicitly named files are kept whatever their extension.
    Duplicates are dropped, keeping the first occurrence.
    """
    files: list[Path] = []
    for value in values:
        path = Path(value).expanduser()
        if path.is_dir():
            found = sorted(p for p in path.iterdir() if _is_audio_file(p))
            if not found:
                raise MergeError(f"No audio files found in folder: {value}")
            files.extend(found)
        elif path.is_file():
            files.append(path)
        elif has_glob(value):
            found = sorted(
                Path(p) for p in glob.glob(os.path.expanduser(value)) if _is_audio_file(Path(p))
            )
            if not found:
                raise MergeError(f"No audio files match: {value}")
            files.extend(found)
        else:
            raise MergeError(f"File not found: {value}")

    seen: set[Path] = set()
    unique: list[Path] = []
    for f in files:
        key = f.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


def _natural_key(path: Path) -> list:
    """Sort 'Recording 2' before 'Recording 10'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def probe(path: Path, ffprobe: str) -> AudioInput:
    """Read duration and recording time; fail clearly if there's no audio."""
    cmd = [
        ffprobe, "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "unreadable"
        raise MergeError(f"Can't read {path.name} as audio: {detail}")
    info = json.loads(proc.stdout or "{}")
    streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise MergeError(f"{path.name} has no audio track.")
    fmt = info.get("format", {})
    duration = fmt.get("duration") or streams[0].get("duration")
    tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    stream_tags = {k.lower(): v for k, v in (streams[0].get("tags") or {}).items()}
    created = _parse_time(
        tags.get("com.apple.quicktime.creationdate")
        or tags.get("creation_time")
        or stream_tags.get("creation_time")
    )
    a = streams[0]
    return AudioInput(
        path=path,
        duration=float(duration) if duration else None,
        created=created,
        codec=a.get("codec_name"),
        sample_rate=int(a["sample_rate"]) if a.get("sample_rate") else None,
        channels=a.get("channels"),
        audio_only=len(info.get("streams", [])) == 1,
    )


def _sort_time(item: AudioInput) -> tuple:
    """Recording time from the file's metadata, else its modification time."""
    if item.created is not None:
        ts = item.created.timestamp()
    else:
        ts = item.path.stat().st_mtime
    return (ts, _natural_key(item.path))


def order_inputs(items: list[AudioInput], order: str) -> list[AudioInput]:
    if order == "given":
        return list(items)
    if order == "time":
        return sorted(items, key=_sort_time)
    if order == "name":
        return sorted(items, key=lambda i: _natural_key(i.path))
    raise ValueError(f"Unknown order: {order}")


def plan(values, order: str, ffprobe: str | None = None) -> list[AudioInput]:
    """Expand and order inputs. Probes each file when ffprobe is given."""
    paths = expand_inputs(values)
    if ffprobe:
        items = [probe(p, ffprobe) for p in paths]
    else:
        items = [AudioInput(path=p) for p in paths]
    return order_inputs(items, order)


def sources_for(items: list[AudioInput]) -> list[MergedSource]:
    out = []
    t = 0.0
    for item in items:
        d = item.duration or 0.0
        out.append(MergedSource(file=item.path.name, start=t, end=t + d))
        t += d
    return out


# Codecs whose packets can be joined as-is, and the container to put them in.
COPY_CONTAINERS = {
    "aac": ".m4a", "alac": ".m4a", "mp3": ".mp3", "flac": ".flac", "pcm_s16le": ".wav",
}


def copy_extension(items: list[AudioInput]) -> str | None:
    """Container extension if the inputs can be joined without re-encoding.

    Only when every file has the same codec, sample rate and channel count and
    holds nothing but that one audio track. Mixing sample rates under stream
    copy gives a file with the wrong duration, so anything else is re-encoded.
    """
    if not items or not all(i.audio_only for i in items):
        return None
    first = items[0]
    if first.codec not in COPY_CONTAINERS or not first.sample_rate or not first.channels:
        return None
    if any((i.codec, i.sample_rate, i.channels) != (first.codec, first.sample_rate, first.channels)
           for i in items):
        return None
    return COPY_CONTAINERS[first.codec]


def _concat_copy(items: list[AudioInput], dest: Path, ffmpeg: str) -> None:
    """Join matching files packet by packet (no decode, no re-encode)."""
    listing = dest.parent / "inputs.txt"
    lines = []
    for item in items:
        escaped = str(item.path.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", str(listing),
        "-map", "0:a:0", "-vn", "-c", "copy", str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise MergeError(f"ffmpeg couldn't join the files: {detail}")


def _concat(items: list[AudioInput], dest: Path, ffmpeg: str, channels: int) -> None:
    layout = "mono" if channels == 1 else "stereo"
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    for item in items:
        cmd += ["-i", str(item.path)]
    # Normalize each input (codec, rate, channels) before joining, so mixed
    # formats like m4a + mp3 + wav concatenate cleanly.
    chains = [
        f"[{i}:a:0]aresample={SAMPLE_RATE},"
        f"aformat=sample_fmts=s16:sample_rates={SAMPLE_RATE}:channel_layouts={layout}[a{i}]"
        for i in range(len(items))
    ]
    joined = "".join(f"[a{i}]" for i in range(len(items)))
    graph = ";".join(chains) + f";{joined}concat=n={len(items)}:v=0:a=1[out]"
    cmd += ["-filter_complex", graph, "-map", "[out]", "-vn", "-c:a", "flac", str(dest)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise MergeError(f"ffmpeg couldn't merge the files: {detail}")


@contextmanager
def merged_audio(
    items: list[AudioInput], *, ffmpeg: str, channels: int = 1, copy: bool = True,
) -> Iterator[Path]:
    """Yield the path of the merged audio; delete it (and its folder) on exit.

    Files that already match (same codec, sample rate and channels, like a
    batch of phone recordings) are joined with stream copy, which is faster
    and keeps the upload at the size of the originals. Anything else is
    converted to 16 kHz FLAC first. Pass copy=False to always convert.
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="transcribe-merge-"))  # mode 0700
    try:
        ext = copy_extension(items) if copy else None
        if ext:
            dest = tmp_dir / f"merged{ext}"
            _concat_copy(items, dest, ffmpeg)
        else:
            dest = tmp_dir / "merged.flac"
            _concat(items, dest, ffmpeg, channels)
        yield dest
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
