"""Copy the audio track out of a video, so only the audio is uploaded.

The track is copied, never re-encoded. Anything unusual (no ffmpeg, several
audio tracks, an unexpected codec, an ffmpeg error) means the original file is
uploaded instead: this is only ever a shortcut, never a reason to fail.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

# Never worth probing: these hold audio, so they are uploaded as they are.
AUDIO_ONLY_EXTENSIONS = {
    ".aac", ".ac3", ".aif", ".aiff", ".amr", ".au", ".caf", ".flac", ".m4a", ".m4b",
    ".mka", ".mp3", ".mpga", ".oga", ".ogg", ".opus", ".wav", ".weba", ".wma",
}

# Audio that starts later than the video loses its offset once it is on its
# own, which would shift every timestamp. Smaller offsets are codec padding.
MAX_OFFSET_SECONDS = 0.05

# Smaller files upload in under half a second at 100 Mbps, about what starting
# ffprobe and ffmpeg can cost on a busy machine.
MIN_VIDEO_BYTES = 5_000_000

# Send the original unless the copy is at least 10% smaller.
MAX_SIZE_RATIO = 0.9


class _KeepOriginal(Exception):
    """Why a video is uploaded whole."""


def _pick_track(path: str, ffprobe: str) -> int | None:
    """Return the index of the audio stream to send; None if there is no video."""
    proc = subprocess.run(
        [
            ffprobe, "-v", "error", "-print_format", "json", "-show_entries",
            "format=start_time:stream=index,codec_type,codec_name,codec_tag_string,start_time"
            ":stream_disposition=default,attached_pic",
            f"file:{path}",
        ],
        stdin=subprocess.DEVNULL, capture_output=True,
    )
    if proc.returncode != 0:
        raise _KeepOriginal("ffprobe can't read it")
    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    if not any(
        s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
        for s in streams
    ):
        return None

    audio = [s for s in streams if s.get("codec_type") == "audio"]
    # iPhone 16 and later add a Spatial Audio (apac) version of the same recording;
    # the default AAC track is its fallback (Apple TN3177)
    ordinary = [s for s in audio if s.get("codec_tag_string") != "apac"]
    if len(ordinary) == 1 and ordinary[0].get("disposition", {}).get("default"):
        audio = ordinary
    if len(audio) != 1:
        raise _KeepOriginal(f"it has {len(audio)} audio tracks")
    codec = audio[0].get("codec_name", "unknown")
    # AAC is what phones, screen recorders and meeting apps record. Copying PCM
    # to wav loses the start of a trimmed video's edit list, shifting timestamps.
    if codec != "aac":
        raise _KeepOriginal(f"its audio is {codec}, not aac")
    # A missing start time raises KeyError: the offset is unknown, so keep the original
    offset = float(audio[0]["start_time"]) - float(info["format"]["start_time"])
    if abs(offset) > MAX_OFFSET_SECONDS:
        raise _KeepOriginal(f"its audio starts {offset:.2f}s into the video")
    return audio[0]["index"]


def _copy_audio(path: str, dest: BinaryIO, index: int, ffmpeg: str) -> None:
    proc = subprocess.run(
        [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "level+warning", "-y",
            "-i", f"file:{path}", "-map", f"0:{index}", "-c:a", "copy",
            "-map_metadata", "-1", "-map_chapters", "-1",
            # m4a. Not "-": ffmpeg can't seek that, and m4a needs seeking
            "-f", "ipod", "file:/dev/stdout",
        ],
        stdin=subprocess.DEVNULL, stdout=dest, stderr=subprocess.PIPE,
    )
    # ffmpeg exits 0 on some damaged inputs, so any reported error counts. So does
    # its "Non-monotonic DTS" warning: a video with a piece cut out of the middle,
    # where copying would keep part of that piece and shift later timestamps.
    problems = [
        line for line in proc.stderr.decode(errors="replace").splitlines()
        if "[error]" in line or "[fatal]" in line or "monoton" in line
    ]
    if proc.returncode != 0 or problems:
        raise _KeepOriginal(f"ffmpeg: {problems[-1] if problems else proc.returncode}")


@contextmanager
def audio_track(
    path: str, log: Callable[[str], None] | None = None,
) -> Iterator[BinaryIO | None]:
    """Yield an open copy of a video's audio track, or None to upload ``path`` itself.

    The copy never has a name on disk, so nothing is left behind however the
    process ends.
    """
    log = log or (lambda message: None)
    # Probing a pipe such as /dev/stdin would swallow its data
    if Path(path).suffix.lower() in AUDIO_ONLY_EXTENSIONS or not os.path.isfile(path):
        yield None
        return

    name = Path(path).name
    before = os.path.getsize(path)
    copy: BinaryIO | None = None
    try:
        try:
            if before < MIN_VIDEO_BYTES:
                raise _KeepOriginal("it is already small")
            if os.name != "posix":  # no /dev/stdout
                raise _KeepOriginal("sending only the audio needs macOS or Linux")
            ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
            if not ffmpeg or not ffprobe:
                raise _KeepOriginal("install ffmpeg to send only the audio of videos")
            index = _pick_track(path, ffprobe)
            if index is not None:
                track = tempfile.TemporaryFile()
                try:
                    _copy_audio(path, track, index, ffmpeg)
                    after = track.seek(0, os.SEEK_END)
                    track.seek(0)
                    if not 0 < after <= MAX_SIZE_RATIO * before:
                        raise _KeepOriginal("the audio track alone isn't much smaller")
                    copy = track
                finally:
                    if copy is None:
                        track.close()
                log(
                    f"Uploading only the audio track of {name}: {after / 1e6:.1f} MB "
                    f"instead of {before / 1e6:.1f} MB ({1 - after / before:.0%} smaller)"
                )
        except (_KeepOriginal, OSError, ValueError, KeyError) as e:
            reason = str(e) if isinstance(e, (_KeepOriginal, OSError)) else "unexpected ffprobe output"
            log(f"Uploading {name} whole: {reason}")
        yield copy
    finally:
        if copy:
            copy.close()
