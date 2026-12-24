"""Copy the audio track out of a video, so only the audio is uploaded.

The track is copied, never re-encoded. Anything unusual (no ffmpeg, several
audio tracks, an unexpected codec, an ffmpeg error) means the original file is
uploaded instead: this is only ever a shortcut, never a reason to fail.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import BinaryIO

# Never worth probing: these hold audio, so they are uploaded as they are.
AUDIO_ONLY_EXTENSIONS = {
    ".aac", ".ac3", ".aif", ".aiff", ".amr", ".au", ".caf", ".flac", ".m4a", ".m4b",
    ".mka", ".mp3", ".mpga", ".oga", ".ogg", ".opus", ".wav", ".weba", ".wma",
}

# Audio codec -> ffmpeg muxer, limited to containers AssemblyAI accepts
# (m4a, webm, wav) that hold the codec without re-encoding.
MUXERS = {
    "aac": "ipod", "alac": "ipod", "ac3": "ipod",
    "opus": "webm", "vorbis": "webm",
    "pcm_s16le": "wav", "pcm_s24le": "wav",
}

# Audio that starts later than the video loses its offset once it is on its
# own, which would shift every timestamp. Smaller offsets are codec padding.
MAX_OFFSET_SECONDS = 0.05

# Send the original unless the copy is at least 10% smaller.
MAX_SIZE_RATIO = 0.9


class _KeepOriginal(Exception):
    """Why a video is uploaded whole."""


def _muxer_for(path: str, ffprobe: str) -> str | None:
    """Pick the output format; None if the file has no video to leave out."""
    proc = subprocess.run(
        [
            ffprobe, "-v", "error", "-print_format", "json", "-show_entries",
            "format=start_time:stream=codec_type,codec_name,start_time"
            ":stream_disposition=attached_pic",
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
    if len(audio) != 1:
        raise _KeepOriginal(f"it has {len(audio)} audio tracks")
    codec = audio[0].get("codec_name", "unknown")
    if codec not in MUXERS:
        raise _KeepOriginal(f"its {codec} audio can't be copied to a supported format")
    # A missing start time raises KeyError: the offset is unknown, so keep the original
    offset = float(audio[0]["start_time"]) - float(info["format"]["start_time"])
    if abs(offset) > MAX_OFFSET_SECONDS:
        raise _KeepOriginal(f"its audio starts {offset:.2f}s into the video")
    return MUXERS[codec]


def _copy_audio(path: str, dest: str, muxer: str, ffmpeg: str) -> None:
    proc = subprocess.run(
        [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", f"file:{path}", "-map", "0:a:0", "-c:a", "copy",
            "-map_metadata", "-1", "-map_chapters", "-1", "-f", muxer, f"file:{dest}",
        ],
        stdin=subprocess.DEVNULL, capture_output=True,
    )
    # ffmpeg exits 0 on some damaged inputs, so any reported error counts
    if proc.returncode != 0 or proc.stderr.strip():
        lines = proc.stderr.decode(errors="replace").strip().splitlines()
        raise _KeepOriginal(f"ffmpeg failed: {lines[-1] if lines else proc.returncode}")
    if os.path.getsize(dest) > MAX_SIZE_RATIO * os.path.getsize(path):
        raise _KeepOriginal("the audio track alone isn't much smaller")


@contextmanager
def _exit_cleanly_when_killed() -> Iterator[None]:
    """Let cleanup run if the terminal closes or a timeout kills us mid-copy."""
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for name in ("SIGTERM", "SIGHUP"):
            signum = getattr(signal, name, None)  # no SIGHUP on Windows
            # Leave other handlers alone, including nohup's "ignore"
            if signum and signal.getsignal(signum) == signal.SIG_DFL:
                previous[signum] = signal.signal(signum, lambda n, frame: sys.exit(128 + n))
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


@contextmanager
def audio_track(
    path: str, log: Callable[[str], None] | None = None,
) -> Iterator[BinaryIO | None]:
    """Yield an open copy of a video's audio track, or None to upload ``path`` itself.

    The copy is readable only by the user. Its name is removed as soon as it
    is open, so nothing is left behind even if the process is later killed.
    """
    log = log or (lambda message: None)
    # Probing a pipe such as /dev/stdin would swallow its data
    if Path(path).suffix.lower() in AUDIO_ONLY_EXTENSIONS or not os.path.isfile(path):
        yield None
        return

    name = Path(path).name
    copy: BinaryIO | None = None
    tmp: str | None = None
    try:
        try:
            ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
            if not ffmpeg or not ffprobe:
                raise _KeepOriginal("install ffmpeg to send only the audio of videos")
            muxer = _muxer_for(path, ffprobe)
            if muxer:
                with _exit_cleanly_when_killed():
                    try:
                        fd, tmp = tempfile.mkstemp(prefix="transcribe-")  # mode 0600
                        os.close(fd)
                        _copy_audio(path, tmp, muxer, ffmpeg)
                        copy = open(tmp, "rb")
                    finally:
                        if tmp:
                            with suppress(OSError):  # Windows can't delete an open file
                                os.unlink(tmp)
                before, after = os.path.getsize(path), os.fstat(copy.fileno()).st_size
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
        if tmp:  # still there on Windows
            with suppress(OSError):
                os.unlink(tmp)
