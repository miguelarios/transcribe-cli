# transcribe-cli

A modular audio transcription CLI with pluggable providers. Agent-friendly.

Currently supports [AssemblyAI](https://www.assemblyai.com) with speaker diarization, sentiment analysis, entity detection, auto chapters, summarization, topic detection, and more.

## Installation

```bash
# With uv (recommended)
uv tool install transcriber-cli

# With pip
pip install transcriber-cli

# Run without installing
uvx --from transcriber-cli transcribe audio.mp3
```

Or install from source:

```bash
git clone https://github.com/miguelarios/transcribe-cli.git
cd transcribe-cli
uv tool install .
```

## Setup

Get an API key from the [AssemblyAI Dashboard](https://www.assemblyai.com/dashboard) and set it:

```bash
export ASSEMBLYAI_API_KEY='your_key_here'
```

Or pass it directly: `transcribe --api-key <key> audio.mp3`

## Usage

```bash
# Basic transcription (text output to stdout)
transcribe interview.mp3

# JSON output
transcribe interview.mp3 -f json

# With speaker diarization
transcribe meeting.wav --speaker-labels

# SRT subtitles to file
transcribe lecture.mp3 -f srt -o lecture.srt

# Full-featured transcription
transcribe call.m4a --speaker-labels --entities --sentiment -f json

# Pipe JSON to jq
transcribe interview.mp3 -f json | jq '.segments[] | .speaker, .text'

# Agent-friendly summary (saves full transcript to temp file)
transcribe meeting.mp3 --summary

# Transcribe from URL
transcribe https://example.com/audio.mp3
```

## Recover a Result or Get Another Format

AssemblyAI keeps finished transcripts, so a result can be fetched again by id
without uploading, waiting or paying again:

```bash
transcribe --from-id <transcript id> -f srt -o lecture.srt
```

If a run fails, is interrupted or is terminated after the upload, the id and the
exact command to resume are printed on stderr (and as `transcript_id` and
`resume` in the `-f json` error). `--from-id` waits if the job is still running,
and restores the original speaker labels, channels and analyses. The id of a
successful run is `metadata.id` in the JSON output.

- Merged recordings and videos resume the same way; the files aren't needed
  again. AssemblyAI doesn't know which files were merged, so `--from-id` can't
  give `metadata.merged_from`: the failed run reports it with the id instead.
- `--summarize` and `--auto-chapters` are the same request to AssemblyAI, so
  `--from-id` shows the result as both `metadata.summary` and `metadata.chapters`.

## Several recordings at once

Give several files, a folder, or a glob and `transcribe` joins them with
[ffmpeg](https://ffmpeg.org) and sends them as one recording. Handy when one
appointment or meeting ended up as several short phone recordings.

```bash
# Files, in natural name order (Recording 2 before Recording 10)
transcribe "Recording 2.m4a" "Recording 10.m4a" --speaker-labels --medical

# Every audio file in a folder, ordered by when each was recorded
transcribe ~/Recordings/checkup/ --order time

# Keep exactly the order you typed
transcribe intro.m4a main.mp3 outro.wav --order given

# Check the order and offsets without uploading anything
transcribe ~/Recordings/checkup/ --dry-run
```

- `--order name` (default) sorts by file name, numbers compared as numbers.
  `--order time` uses the recording time stored in the file (m4a/mp4/mov/mp3),
  else the file's modified time. `--order given` keeps your order.
- Files that already match (same codec, sample rate and channel count, like a
  batch of phone recordings) are joined as-is, without re-encoding: fast, and
  the upload stays the size of the originals.
- Formats can also be mixed (m4a, mp3, wav, ogg, flac, video files with audio,
  ...). Then each one is converted to 16 kHz mono (stereo with `--multichannel`)
  FLAC before joining.
- The merged file lives in a private temporary folder and is deleted as soon as
  the transcription finishes, fails, or is interrupted. Your originals are never
  changed.
- `-f json` adds `metadata.merged_from`: each file's start and end time in the
  transcript, so you can tell which part came from which recording.
- ffmpeg must be installed (`brew install ffmpeg`, `sudo apt install ffmpeg`,
  `winget install ffmpeg`). `transcribe --doctor` checks for it. A single file
  doesn't need it.

### Video files

If [ffmpeg](https://ffmpeg.org) is installed, only the audio track of a local
video is uploaded, which is often 10 to 100 times smaller. The track is copied,
not re-encoded, and nothing is left on disk. This covers videos over 5 MB with
one AAC audio track, on macOS and Linux; anything else, or a video whose audio
can't be copied safely, is uploaded whole. `-v` shows which was sent.

## Output Formats

| Format | Flag | Description |
|--------|------|-------------|
| text | `-f text` (default) | Timestamped text with optional speaker labels |
| json | `-f json` | Full structured data (segments, metadata, entities) |
| ndjson | `-f ndjson` | One JSON object per segment line (stream/grep-friendly) |
| srt | `-f srt` | SRT subtitle format |
| vtt | `-f vtt` | WebVTT subtitle format |

## All Options

Run `transcribe -h` for the full list. Key options:

### Model
- `--speech-model NAME` — Speech model(s) in priority order (repeatable). Defaults to
  `assemblyai-stt-3-7` (32 languages) with `universal-2` as fallback for everything else.
- `--temperature 0.0-1.0` — Decoding temperature (newer models only)
- `--medical` — Medical Mode for clinical vocabulary (EN, ES, DE, FR)
- `--remove-audio-tags` — Strip `[laughter]`, `[music]` and similar tags from the transcript

The model that actually ran is reported as `metadata.speech_model_used` in JSON output.

### Speaker/Diarization
- `--speaker-labels` — Enable speaker diarization
- `--speakers-expected N` — Exact speaker count
- `--min-speakers N --max-speakers M` — Speaker range
- `--speaker-id-type [role|name]` — Speaker identification mode
- `--speaker-names NAME` — Known speaker names (repeatable)

### Analysis
- `--entities` — Detect names, locations, dates, etc.
- `--sentiment` — Sentiment analysis per utterance
- `--topics` — IAB topic detection
- `--auto-chapters` — Generate chapters with headlines
- `--summarize` — Summarize each topic (`metadata.summary` in JSON output)
- `--summary-type [bullets|paragraph|headline]` — Summary format
- `--content-safety` — Content moderation

### Language
- `--language CODE` — Language code (e.g., `en_us`); detected automatically by default
- `--language-detection` — Auto-detect language

### Advanced
- `--prompt TEXT` — Context prompt for transcription
- `--keyterms TERM` — Domain-specific terms to boost (repeatable; can't be combined with `--prompt`)
- `--multichannel` — Multichannel transcription
- `--redact-pii` — Redact personally identifiable information
- `--redact-policies POLICY` — PII policies to redact (repeatable; defaults to a common-PII set)
- `--filter-profanity` — Filter profanity
- `--disfluencies` — Include filler words (um, uh)

### Output
- `--from-id ID` — Fetch an existing transcript instead of submitting audio
- `-f, --format [text|json|ndjson|srt|vtt]` — Output format
- `-o, --output PATH` — Write to file instead of stdout
- `--summary` — Output metadata summary, save full transcript to a temp file only you can read
- `--progress-jsonl [PATH]` — Emit JSONL progress events to stderr (bare) or a file
- `-v, --verbose` — Show progress and timing on stderr

### Meta
- `--dry-run` — Print the resolved provider config as JSON; no API key or network needed
- `--doctor` — Diagnose setup issues (`-f json` for structured output, `--offline` to skip network checks)
- `--list-providers` — List available transcription providers
- `--api-key KEY` — AssemblyAI API key
- `-V, --version` — Show version
- `-h, --help` — Show help

## Agent-Friendly Design

Built to be driven by AI agents as well as humans:

```bash
# Validate a flag combo without spending credits
transcribe call.mp3 --speaker-labels --redact-pii --dry-run

# Self-diagnose setup problems, machine-readable
transcribe --doctor -f json

# Long job? Progress events prove it isn't hung
transcribe podcast.mp3 --progress-jsonl events.jsonl -o out.txt

# Keep agent context small: metadata to stdout, transcript to file
transcribe meeting.mp3 --summary -o meeting.md

# One JSON object per segment, pipe-friendly
transcribe call.mp3 --speaker-labels -f ndjson | grep '"speaker": "A"'
```

Errors emit JSON on stdout when `-f json`/`-f ndjson` is set. Bare `transcribe`
prints full help including an agent usage note.

## Development

```bash
git clone https://github.com/miguelarios/transcribe-cli.git
cd transcribe-cli
uv run --extra dev pytest tests/ -v
```

## License

MIT
