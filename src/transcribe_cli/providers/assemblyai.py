"""AssemblyAI provider — cloud transcription with full feature support."""

from __future__ import annotations

import json
import os
import time
from importlib.util import find_spec
from pathlib import Path

from transcribe_cli.base import Segment, TranscriptionProvider, TranscriptionResult
from transcribe_cli.providers import register
from transcribe_cli.video import audio_track

# Default PII policies when --redact-pii is enabled without explicit policies.
# The API requires redact_pii_policies whenever redact_pii is true; this set
# mirrors AssemblyAI's contact-center example.
DEFAULT_REDACT_POLICIES = [
    "person_name",
    "phone_number",
    "email_address",
    "account_number",
    "us_social_security_number",
    "credit_card_number",
    "credit_card_cvv",
    "credit_card_expiration",
    "date_of_birth",
]

# Default speech models. AssemblyAI-STT-3.7 is the current recommended
# pre-recorded model (32 languages); listing universal-2 second makes the API
# fall back to it for the other ~67 languages instead of failing. Setting this
# explicitly also pins behavior: requests that omit speech_models follow the
# account's default, which AssemblyAI changes over time.
# https://www.assemblyai.com/docs/getting-started/model-versions-and-deprecations
DEFAULT_SPEECH_MODELS = ["assemblyai-stt-3-7", "universal-2"]

# --summarize and --auto-chapters both use Summarization under Speech
# Understanding. AssemblyAI retired the summarization, summary_model and
# auto_chapters parameters on 2026-10-20; requests using them are rejected.
# The new feature has two formats, so map the retired ones as its guide says.
# https://www.assemblyai.com/docs/speech-understanding/migration-guides/summarization
SUMMARY_TYPES = {
    "bullets": "bullets",
    "bullets_verbose": "paragraph",
    "paragraph": "paragraph",
    "gist": "bullets",
    "headline": "bullets",
}

MEDICAL_DOMAIN = "medical-v1"


class _LazySDK:
    """Import the assemblyai SDK on first use; it is slow to load."""

    def __getattr__(self, name):
        import assemblyai

        return getattr(assemblyai, name)


aai = _LazySDK()


@register
class AssemblyAIProvider(TranscriptionProvider):
    """Cloud transcription via AssemblyAI.

    Supports speaker diarization, sentiment analysis, entity detection,
    auto chapters, summarization, topic detection, and more.

    API reference: https://www.assemblyai.com/docs/api-reference/transcripts/submit
    """

    name = "assemblyai"

    # Smaller files upload about as fast as the key check answers
    _KEY_CHECK_MIN_BYTES = 1_000_000
    _KEY_CHECK_TIMEOUT_SECONDS = 3.0

    def __init__(self, *, api_key: str | None = None, **kwargs):
        self.api_key = api_key or os.environ.get("ASSEMBLYAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "AssemblyAI API key required. Set ASSEMBLYAI_API_KEY env var "
                "or pass --api-key <key>"
            )

    @staticmethod
    def check_config(config_kwargs: dict) -> None:
        """Raise ValueError if the SDK would refuse to build this request.

        The SDK itself only finds out after uploading the whole file.
        """
        try:
            config = aai.TranscriptionConfig(**config_kwargs)
            aai.types.TranscriptRequest(
                audio_url="https://example.com/audio", **config.raw.dict(exclude_none=True)
            )
        except ValueError as e:
            if not hasattr(e, "errors"):
                raise
            problems: dict[str, list[str]] = {}
            for error in e.errors():
                field, *path = error["loc"]
                value = config_kwargs.get(field)
                if path and isinstance(value, list):
                    value = value[path[0]]
                allowed = error.get("ctx", {}).get("enum_values")
                reason = (
                    f"choose from {', '.join(v.value for v in allowed)}"
                    if allowed else error["msg"]
                )
                problems.setdefault(f"{field}: {reason}", []).append(repr(value))
            raise ValueError("; ".join(
                f"Invalid value {', '.join(values)} for {problem}"
                for problem, values in problems.items()
            )) from e

    def _check_before_upload(self, audio_path: str | Path, options: dict) -> None:
        """Catch a bad option or a rejected API key before a long upload."""
        self.check_config(self.build_config_kwargs(**options))

        try:
            if os.path.getsize(audio_path) < self._KEY_CHECK_MIN_BYTES:
                return
        except OSError:  # a URL, or a file the upload will report on
            return

        aai.settings.api_key = self.api_key
        status = None
        try:
            # The client that uploads, so the connection is reused. No transcript
            # is that old, so the list is empty.
            with aai.Client.get_default().http_client.stream(
                "GET",
                "/v2/transcript",
                params={"limit": 1, "created_on": "1970-01-01"},
                timeout=self._KEY_CHECK_TIMEOUT_SECONDS,
            ) as response:
                status = response.status_code
                # Reading to the end keeps the connection open. After an error,
                # leave it unread: the upload then gets a new one, as without this.
                if status == 200:
                    response.read()
        except Exception:
            pass  # only a clear 401 counts; the upload reports any real problem
        if status == 401:
            raise RuntimeError("API key rejected by AssemblyAI (401)")

    @classmethod
    def build_config_kwargs(
        cls,
        *,
        language: str | None = None,
        speaker_labels: bool = False,
        speakers_expected: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        speaker_id_type: str | None = None,
        speaker_names: list[str] | None = None,
        sentiment: bool = False,
        entities: bool = False,
        topics: bool = False,
        auto_chapters: bool = False,
        summarize: bool = False,
        summary_type: str = "bullets",
        content_safety: bool = False,
        multichannel: bool = False,
        redact_pii: bool = False,
        redact_policies: list[str] | None = None,
        filter_profanity: bool = False,
        disfluencies: bool = False,
        prompt: str | None = None,
        keyterms: list[str] | None = None,
        punctuate: bool = True,
        format_text: bool = True,
        language_detection: bool = False,
        speech_models: list[str] | None = None,
        temperature: float | None = None,
        medical: bool = False,
        remove_audio_tags: bool = False,
        **kwargs,
    ) -> dict:
        """Resolve CLI options into AssemblyAI TranscriptionConfig kwargs.

        Classmethod so callers (e.g. --dry-run) can resolve the config
        without an API key. Unknown kwargs are ignored.
        """
        config_kwargs: dict = {
            "speaker_labels": speaker_labels,
            "sentiment_analysis": sentiment,
            "entity_detection": entities,
            "iab_categories": topics,
            "content_safety": content_safety,
            "multichannel": multichannel,
            "redact_pii": redact_pii,
            "filter_profanity": filter_profanity,
            "disfluencies": disfluencies,
            "punctuate": punctuate,
            "format_text": format_text,
        }

        # Detection is the API's default without a language. Sending false
        # without one is an error, so only ever send true.
        if language_detection:
            config_kwargs["language_detection"] = True

        if speech_models:
            config_kwargs["speech_models"] = list(speech_models)
        else:
            config_kwargs["speech_models"] = list(DEFAULT_SPEECH_MODELS)

        if temperature is not None:
            config_kwargs["temperature"] = temperature

        if medical:
            config_kwargs["domain"] = MEDICAL_DOMAIN

        if remove_audio_tags:
            config_kwargs["remove_audio_tags"] = "all"

        if redact_pii:
            # The API rejects redact_pii=true without policies
            config_kwargs["redact_pii_policies"] = redact_policies or DEFAULT_REDACT_POLICIES

        if language and not language_detection:
            config_kwargs["language_code"] = language

        if speakers_expected:
            config_kwargs["speakers_expected"] = speakers_expected

        if min_speakers and max_speakers:
            config_kwargs["speaker_options"] = aai.SpeakerOptions(
                min_speakers_expected=min_speakers,
                max_speakers_expected=max_speakers,
            )

        if prompt:
            config_kwargs["prompt"] = prompt

        if keyterms:
            config_kwargs["keyterms_prompt"] = keyterms

        # Speech understanding: the API shape requires a "request" wrapper.
        # Speaker identification also needs speaker_labels enabled.
        understanding: dict = {}
        if speaker_id_type and speaker_names:
            config_kwargs["speaker_labels"] = True
            understanding["speaker_identification"] = {
                "speaker_type": speaker_id_type,
                "known_values": speaker_names,
            }
        if summarize or auto_chapters:
            understanding["summarization"] = {
                "summary_type": SUMMARY_TYPES[summary_type] if summarize else "paragraph"
            }
        if understanding:
            config_kwargs["speech_understanding"] = {"request": understanding}

        return config_kwargs

    @staticmethod
    def _summary_metadata(
        transcript, summarize: bool, auto_chapters: bool, summary_type: str
    ) -> dict:
        """Read the per-topic summaries into the "summary" and "chapters" metadata."""
        understanding = transcript.speech_understanding
        response = understanding.response if understanding else None
        result = response.summarization if response else None
        if not result or result.status != "success":
            # The transcript itself is fine and paid for, so report instead of failing
            return {"summary_error": f"AssemblyAI returned no summary (status: "
                                     f"{result.status if result else 'missing'})"}

        sections = []
        for section in result.summary or []:
            text = "\n".join(f"- {b}" for b in section.bullets or []) or section.text or ""
            sections.append((section, section.headline or "", text))

        meta: dict = {}
        if summarize:
            if summary_type in ("gist", "headline"):
                meta["summary"] = "\n".join(headline or text for _, headline, text in sections)
            else:
                meta["summary"] = "\n\n".join(
                    f"{headline}\n{text}".strip() for _, headline, text in sections
                )
        if auto_chapters:
            meta["chapters"] = [
                {
                    "headline": headline,
                    "summary": text,
                    "gist": headline,
                    "start": section.start,
                    "end": section.end,
                }
                for section, headline, text in sections
            ]
        return meta

    _POLL_INTERVAL_SECONDS = 3.0

    @staticmethod
    def _status_str(status) -> str:
        return getattr(status, "value", None) or str(status)

    def _transcribe_with_progress(self, transcriber, audio_str: str, source, config, callback):
        """Submit and poll, emitting progress events via callback.

        ``source`` is what gets uploaded; events name the user's ``audio_str``.
        """
        if not audio_str.startswith(("http://", "https://")):
            callback({"event": "uploading", "file": audio_str})
        transcript = transcriber.submit(source, config=config)
        callback({
            "event": "submitted",
            "id": transcript.id,
            "status": self._status_str(transcript.status),
        })

        terminal = (aai.TranscriptStatus.completed, aai.TranscriptStatus.error)
        last_status = transcript.status
        while transcript.status not in terminal:
            time.sleep(self._POLL_INTERVAL_SECONDS)
            transcript = aai.Transcript.get_by_id(transcript.id)
            if transcript.status != last_status and transcript.status not in terminal:
                callback({"event": "status", "status": self._status_str(transcript.status)})
                last_status = transcript.status

        if transcript.status == aai.TranscriptStatus.error:
            callback({"event": "error", "error": str(transcript.error)})
        else:
            callback({"event": "completed", "id": transcript.id})
        return transcript

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        timestamps: bool = True,
        **options,
    ) -> TranscriptionResult:
        self._check_before_upload(audio_path, options)
        # Not at the top: both are slow to load
        import httpx
        from assemblyai.types import AssemblyAIError

        aai.settings.api_key = self.api_key
        self._install_word_skipping()

        progress_callback = options.pop("progress_callback", None)
        log_callback = options.pop("log_callback", None)
        config_kwargs = self.build_config_kwargs(**options)
        speaker_labels = config_kwargs["speaker_labels"]
        multichannel = config_kwargs["multichannel"]
        sentiment = config_kwargs["sentiment_analysis"]
        entities = config_kwargs["entity_detection"]
        topics = config_kwargs["iab_categories"]
        auto_chapters = options.get("auto_chapters", False)
        content_safety = config_kwargs["content_safety"]
        summarize = options.get("summarize", False)

        config = aai.TranscriptionConfig(**config_kwargs)
        transcriber = aai.Transcriber()

        audio_str = str(audio_path)
        try:
            with audio_track(audio_str, log_callback) as track:
                source = track or audio_str
                if progress_callback:
                    transcript = self._transcribe_with_progress(
                        transcriber, audio_str, source, config, progress_callback
                    )
                else:
                    transcript = transcriber.transcribe(source, config=config)
        except AssemblyAIError as e:
            # Upload/submit failures (bad key, unsupported file, API 4xx/5xx)
            raise RuntimeError(f"AssemblyAI error: {e}") from e
        except httpx.HTTPError as e:
            raise RuntimeError(f"Network error talking to AssemblyAI: {e}") from e

        if transcript.status == aai.TranscriptStatus.error:
            raise RuntimeError(f"AssemblyAI error: {transcript.error}")

        # Build segments from utterances (if speaker_labels or multichannel) or sentences
        channel_names = options.get("channel_names")
        segments = []
        if timestamps and (speaker_labels or multichannel) and transcript.utterances:
            for utt in transcript.utterances:
                # Determine speaker label: channel name > channel number > speaker ID
                if multichannel and getattr(utt, "channel", None) is not None:
                    # API types channel as string|null, 1-indexed ("1", "2", ...)
                    ch = str(utt.channel)
                    try:
                        idx = int(ch)
                    except ValueError:
                        idx = None
                    if channel_names and idx is not None and 1 <= idx <= len(channel_names):
                        speaker = channel_names[idx - 1]
                    else:
                        speaker = f"Channel {ch}"
                else:
                    speaker = utt.speaker
                seg = Segment(
                    text=utt.text,
                    start=utt.start / 1000.0,
                    end=utt.end / 1000.0,
                    speaker=speaker,
                    confidence=utt.confidence,
                )
                if sentiment and hasattr(utt, "sentiment") and utt.sentiment:
                    seg.sentiment = utt.sentiment.value
                segments.append(seg)
        elif timestamps:
            for sent in transcript.get_sentences():
                segments.append(
                    Segment(
                        text=sent.text,
                        start=sent.start / 1000.0,
                        end=sent.end / 1000.0,
                        confidence=sent.confidence,
                    )
                )

        # Build metadata
        meta: dict = {"id": transcript.id}
        model_used = getattr(transcript, "speech_model_used", None)
        if isinstance(model_used, str) and model_used:
            meta["speech_model_used"] = model_used
        language_confidence = getattr(transcript, "language_confidence", None)
        if isinstance(language_confidence, (int, float)):
            meta["language_confidence"] = language_confidence
        if entities and transcript.entities:
            meta["entities"] = [
                {"text": e.text, "type": e.entity_type.value, "start": e.start, "end": e.end}
                for e in transcript.entities
            ]
        if summarize or auto_chapters:
            meta.update(self._summary_metadata(
                transcript, summarize, auto_chapters, options.get("summary_type", "bullets")
            ))
        if topics and transcript.iab_categories:
            if hasattr(transcript.iab_categories, "summary") and transcript.iab_categories.summary:
                meta["topics"] = {
                    topic: relevance
                    for topic, relevance in transcript.iab_categories.summary.items()
                }
        if content_safety and hasattr(transcript, "content_safety") and transcript.content_safety:
            # Through JSON, because the SDK's model holds enums, even as dict keys
            meta["content_safety"] = json.loads(transcript.content_safety.json())

        return TranscriptionResult(
            text=transcript.text or "",
            segments=segments,
            language=transcript.language_code,
            duration_seconds=float(transcript.audio_duration or 0),  # already in seconds
            metadata=meta,
        )

    @staticmethod
    def _skip_words(response) -> None:
        """httpx response hook: empty the per-word lists when the SDK parses the JSON.

        The SDK builds an object for every word, up to three times over, and
        nothing here uses them. Data of any other shape is passed on untouched.
        """

        def parse(**kwargs):
            # Restore the real method first: it is needed now, and leaving this
            # one in place would be a reference cycle that keeps the body alive.
            del response.json
            data = response.json(**kwargs)
            if isinstance(data, dict):
                items = [data]
                for key in ("utterances", "sentences"):
                    if isinstance(data.get(key), list):
                        items += data[key]
                for item in items:
                    if isinstance(item, dict) and isinstance(item.get("words"), list):
                        item["words"] = []
            return data

        response.json = parse

    @classmethod
    def _install_word_skipping(cls) -> None:
        # The default client is the one every SDK call here uses
        hooks = aai.Client.get_default().http_client.event_hooks["response"]
        if cls._skip_words not in hooks:
            hooks.append(cls._skip_words)

    @classmethod
    def is_available(cls) -> bool:
        try:
            import assemblyai  # noqa: F401
            return True
        except ImportError:
            return False

    @classmethod
    def is_installed(cls) -> bool:
        return find_spec("assemblyai") is not None

    @classmethod
    def required_extras(cls) -> str:
        # assemblyai is a core dependency, not an optional extra
        return ""
