"""AssemblyAI provider — cloud transcription with full feature support."""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import assemblyai as aai
import httpx
from assemblyai.types import AssemblyAIError

from transcribe_cli.base import (
    DEFAULT_CHANNEL_NAMES,
    Segment,
    TranscriptionProvider,
    TranscriptionResult,
)
from transcribe_cli.providers import register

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

# Options that add something to the rendered result
RENDER_OPTIONS = (
    "speaker_labels", "multichannel", "sentiment_analysis", "entity_detection",
    "iab_categories", "auto_chapters", "content_safety", "summarization",
)

PENDING_STATUSES = ("queued", "processing")

# Seconds to wait before each retry of a failed GET. The count restarts after
# every success, so a long job survives any number of separate short drops.
RETRY_DELAYS = (1, 2, 4, 8, 16)
# Give up, rather than retry too early, if the server asks for longer than this.
MAX_RETRY_AFTER = 60

# Failures where the request never reached the API
NOT_SENT = (
    httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError,
    httpx.LocalProtocolError, httpx.UnsupportedProtocol,
)


def _is_transient(error: Exception) -> bool:
    if isinstance(error, AssemblyAIError):
        status = error.status_code or 0
        return status == 429 or status >= 500
    # Protocol errors on our side, such as a malformed API key, never heal
    return isinstance(error, httpx.TransportError) and not isinstance(
        error, (httpx.LocalProtocolError, httpx.UnsupportedProtocol)
    )


def _retry_after(response) -> float:
    """Seconds requested by a Retry-After header (number or HTTP date), else 0."""
    value = response.headers.get("retry-after", "") if response is not None else ""
    if value.isdecimal():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return 0.0
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


@register
class AssemblyAIProvider(TranscriptionProvider):
    """Cloud transcription via AssemblyAI.

    Supports speaker diarization, sentiment analysis, entity detection,
    auto chapters, summarization, topic detection, and more.

    API reference: https://www.assemblyai.com/docs/api-reference/transcripts/submit
    """

    name = "assemblyai"

    def __init__(self, *, api_key: str | None = None, **kwargs):
        self.api_key = api_key or os.environ.get("ASSEMBLYAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "AssemblyAI API key required. Set ASSEMBLYAI_API_KEY env var "
                "or pass --api-key <key>"
            )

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
        summary_model: str = "informative",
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
            "auto_chapters": auto_chapters,
            "content_safety": content_safety,
            "multichannel": multichannel,
            "redact_pii": redact_pii,
            "filter_profanity": filter_profanity,
            "disfluencies": disfluencies,
            "punctuate": punctuate,
            "format_text": format_text,
            "language_detection": language_detection,
        }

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

        if summarize:
            config_kwargs["summarization"] = True
            summary_model_map = {
                "informative": aai.SummarizationModel.informative,
                "conversational": aai.SummarizationModel.conversational,
                "catchy": aai.SummarizationModel.catchy,
            }
            summary_type_map = {
                "bullets": aai.SummarizationType.bullets,
                "bullets_verbose": aai.SummarizationType.bullets_verbose,
                "gist": aai.SummarizationType.gist,
                "headline": aai.SummarizationType.headline,
                "paragraph": aai.SummarizationType.paragraph,
            }
            config_kwargs["summary_model"] = summary_model_map[summary_model]
            config_kwargs["summary_type"] = summary_type_map[summary_type]

        if prompt:
            config_kwargs["prompt"] = prompt

        if keyterms:
            config_kwargs["keyterms_prompt"] = keyterms

        # Speech understanding: speaker identification.
        # The API shape requires a "request" wrapper and speaker_labels enabled.
        if speaker_id_type and speaker_names:
            config_kwargs["speaker_labels"] = True
            config_kwargs["speech_understanding"] = {
                "request": {
                    "speaker_identification": {
                        "speaker_type": speaker_id_type,
                        "known_values": speaker_names,
                    }
                }
            }

        return config_kwargs

    @staticmethod
    def _status_str(status) -> str:
        return getattr(status, "value", None) or str(status)

    def _clean_message(self, error: Exception) -> str:
        """Describe an SDK or network error, never including the API key.

        httpx quotes the offending header when the key contains e.g. a newline.
        """
        message = str(error) or type(error).__name__
        for secret in (self.api_key, repr(self.api_key)[1:-1], self.api_key.strip()):
            if secret:
                message = message.replace(secret, "[API key]")
        if isinstance(error, AssemblyAIError):
            # For a non-JSON body the SDK appends the whole page and a request repr
            message, _, page = message.partition("\nReason: ")
            message = f"AssemblyAI error: {message}" + (
                f"HTTP {error.status_code}" if page else ""
            )
            maybe_accepted = (error.status_code or 0) >= 500
        elif isinstance(error, httpx.HTTPError):
            message = f"Network error talking to AssemblyAI: {message}"
            maybe_accepted = not isinstance(error, NOT_SENT)
        else:
            maybe_accepted = True

        # httpx errors carry their request; otherwise there may be a response
        request = getattr(error, "_request", None)
        if request is None and not isinstance(error, httpx.HTTPError):
            response = aai.Client.get_default().last_response
            request = response.request if response is not None else None
            # Else the SDK rejected an option before sending the job
            if not isinstance(error, AssemblyAIError) and request is not None and (
                "/transcript" in request.url.path
            ):
                message = f"Unreadable answer from AssemblyAI: {message}"
        if (
            maybe_accepted
            and request is not None
            and request.method == "POST"
            and request.url.path.endswith("/transcript")
        ):
            message = message.rstrip(".") + (
                ". The job may have been accepted anyway: check your AssemblyAI dashboard "
                "before submitting again, and use --from-id if it is there."
            )
        return message

    def _call(self, func, *args, retry: bool = False, **kwargs):
        """Call the SDK, turning its errors into RuntimeError.

        Pass retry=True only for GETs. Retrying the submit POST after a lost
        answer could create, and bill, a second job.
        """
        delays = iter(RETRY_DELAYS if retry else ())
        while True:
            try:
                return func(*args, **kwargs)
            except (AssemblyAIError, httpx.HTTPError, ValueError) as e:
                delay = next(delays, None)
                if delay is not None and _is_transient(e):
                    if isinstance(e, AssemblyAIError):
                        delay = max(delay, _retry_after(aai.Client.get_default().last_response))
                    if delay <= MAX_RETRY_AFTER:
                        time.sleep(delay)
                        continue
                raise RuntimeError(self._clean_message(e)) from e

    def _wait(self, job_id: str, callback, last_status=None):
        """Poll until the job finishes, emitting progress events if asked to."""
        client = aai.Client.get_default()
        while True:
            response = self._call(aai.api.get_transcript, client.http_client, job_id, retry=True)
            self.job_id = job_id
            if response.status not in PENDING_STATUSES:
                break
            if callback and response.status != last_status:
                callback({"event": "status", "status": self._status_str(response.status)})
            last_status = response.status
            time.sleep(aai.settings.polling_interval)

        self._last_response = response
        transcript = aai.Transcript.from_response(client=client, response=response)
        if transcript.status == aai.TranscriptStatus.error:
            if callback:
                callback({"event": "error", "error": str(transcript.error)})
            # The job itself failed, so fetching it again cannot help.
            self.job_id = None
            raise RuntimeError(f"AssemblyAI error: {transcript.error}")
        if callback:
            callback({"event": "completed", "id": transcript.id})
        return transcript

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        timestamps: bool = True,
        **options,
    ) -> TranscriptionResult:
        aai.settings.api_key = self.api_key

        callback = options.pop("progress_callback", None)
        config_kwargs = self.build_config_kwargs(**options)
        config = aai.TranscriptionConfig(**config_kwargs)
        audio_str = str(audio_path)

        if callback and not audio_str.startswith(("http://", "https://")):
            callback({"event": "uploading", "file": audio_str})
        transcript = self._call(aai.Transcriber().submit, audio_str, config=config)
        self.job_id = transcript.id
        if callback:
            callback({
                "event": "submitted",
                "id": transcript.id,
                "status": self._status_str(transcript.status),
            })
        transcript = self._wait(transcript.id, callback, transcript.status)

        return self._build_result(
            transcript, config_kwargs, options.get("channel_names"), timestamps
        )

    def fetch(
        self,
        job_id: str,
        *,
        channel_names: list[str] | None = None,
        progress_callback=None,
        **kwargs,
    ) -> TranscriptionResult:
        """Render an existing transcript as the run that created it would have."""
        # The id becomes part of the request path
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", job_id):
            raise ValueError(
                f"Invalid transcript id {job_id!r}: expected only letters, digits, '-' and '_'"
            )
        aai.settings.api_key = self.api_key

        transcript = self._wait(job_id, progress_callback)
        response = self._last_response
        if response.audio_url.startswith("http://deleted_by_") or (
            response.text == "Deleted by user." and not response.words
        ):
            # The API still reports these as completed, with a placeholder text
            self.job_id = None
            raise RuntimeError(f"Transcript {job_id} has been deleted from AssemblyAI")

        # The API returns a result only if the original run asked for it, so show
        # whatever is there. Diarized utterances may have a channel number too, so
        # that alone doesn't imply multichannel, but audio_channels does.
        config = dict.fromkeys(RENDER_OPTIONS, True)
        config["multichannel"] = bool(response.multichannel or response.audio_channels)
        if not response.speaker_labels and not response.speakers_expected:
            channel_names = channel_names or DEFAULT_CHANNEL_NAMES
        return self._build_result(transcript, config, channel_names)

    def _build_result(
        self, transcript, config: dict, channel_names=None, timestamps: bool = True
    ) -> TranscriptionResult:
        """Convert a completed transcript, given the options it was submitted with."""
        speaker_labels = config.get("speaker_labels")
        multichannel = config.get("multichannel")
        sentiment = config.get("sentiment_analysis")
        entities = config.get("entity_detection")
        topics = config.get("iab_categories")
        auto_chapters = config.get("auto_chapters")
        content_safety = config.get("content_safety")
        summarize = config.get("summarization")

        # Build segments from utterances (if speaker_labels or multichannel) or sentences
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
            for sent in self._call(transcript.get_sentences, retry=True):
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
        if entities and transcript.entities:
            meta["entities"] = [
                {"text": e.text, "type": e.entity_type.value, "start": e.start, "end": e.end}
                for e in transcript.entities
            ]
        if auto_chapters and transcript.chapters:
            meta["chapters"] = [
                {
                    "headline": c.headline,
                    "summary": c.summary,
                    "gist": c.gist,
                    "start": c.start,
                    "end": c.end,
                }
                for c in transcript.chapters
            ]
        if topics and transcript.iab_categories:
            if hasattr(transcript.iab_categories, "summary") and transcript.iab_categories.summary:
                meta["topics"] = {
                    topic: relevance
                    for topic, relevance in transcript.iab_categories.summary.items()
                }
        if summarize and transcript.summary:
            meta["summary"] = transcript.summary
        if content_safety and hasattr(transcript, "content_safety") and transcript.content_safety:
            meta["content_safety"] = transcript.content_safety

        return TranscriptionResult(
            text=transcript.text or "",
            segments=segments,
            language=transcript.language_code,
            duration_seconds=(transcript.audio_duration or 0) / 1000.0,
            metadata=meta,
        )

    @classmethod
    def is_available(cls) -> bool:
        try:
            import assemblyai  # noqa: F401
            return True
        except ImportError:
            return False

    @classmethod
    def required_extras(cls) -> str:
        # assemblyai is a core dependency, not an optional extra
        return ""
