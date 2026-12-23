"""The vocabulary every pipeline stage speaks.

The chain of transformations is::

    Fragment   raw ASR output, often cut mid-sentence
      -> Sentence   one whole spoken thought, source language
      -> Translation  the zh-TW rendering of one Sentence, by index
      -> Cue        what actually gets drawn on screen, after shaping

Sentence.index is the join key that survives the whole pipeline: it is what
lets translations be cached separately from ASR and re-run on their own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Stage(str, Enum):
    QUEUED = "queued"
    AUDIO = "audio"
    #: Translating YouTube's auto-captions to show while Whisper works.
    DRAFT = "draft"
    VOCALS = "vocals"
    ASR = "asr"
    DIARIZE = "diarize"
    SENTENCES = "sentences"
    CONTEXT = "context"
    TRANSLATE = "translate"
    SHAPE = "shape"
    DONE = "done"
    PAUSED = "paused"
    FAILED = "failed"


#: Human-readable ordering used for progress reporting.
STAGE_ORDER: tuple[Stage, ...] = (
    Stage.AUDIO,
    Stage.DRAFT,
    Stage.VOCALS,
    Stage.ASR,
    Stage.DIARIZE,
    Stage.SENTENCES,
    Stage.CONTEXT,
    Stage.TRANSLATE,
    Stage.SHAPE,
)


class TranslationStatus(str, Enum):
    OK = "ok"
    #: The batch could not be aligned or the LLM never answered; the source
    #: line is shown instead of a guess (decision Q19).
    SOURCE_FALLBACK = "source_fallback"


@dataclass(slots=True)
class Word:
    start: float
    end: float
    text: str
    probability: float = 1.0
    #: Set by diarization; None when unknown.
    speaker: str | None = None


@dataclass(slots=True)
class Fragment:
    """A raw faster-whisper segment. Frequently half a sentence."""

    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    no_speech_prob: float = 0.0
    avg_logprob: float = 0.0
    speaker: str | None = None


@dataclass(slots=True)
class Sentence:
    index: int
    start: float
    end: float
    text: str
    #: "1", "2", … from diarization, numbered by first appearance; None when
    #: diarization is off or the line falls outside every speaker turn.
    speaker: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(slots=True)
class Translation:
    index: int
    text: str
    status: TranslationStatus = TranslationStatus.OK


@dataclass(slots=True)
class Cue:
    """A drawable subtitle. ``end`` is already clamped and never overlaps the next cue."""

    start: float
    end: float
    source: str
    target: str
    speaker: str | None = None
    translated: bool = True

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(slots=True)
class VideoContext:
    """Whole-video knowledge injected into every translation batch (decision Q22)."""

    summary: str = ""
    #: source term -> preferred zh-TW rendering, auto-extracted from this video only.
    terms: dict[str, str] = field(default_factory=dict)
    #: What the video is about in a few words ("Minecraft"), which decides the
    #: domain wiki that terms are looked up in.
    domain: str = ""


@dataclass(slots=True)
class Progress:
    stage: Stage
    #: 0.0-1.0 within the current stage, or None when indeterminate.
    fraction: float | None = None
    message: str = ""
    #: Draft subtitles are on screen and better ones are being made.
    draft: bool = False
    detail: dict[str, object] = field(default_factory=dict)
