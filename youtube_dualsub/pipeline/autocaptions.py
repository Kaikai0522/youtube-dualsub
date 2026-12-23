"""YouTube's auto-captions as a transcript, so subtitles start in seconds.

They arrive two or three seconds after the button is pressed; Whisper and its
repairs take a fifth to a quarter of the video's length. Two uses:

**The whole transcript**, for languages in ``audio.auto_caption_languages``.
Against human captions (``dualsub-eval`` set, 2026-12-24) the English track beat
the Whisper pipeline on every pooled metric: WER 24.9 vs 27.2 %, recall 97.4 vs
95.5 %, precision 97.0 vs 93.2 %.

**A draft** for every other language: shown while Whisper works, then replaced.
The Japanese track also has the lower error rate (CER 23.6 vs 27.2 %), but the
*translations* made from it scored worse against human Chinese captions — 33
minutes, character-bigram F -0.024, 95 % interval -0.042 to -0.004. A draft is
all it may be.

A track without punctuation is never the transcript, whatever the language:
four of the fifteen English videos measured had not one full stop in up to
3500 words, and sentence building has only pauses left to cut on.
"""

from __future__ import annotations

import re

from ..lang import SENTENCE_END
from ..models import Fragment, Word
from ..sources.ytdlp_source import AutoLine

#: Sound tags YouTube writes for non-speech: [笑い], [叫び声], [音楽], [Music].
_SOUND_TAG = re.compile(r"\[[^\]]*\]")
#: English auto-captions mark a change of speaker with ">>". It is not speech:
#: on PvTyTUkuem8 it passed as a two-letter line Whisper "missed", 28 times.
_SPEAKER_MARK = re.compile(r">>\s*")

#: Punctuated tracks had an end mark every 15-95 characters; the others none.
_MAX_CHARS_PER_END_MARK = 200


def spoken_lines(lines: list[AutoLine]) -> list[AutoLine]:
    """The lines someone said: sound tags and speaker marks gone, ends clipped.

    A line's json3 window stays up while the next one rolls in; the next
    *spoken* line's start is where this one's speech ends. A [笑い] tag rolling
    in 0.43 s later does not end a 31-character sentence.
    """
    spoken: list[AutoLine] = []
    for start, end, pieces in lines:
        pieces = [(t, _SPEAKER_MARK.sub("", _SOUND_TAG.sub("", text))) for t, text in pieces]
        pieces = [(t, text) for t, text in pieces if text.strip()]
        if pieces:
            spoken.append((start, end, pieces))
    return [
        (start, spoken[i + 1][0], pieces)
        if i + 1 < len(spoken) and start < spoken[i + 1][0] < end
        else (start, end, pieces)
        for i, (start, end, pieces) in enumerate(spoken)
    ]


def fragment(pieces: list[tuple[float, str]], end: float) -> Fragment:
    """One line as a fragment; each piece lasts until the next one starts."""
    words = []
    for k, (t, text) in enumerate(pieces):
        stop = pieces[k + 1][0] if k + 1 < len(pieces) else end
        words.append(Word(start=t, end=max(stop, t + 0.05), text=text))
    return Fragment(
        start=words[0].start,
        end=words[-1].end,
        text="".join(w.text for w in words).strip(),
        words=words,
    )


def fragments(lines: list[AutoLine]) -> list[Fragment]:
    """The whole track, ready for ``sentences.build_sentences``."""
    return [fragment(pieces, end) for _start, end, pieces in spoken_lines(lines)]


def punctuated(lines: list[AutoLine]) -> bool:
    """Whether YouTube wrote sentences, or only a stream of words."""
    text = "".join(text for _s, _e, pieces in spoken_lines(lines) for _t, text in pieces)
    marks = sum(c in SENTENCE_END for c in text)
    return marks > 0 and len(text) / marks <= _MAX_CHARS_PER_END_MARK


__all__ = ["fragment", "fragments", "punctuated", "spoken_lines"]
