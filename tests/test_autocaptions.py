"""YouTube's auto-captions as a transcript, and when they must not be one."""

from __future__ import annotations

from youtube_dualsub.config import Settings
from youtube_dualsub.pipeline.autocaptions import fragments, punctuated, spoken_lines
from youtube_dualsub.pipeline.sentences import build_sentences


def line(start: float, end: float, text: str):
    return (start, end, [(start, text)])


def test_a_line_ends_where_the_next_spoken_one_starts():
    """The window stays up while the next line rolls in; a [笑い] tag is not a line."""
    lines = [line(0.0, 5.0, "こんにちは。"), line(1.0, 4.0, "[笑い]"), line(3.0, 6.0, "はい。")]

    assert [(s, e) for s, e, _ in spoken_lines(lines)] == [(0.0, 3.0), (3.0, 6.0)]


def test_lines_become_whole_sentences_without_speaker_marks():
    lines = [
        (0.0, 4.0, [(0.0, ">> So we're going"), (1.2, " to head to")]),
        (2.0, 6.0, [(2.0, "the red tower."), (4.0, " >> Okay.")]),
    ]

    built = build_sentences(fragments(lines), Settings())

    assert [s.text for s in built] == ["So we're going to head to the red tower.", "Okay."]
    assert built[1].start == 4.0


def test_a_track_with_sentences_is_punctuated():
    assert punctuated([line(i, i + 1, "We should probably go now. Are you ready?") for i in range(20)])


def test_a_stream_of_words_is_not():
    """w_SWVBwcpdE: 2172 words and not one end mark."""
    assert not punctuated([line(i, i + 1, "so we are going to go now i think") for i in range(20)])


def test_a_stray_mark_in_a_stream_of_words_is_not_punctuation():
    lines = [line(i, i + 1, "so we are going to go now i think") for i in range(20)]
    assert not punctuated([*lines, line(20, 21, "what?")])


def test_an_empty_track():
    assert not punctuated([]) and fragments([line(0, 1, "[Music]")]) == []
