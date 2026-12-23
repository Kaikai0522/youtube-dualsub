"""End-to-end pipeline behaviour with the GPU and the network faked out.

Covers the properties that only appear once the stages are chained: caching,
resumption, streaming, and the manual-caption shortcut.
"""

from __future__ import annotations

import pytest

from youtube_dualsub.config import Settings, _merge
from youtube_dualsub.models import Cue, Fragment, Stage, Word
from youtube_dualsub.pipeline import orchestrator as orch
from youtube_dualsub.sources.ytdlp_source import AudioAsset, VideoInfo
from youtube_dualsub.store import Store

VIDEO = "IqcS1d3eXYc"


def info() -> VideoInfo:
    return VideoInfo(
        video_id=VIDEO, title="Minecraft Speedrunner Swap VS 3 Hunters",
        uploader="Dream", duration_s=3123.0, has_manual_subs=False, manual_sub_langs=(),
        language="en",
    )


def fragments() -> list[Fragment]:
    spec = [
        (0.0, 1.0, " Wait he's got gapples."),
        (1.2, 2.4, " We're cooked."),
        (3.0, 4.6, " Go for the portal!"),
    ]
    return [
        Fragment(s, e, t, [Word(start=s, end=e, text=t)]) for s, e, t in spec
    ]


class FakeClient:
    """Translates by numbering lines, so alignment is always satisfiable."""

    instances: list["FakeClient"] = []

    def __init__(self, model, **kwargs):
        self.model = model
        self.calls = 0
        self.unloaded = False
        FakeClient.instances.append(self)

    def ensure_available(self):
        return None

    def complete_json(self, prompt, *, system=None, max_tokens=None):
        self.calls += 1
        count = sum(1 for line in prompt.split("Lines:")[-1].splitlines() if line.strip())
        return {str(i + 1): f"譯文{i + 1}" for i in range(count)}

    def preload(self):
        log_event("preload")

    def unload(self):
        self.unloaded = True

    def unload_and_wait(self):
        log_event("release")


#: What touched the GPU, in order.
EVENTS: list[str] = []
log_event = EVENTS.append


@pytest.fixture
def settings() -> Settings:
    return _merge(
        Settings(),
        {
            "vocals": {"enabled": False},
            "context": {"enabled": False},
            "diarization": {"enabled": False},
            "translate": {"batch_size": 2, "min_batch_size": 2, "parallel": 1},
        },
    )


@pytest.fixture
def store(tmp_path) -> Store:
    return Store(tmp_path / "test.sqlite3")


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    calls = {"audio": 0, "asr": 0, "captions": 0}
    audio_file = tmp_path / "audio.m4a"
    audio_file.write_bytes(b"not really audio")

    def get_audio(video_info, settings, progress=None):
        calls["audio"] += 1
        return AudioAsset(path=audio_file, info=video_info, format_spec="test")

    def transcribe(path, settings, language=None, prompt=None, duration_s=None, progress=None):
        calls["asr"] += 1
        log_event("whisper")
        calls["asr_language"] = language
        return orch.asr_stage.Transcription(fragments=fragments(), language=language or "en")

    def get_manual_captions(video_info, settings):
        calls["captions"] += 1
        return None

    monkeypatch.setattr(orch.audio_stage, "probe", lambda video_id, settings: info())
    monkeypatch.setattr(orch.audio_stage, "get_audio", get_audio)
    monkeypatch.setattr(orch.audio_stage, "get_manual_captions", get_manual_captions)
    monkeypatch.setattr(orch.asr_stage, "transcribe", transcribe)
    monkeypatch.setattr(orch, "OllamaClient", FakeClient)
    FakeClient.instances = []
    EVENTS.clear()
    return calls


def test_a_full_run_produces_bilingual_cues(settings, store, fakes):
    result = orch.Orchestrator(settings, store).run(VIDEO)

    assert result.title == "Minecraft Speedrunner Swap VS 3 Hunters"
    assert result.cues
    assert all(isinstance(c, Cue) for c in result.cues)
    assert all(c.source for c in result.cues)
    assert all(c.target for c in result.cues)
    assert store.get_job(VIDEO)["stage"] == Stage.DONE.value


def test_batches_stream_out_before_the_job_finishes(settings, store, fakes):
    """Decision Q16: the first batch reaches the viewer while later ones run."""
    emissions: list[int] = []

    orch.Orchestrator(settings, store).run(
        VIDEO, on_cues=lambda cues, lo, hi: emissions.append(len(cues))
    )

    assert len(emissions) >= 2, "cues should arrive incrementally, not once at the end"


def test_a_second_run_reuses_the_transcript_and_the_translation(settings, store, fakes):
    orch.Orchestrator(settings, store).run(VIDEO)
    first_calls = FakeClient.instances[0].calls

    orch.Orchestrator(settings, store).run(VIDEO)

    assert fakes["asr"] == 1, "Whisper must not run again"
    assert fakes["audio"] == 1, "the audio must not be downloaded again"
    assert sum(c.calls for c in FakeClient.instances) == first_calls


def test_retranslating_keeps_the_transcript(settings, store, fakes):
    """Swapping models costs 10 minutes, not 13."""
    orch.Orchestrator(settings, store).run(VIDEO)

    orch.Orchestrator(settings, store).run(VIDEO, force_retranslate=True)

    assert fakes["asr"] == 1
    assert sum(c.calls for c in FakeClient.instances) > FakeClient.instances[0].calls


def test_changing_the_llm_invalidates_only_the_translation(settings, store, fakes):
    orch.Orchestrator(settings, store).run(VIDEO)

    other = _merge(settings, {"translate": {"model": "qwen3:14b"}})
    result = orch.Orchestrator(other, store).run(VIDEO)

    assert fakes["asr"] == 1
    assert result.cues


def test_human_captions_skip_audio_and_whisper_entirely(settings, store, monkeypatch, fakes):
    """Decision Q2: a human transcript beats ours, is aligned, and is free."""
    monkeypatch.setattr(
        orch.audio_stage,
        "get_manual_captions",
        lambda video_info, s: (
            "en", [(0.0, 1.5, "Wait he's got gapples."), (1.6, 3.0, "We're cooked.")]
        ),
    )

    result = orch.Orchestrator(settings, store).run(VIDEO)

    assert result.used_manual_captions is True
    assert fakes["asr"] == 0
    assert fakes["audio"] == 0
    assert len(result.cues) >= 1


def test_human_caption_lines_are_kept_as_the_human_cut_them(settings, store, monkeypatch, fakes):
    """A caption line ending mid-sentence stays its own line; nothing is re-glued."""
    lines = [(0.0, 2.0, "so we're going to head"), (2.0, 4.0, "to the red tower and then")]
    monkeypatch.setattr(orch.audio_stage, "get_manual_captions", lambda i, s: ("en", lines))

    result = orch.Orchestrator(settings, store).run(VIDEO)

    assert [s.text for s in result.sentences] == [text for _, _, text in lines]


def test_the_spoken_language_reaches_whisper_and_is_remembered(settings, store, fakes):
    result = orch.Orchestrator(settings, store).run(VIDEO)

    assert fakes["asr_language"] == "en", "YouTube's reported language is passed to Whisper"
    assert result.language == "en"
    assert store.get_job(VIDEO)["language"] == "en"

    again = orch.Orchestrator(settings, store).run(VIDEO)
    assert again.language == "en", "a cached transcript still knows its language"



def test_cancelling_pauses_and_keeps_what_was_finished(settings, store, fakes):
    seen = {"batches": 0}

    def cancel_after_first_batch() -> bool:
        return seen["batches"] >= 1

    def count(cues, lo, hi):
        seen["batches"] += any(c.target for c in cues)  # the original alone comes first

    with pytest.raises(orch.Cancelled):
        orch.Orchestrator(settings, store).run(
            VIDEO, on_cues=count, should_cancel=cancel_after_first_batch
        )

    assert store.get_job(VIDEO)["stage"] == Stage.PAUSED.value
    assert store.load_sentences(VIDEO, settings.asr_fingerprint), "transcript must survive"
    assert store.load_translations(
        VIDEO, settings.asr_fingerprint, settings.translation_fingerprint
    ), "finished batches must survive"


def test_resuming_only_translates_what_is_missing(settings, store, fakes):
    seen = {"batches": 0}

    def count(cues, lo, hi):
        seen["batches"] += any(c.target for c in cues)  # the original alone comes first

    with pytest.raises(orch.Cancelled):
        orch.Orchestrator(settings, store).run(
            VIDEO, on_cues=count, should_cancel=lambda: seen["batches"] >= 1
        )

    done_before = len(
        store.load_translations(VIDEO, settings.asr_fingerprint, settings.translation_fingerprint)
    )
    result = orch.Orchestrator(settings, store).run(VIDEO)

    assert 0 < done_before < len(result.translations)
    assert fakes["asr"] == 1


def test_an_unreachable_llm_degrades_to_english_only(settings, store, fakes, monkeypatch):
    """Decision Q19: English subtitles still beat none."""
    from youtube_dualsub.llm import LlmError

    class Unreachable(FakeClient):
        def ensure_available(self):
            raise LlmError("Ollama is not running")

    monkeypatch.setattr(orch, "OllamaClient", Unreachable)

    result = orch.Orchestrator(settings, store).run(VIDEO)

    assert result.cues
    assert all(c.source for c in result.cues)
    assert all(c.target == "" for c in result.cues)


def test_the_original_is_on_screen_before_the_first_translation(settings, store, fakes):
    seen: list[list[Cue]] = []
    orch.Orchestrator(settings, store).run(VIDEO, on_cues=lambda cues, lo, hi: seen.append(cues))

    assert {c.target for c in seen[0]} == {""}
    assert seen[0][0].source.startswith("Wait") and seen[0][-1].source == "Go for the portal!"


def test_the_original_does_not_wait_for_the_summary(settings, store, fakes, monkeypatch):
    order: list[str] = []
    monkeypatch.setattr(
        orch.context_stage, "build_context", lambda *a, **k: order.append("summary") or orch.VideoContext()
    )
    settings = _merge(settings, {"context": {"enabled": True}})
    orch.Orchestrator(settings, store).run(VIDEO, on_cues=lambda *a: order.append("cues"))

    assert order[:2] == ["cues", "summary"]


def test_translation_starts_at_the_viewer(settings, store, fakes):
    """Three lines, the viewer at the last one."""
    seen: list[list[Cue]] = []
    orch.Orchestrator(settings, store).run(
        VIDEO, on_cues=lambda cues, lo, hi: seen.append(cues), position=lambda: 3.5
    )

    assert [c.source for c in seen[1]] == ["Go for the portal!"]
    assert seen[1][0].target


def test_a_short_line_merged_across_two_batches_is_shown_at_once(settings, store, fakes):
    """The first two lines share a cue; the viewer is at the second, so its batch
    comes first. Its translation must not wait for the last pass."""
    seen: list[tuple[list[Cue], float]] = []
    orch.Orchestrator(settings, store).run(
        VIDEO, on_cues=lambda cues, lo, hi: seen.append((cues, lo)), position=lambda: 1.5
    )

    cues, lo = seen[1]
    assert cues[0].source.endswith("We're cooked.") and cues[0].target
    assert lo == cues[0].start, "the window covers the cue, or the client keeps the old one too"


class TestAutoCaptions:
    ENGLISH = [
        (0.0, 2.0, [(0.0, ">> Wait, he's got gapples.")]),
        (2.0, 4.0, [(2.0, "We're cooked.")]),
        (4.0, 6.0, [(4.0, "Go for the portal!")]),
    ]
    JAPANESE = [
        (0.0, 2.0, [(0.0, "待って、やばい。")]),
        (2.0, 4.0, [(2.0, "もうだめだ。")]),
        (50.0, 52.0, [(50.0, "ポータルに行け!")]),
    ]

    @pytest.fixture
    def settings(self, settings) -> Settings:
        # Gap filling decodes the audio again, and the audio here is fake.
        return _merge(settings, {"asr": {"youtube_gap_fill": False}})

    @pytest.fixture
    def captions(self, monkeypatch, fakes):
        def use(language, lines):
            from dataclasses import replace

            monkeypatch.setattr(
                orch.audio_stage, "probe", lambda v, s: replace(info(), language=language)
            )
            monkeypatch.setattr(orch.audio_stage, "get_auto_captions", lambda i, s: lines)

        return use

    def test_without_ollama_the_draft_shows_the_original(
        self, settings, store, fakes, captions, monkeypatch
    ):
        from youtube_dualsub.llm import LlmError

        def unreachable(self):
            raise LlmError("Ollama is not running")

        monkeypatch.setattr(FakeClient, "ensure_available", unreachable)
        captions("ja", self.JAPANESE)
        _, frames = self.screen(settings, store)

        assert [c.source for c in frames[0]] == ["待って、やばい。", "もうだめだ。", "ポータルに行け!"]
        assert "gapples" in frames[-1][0].source and fakes["asr"] == 1

    @staticmethod
    def screen(settings, store, **kwargs):
        """What the viewer has after each event, spliced as the server does."""
        from youtube_dualsub.jobs import _splice

        frames: list[list[Cue]] = [[]]
        result = orch.Orchestrator(settings, store).run(
            VIDEO,
            on_cues=lambda cues, lo, hi: frames.append(_splice(frames[-1], cues, lo, hi)),
            **kwargs,
        )
        return result, frames[1:]

    def test_punctuated_english_is_the_transcript(self, settings, store, fakes, captions):
        captions("en-US", self.ENGLISH)
        result = orch.Orchestrator(settings, store).run(VIDEO)

        assert result.used_auto_captions is True
        assert (fakes["audio"], fakes["asr"]) == (0, 0)
        assert [s.text for s in result.sentences] == [
            "Wait, he's got gapples.", "We're cooked.", "Go for the portal!",
        ]
        assert store.load_sentences(VIDEO, settings.asr_fingerprint)

    def test_english_without_punctuation_goes_to_whisper(self, settings, store, fakes, captions):
        captions("en", [(i, i + 1, [(i, "so we are going to go now i think")]) for i in range(9)])
        result = orch.Orchestrator(settings, store).run(VIDEO)

        assert result.used_auto_captions is False
        assert fakes["asr"] == 1

    def test_the_languages_can_be_switched_off(self, settings, store, fakes, captions):
        captions("en", self.ENGLISH)
        settings = _merge(settings, {"audio": {"auto_caption_languages": []}})
        orch.Orchestrator(settings, store).run(VIDEO)

        assert fakes["asr"] == 1

    def test_human_captions_still_come_first(self, settings, store, fakes, captions, monkeypatch):
        captions("en", self.ENGLISH)
        monkeypatch.setattr(
            orch.audio_stage, "get_manual_captions", lambda i, s: ("en", [(0.0, 1.5, "Hi.")])
        )
        result = orch.Orchestrator(settings, store).run(VIDEO)

        assert result.used_manual_captions and not result.used_auto_captions

    def test_japanese_shows_a_draft_and_ends_with_whispers_lines(
        self, settings, store, fakes, captions
    ):
        captions("ja", self.JAPANESE)
        result, frames = self.screen(settings, store)

        drafted = next(f for f in frames if all(c.target for c in f))
        assert [c.source for c in drafted] == ["待って、やばい。", "もうだめだ。", "ポータルに行け!"]
        assert frames[-1] == result.cues, "no draft line may survive, even past the last cue"
        assert [s.text for s in result.sentences] == [f.text.strip() for f in fragments()]

    def test_a_translated_draft_never_turns_back_into_bare_original(
        self, settings, store, fakes, captions
    ):
        captions("ja", self.JAPANESE)
        _, frames = self.screen(settings, store)

        first = next(i for i, f in enumerate(frames) if all(c.target for c in f))
        assert all(c.target for f in frames[first:] for c in f)

    def test_the_model_leaves_the_gpu_before_whisper_loads(self, settings, store, fakes, captions):
        """They do not fit together: 11.4 GB, and 1.4 GB left."""
        captions("ja", self.JAPANESE)
        self.screen(settings, store)

        assert EVENTS == ["preload", "release", "whisper"]

    def test_the_draft_reaches_only_as_far_as_whisper_needs(
        self, settings, store, fakes, captions
    ):
        captions("ja", self.JAPANESE)
        settings = _merge(settings, {"audio": {"draft_base_s": 10.0, "draft_share": 0.0}})
        _, frames = self.screen(settings, store, should_cancel=lambda: False)

        whisper_at = next(i for i, f in enumerate(frames) if any("gapples" in c.source for c in f))
        assert [bool(c.target) for c in frames[whisper_at - 1]] == [True, True, False]

    def test_progress_says_that_a_draft_is_showing(self, settings, store, fakes, captions):
        captions("ja", self.JAPANESE)
        seen: list[tuple[Stage, bool]] = []
        self.screen(settings, store, on_progress=lambda p: seen.append((p.stage, p.draft)))

        assert (Stage.DRAFT, False) in seen and (Stage.TRANSLATE, True) in seen
        assert seen[0] == (Stage.AUDIO, False) and seen[-1] == (Stage.DONE, False)

    def test_a_failed_draft_does_not_fail_the_job(
        self, settings, store, fakes, captions, monkeypatch
    ):
        captions("ja", self.JAPANESE)
        real = orch.translate_stage.translate_sentences

        def broken_once(*args, **kwargs):
            monkeypatch.setattr(orch.translate_stage, "translate_sentences", real)
            raise RuntimeError("Ollama went away")

        monkeypatch.setattr(orch.translate_stage, "translate_sentences", broken_once)
        result, frames = self.screen(settings, store)

        assert fakes["asr"] == 1
        assert frames[-1] == result.cues and all(c.target for c in result.cues)

    def test_leaving_during_the_draft_pauses_before_whisper(
        self, settings, store, fakes, captions
    ):
        captions("ja", self.JAPANESE)
        seen = {"n": 0}

        def count(cues, lo, hi):
            seen["n"] += 1

        with pytest.raises(orch.Cancelled):
            orch.Orchestrator(settings, store).run(
                VIDEO, on_cues=count, should_cancel=lambda: seen["n"] >= 2
            )

        assert fakes["asr"] == 0
        assert store.get_job(VIDEO)["stage"] == Stage.PAUSED.value
        assert not store.load_sentences(VIDEO, settings.asr_fingerprint), "a draft is not kept"

    def test_nobody_watching_means_no_draft(self, settings, store, fakes, captions):
        """The CLI wants the file, not something to look at meanwhile."""
        captions("ja", self.JAPANESE)
        orch.Orchestrator(settings, store).run(VIDEO)

        assert "preload" not in EVENTS
        assert store.get_job(VIDEO)["stage"] == Stage.DONE.value


class TestSpeakers:
    @pytest.fixture
    def diarized(self, settings, monkeypatch, fakes):
        from youtube_dualsub.pipeline.diarize import Turn

        calls = {"n": 0}

        def fake_diarize(path, settings, progress=None):
            calls["n"] += 1
            return [Turn(0.0, 2.5, "1"), Turn(2.9, 5.0, "2")]

        monkeypatch.setattr(orch.diarize_stage, "diarize", fake_diarize)
        # The fakes speak English; diarization is on for it here so the
        # plumbing is tested. By default English skips it (next test).
        return _merge(
            settings, {"diarization": {"enabled": True, "languages": ["en", "ja"]}}
        ), calls

    def test_english_skips_diarization_by_default(self, settings, store, monkeypatch, fakes):
        calls = {"n": 0}
        monkeypatch.setattr(
            orch.diarize_stage, "diarize", lambda *a, **k: calls.__setitem__("n", 1) or []
        )
        settings = _merge(settings, {"diarization": {"enabled": True}})
        result = orch.Orchestrator(settings, store).run(VIDEO)

        assert calls["n"] == 0
        assert all(s.speaker is None for s in result.sentences)

    def test_whisper_lines_carry_their_speaker(self, diarized, store):
        settings, _ = diarized
        result = orch.Orchestrator(settings, store).run(VIDEO)

        assert [s.speaker for s in result.sentences] == ["1", "1", "2"]
        assert store.load_sentences(VIDEO, settings.asr_fingerprint)[2].speaker == "2"

    def test_caption_lines_get_their_speaker_from_the_audio(self, diarized, store, monkeypatch, fakes):
        settings, calls = diarized
        monkeypatch.setattr(
            orch.audio_stage, "get_manual_captions",
            lambda i, s: ("en", [(0.0, 2.0, "Wait he's got gapples."), (3.0, 4.5, "Go!")]),
        )

        result = orch.Orchestrator(settings, store).run(VIDEO)

        assert fakes["audio"] == 1, "captions need the audio for speakers"
        assert fakes["asr"] == 0
        assert [s.speaker for s in result.sentences] == ["1", "2"]

    def test_a_diarization_failure_only_costs_the_speakers(self, diarized, store, monkeypatch):
        settings, _ = diarized

        def broken(*a, **k):
            raise RuntimeError("model download failed")

        monkeypatch.setattr(orch.diarize_stage, "diarize", broken)
        result = orch.Orchestrator(settings, store).run(VIDEO)

        assert result.cues
        assert all(s.speaker is None for s in result.sentences)
