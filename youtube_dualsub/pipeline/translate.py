"""Batch translation into Traditional Chinese.

The dangerous failure mode of this stage is not crashing — it is *lying*. A
model told to translate "naturally" will happily invent detail the speaker
never uttered, and the user cannot catch it, because not understanding the
source language is why they are here. So the prompt carries three hard
constraints (decision Q27): carry the tone, add nothing, and when unsure prefer
a literal rendering over an invention. The source line stays on screen
underneath as the user's own check.

A line is a subtitle cue, not necessarily a sentence. Human captions are cut
where a person chose to cut them, often mid-sentence, and a Japanese sentence
puts its verb last — the half on screen now may only make sense once the next
line arrives. So every batch also shows the model the lines that *follow* it,
marked as context, as well as the pairs that preceded it.

The other failure mode is misalignment. If the model returns 29 lines for a
batch of 30, naive zipping shifts every remaining subtitle in the video. So the
model answers in an index-keyed JSON object, the result is verified against the
indices that went in, and a mismatch triggers: retry, then halve the batch,
then translate one sentence at a time, then finally give up on those specific
sentences and show the original line (decision Q19). Misalignment can cost a batch;
it can never cost the video.
"""

from __future__ import annotations

import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Sequence


from ..config import Settings
from ..lang import is_cjk, language_name
from ..llm import LlmError, OllamaClient
from ..models import Sentence, Translation, TranslationStatus, VideoContext

log = logging.getLogger(__name__)

ProgressCb = Callable[[float | None, str], None]
BatchCb = Callable[[list[Translation]], None]

_SYSTEM = """You are a professional subtitle translator working from {source} into {target}.

You translate spoken dialogue for viewers who do not understand {source}.
You obey three rules without exception:

1. CARRY THE TONE. Keep shouting, swearing, interjections and slang. If the speaker
   yells "GO GO GO", the subtitle yells too. Do not sanitise and do not formalise.
2. ADD NOTHING. Never introduce a fact, name, number or explanation that is not in
   the source line. No bracketed notes, no clarifications, no filling in gaps.
3. WHEN UNSURE, STAY LITERAL. A plain rendering is always better than a confident
   invention.

Other requirements:
- Write {target} only. Never use Simplified Chinese characters or mainland-Chinese
  vocabulary (影片 not 视频, 軟體 not 软件, 品質 not 质量, 網路 not 网络).
- One input line produces exactly one output line. Never merge, split or reorder.
- A line is one subtitle and may be only part of a sentence that continues on the
  next line. Translate each line as that part, so the lines read naturally in order.
  Never move words from one numbered line into another.
- Use the established terminology exactly. A person's name that is not listed stays
  as it is written in the source.
- Keep lines short enough to read at speaking pace; drop filler that carries no
  meaning ("uh", "like", "えっと") rather than padding the line.
- If a line is unintelligible, output your best guess of the words, not a description
  of the problem.{addendum}"""

_JAPANESE_ADDENDUM = """
- Japanese: carry casual or polite speech through word choice, not explanation.
  先輩 is 前輩. Laughter written as w, ww or 草 becomes 笑 or （笑）. Do not add
  subjects or pronouns the Japanese leaves out unless Chinese grammar needs one."""

_LITERAL_ADDENDUM = """
- This job is set to LITERAL mode: stay as close to the source wording as the target
  language allows, even where it reads stiffly."""

_USER = """{context_block}{lookahead_block}Translate every numbered line below into {target}.

Answer with a JSON object whose keys are the line numbers as strings and whose values
are the translations. Include every number, and nothing else:

{{"1": "...", "2": "..."}}

Lines:
{lines}"""


def translate_sentences(
    sentences: Sequence[Sentence],
    context: VideoContext,
    settings: Settings,
    *,
    language: str | None = None,
    glossary: dict[str, str] | None = None,
    client: OllamaClient | None = None,
    on_batch: BatchCb | None = None,
    progress: ProgressCb | None = None,
    position: Callable[[], float] = lambda: 0.0,
) -> list[Translation]:
    """Translate ``sentences``, emitting each finished batch through ``on_batch``.

    Batches are emitted as they complete so the viewer can start watching after
    the first one instead of waiting for the whole video (decision Q16).
    ``position`` is where the viewer is now, in seconds; those lines come first.
    """
    if not sentences:
        return []

    cfg = settings.translate
    owns_client = client is None
    if client is None:
        client = OllamaClient(
            cfg.model,
            num_ctx=cfg.num_ctx,
            temperature=cfg.temperature,
            timeout_s=cfg.request_timeout_s,
            think=cfg.think,
        )

    system = _system_prompt(settings, language)
    terms = {**context.terms, **(glossary or {})}

    schedule = _Schedule(
        [s.end for s in sentences], cfg.batch_size, cfg.opening_batch_size, position
    )
    results: list[Translation] = []
    #: (source, target) per finished line, None where translation failed. What
    #: the next batch reads as its history, so pronouns and running jokes stay
    #: coherent.
    pairs: dict[int, tuple[str, str] | None] = {}
    lock = threading.Lock()
    stop = threading.Event()

    def translate_run(run: range) -> None:
        batch = sentences[run.start : run.stop]
        upcoming = [s.text for s in sentences[run.stop : run.stop + cfg.lookahead_lines]]
        with lock:
            history = _history(pairs, run.start, cfg.context_pairs)
        translated = _translate_batch(
            client, batch, system, _context_block(context.summary, _relevant(terms, batch)),
            history, settings, upcoming=upcoming,
        )

        # Callbacks write to SQLite and rebuild cues from shared state, so
        # workers take turns delivering; only the model calls overlap.
        with lock:
            for i, s, t in zip(run, batch, translated, strict=True):
                pairs[i] = (s.text, t.text) if t.status is TranslationStatus.OK else None
            results.extend(translated)
            if progress:
                progress(
                    len(pairs) / len(sentences), f"Translated {len(pairs)}/{len(sentences)} lines"
                )
            if on_batch:
                on_batch(translated)

    def work(last: range | None) -> None:
        while not stop.is_set():
            run = schedule.next(last)
            if run is None:
                return
            translate_run(run)
            last = run

    try:
        # Alone first: the viewer is waiting for exactly these lines.
        opening = schedule.next(None)
        translate_run(opening)
        with ThreadPoolExecutor(cfg.parallel, thread_name_prefix="translate") as pool:
            # One worker reads on from the opening lines; the others spread out.
            futures = [
                pool.submit(work, opening if i == 0 else None) for i in range(cfg.parallel)
            ]
            try:
                for future in futures:
                    future.result()
            except BaseException:
                # A cancelled job (raised from on_batch) stops every worker at
                # its next batch; finished batches are already saved.
                stop.set()
                raise
    finally:
        if owns_client:
            client.unload()

    results.sort(key=lambda t: t.index)
    if progress:
        failed = sum(1 for t in results if t.status is TranslationStatus.SOURCE_FALLBACK)
        note = f", {failed} left untranslated" if failed else ""
        progress(1.0, f"Translated {len(results)} lines{note}")
    return results


def _history(
    pairs: dict[int, tuple[str, str] | None], start: int, count: int
) -> list[tuple[str, str]]:
    """The last ``count`` finished pairs that lead straight up to line ``start``."""
    out: list[tuple[str, str]] = []
    i = start - 1
    while len(out) < count and i in pairs:
        if pairs[i]:
            out.append(pairs[i])
        i -= 1
    return out[::-1]


class _Schedule:
    """Which lines a free worker translates next, as a range.

    1. The first untranslated line from the playhead on, unless a worker is
       about to reach it: at the start, and again after the viewer seeks. A few
       lines at first, because the viewer is waiting for them.
    2. Else the lines after the worker's last, so that it carries its own
       history; only the start of a run is translated cold.
    3. Else the middle of the longest untouched run, looking ahead of the
       playhead before looking behind it. With eight workers on a fresh video
       that is eight evenly spaced runs.

    One worker reading on from the playhead stays ahead of it: at an eighth of
    the throughput it does about 1.1 lines a second, and people speak 0.5.
    """

    def __init__(
        self, ends: Sequence[float], size: int, opening: int, position: Callable[[], float]
    ) -> None:
        self._ends = ends
        self._size = size
        self._opening = min(opening, size)
        self._position = position
        self._free = [True] * len(ends)
        #: Where each busy worker will read on from.
        self._heading: set[int] = set()
        self._lock = threading.Lock()

    def next(self, last: range | None) -> range | None:
        """Lines for the worker that just finished ``last``; None when there are none."""
        with self._lock:
            if last:
                self._heading.discard(last.stop)
            start, size = self._pick(last)
            if start is None:
                return None
            stop = start
            while stop < min(start + size, len(self._free)) and self._free[stop]:
                self._free[stop] = False
                stop += 1
            self._heading.add(stop)
            return range(start, stop)

    def _pick(self, last: range | None) -> tuple[int | None, int]:
        at = self._position()
        count = len(self._free)
        current = next((i for i, end in enumerate(self._ends) if end > at), 0)
        wanted = next((i for i in range(current, count) if self._free[i]), None)
        reading_on = last is not None and last.stop < count and self._free[last.stop]
        if (
            wanted is not None
            and wanted not in self._heading
            and not (reading_on and wanted == last.stop)
        ):
            return wanted, self._opening
        if reading_on:
            # 4, 8, 16: up to full batches once the viewer has something to read.
            return last.stop, min(self._size, 2 * len(last))
        for lo, hi in ((current, count), (0, current)):
            runs = self._runs(lo, hi)
            if runs:
                a, b = max(runs, key=lambda run: run[1] - run[0])
                batches = -(-(b - a) // self._size)
                return a + batches // 2 * self._size, self._size
        return None, 0

    def _runs(self, lo: int, hi: int) -> list[tuple[int, int]]:
        """Untouched ``[a, b)`` runs, less the lines a busy worker goes to next."""
        runs = []
        i = lo
        while i < hi:
            if not self._free[i]:
                i += 1
                continue
            a = i
            while i < hi and self._free[i]:
                i += 1
            if a in self._heading:
                a += self._size
            if a < i:
                runs.append((a, i))
        return runs


# --------------------------------------------------------------------------


def _translate_batch(
    client: OllamaClient,
    batch: Sequence[Sentence],
    system: str,
    context_block: str,
    history: list[tuple[str, str]],
    settings: Settings,
    *,
    upcoming: Sequence[str] = (),
) -> list[Translation]:
    cfg = settings.translate
    # The model reads the conversation in the order it happened: what came
    # before (history), then what comes after (look-ahead), then the lines.
    prompt = _USER.format(
        context_block=context_block + _history_block(history),
        lookahead_block=_lookahead_block(upcoming),
        target=cfg.target_language,
        lines="\n".join(f"{i + 1}. {s.text}" for i, s in enumerate(batch)),
    )

    max_tokens = len(batch) * cfg.max_tokens_per_line + cfg.max_tokens_overhead
    for attempt in range(cfg.max_retries):
        try:
            raw = client.complete_json(prompt, system=system, max_tokens=max_tokens)
            texts = _align(raw, len(batch))
        except (LlmError, _Misaligned) as exc:
            log.warning(
                "batch of %d failed on attempt %d/%d: %s",
                len(batch),
                attempt + 1,
                cfg.max_retries,
                exc,
            )
            continue
        return [
            Translation(index=s.index, text=text, status=TranslationStatus.OK)
            for s, text in zip(batch, texts, strict=True)
        ]

    # Halve and recurse: a batch that will not align at 30 lines usually aligns
    # at 15, and the smaller the batch the smaller the blast radius.
    if len(batch) > cfg.min_batch_size:
        mid = len(batch) // 2
        first, second = batch[:mid], batch[mid:]
        return _translate_batch(
            client, first, system, context_block, history, settings,
            upcoming=[s.text for s in second][: cfg.lookahead_lines] or upcoming,
        ) + _translate_batch(
            client, second, system, context_block, history, settings, upcoming=upcoming
        )
    if len(batch) > 1:
        out: list[Translation] = []
        for i, sentence in enumerate(batch):
            rest = [s.text for s in batch[i + 1 :]] + list(upcoming)
            out.extend(
                _translate_batch(
                    client, [sentence], system, context_block, history, settings,
                    upcoming=rest[: cfg.lookahead_lines],
                )
            )
        return out

    sentence = batch[0]
    log.error("giving up on sentence %d; showing the source line", sentence.index)
    return [
        Translation(
            index=sentence.index,
            text=sentence.text,
            status=TranslationStatus.SOURCE_FALLBACK,
        )
    ]


class _Misaligned(RuntimeError):
    pass


def _align(raw: object, expected: int) -> list[str]:
    """Turn the model's answer into exactly ``expected`` non-empty lines."""
    if isinstance(raw, list):
        raw = {str(i + 1): v for i, v in enumerate(raw)}
    if not isinstance(raw, dict):
        raise _Misaligned(f"expected a JSON object, got {type(raw).__name__}")

    normalized: dict[int, str] = {}
    for key, value in raw.items():
        try:
            index = int(str(key).strip().rstrip("."))
        except ValueError:
            continue
        if isinstance(value, str) and value.strip():
            normalized[index] = value.strip()

    missing = [i for i in range(1, expected + 1) if i not in normalized]
    if missing:
        raise _Misaligned(
            f"missing line(s) {missing[:5]}{'...' if len(missing) > 5 else ''} of {expected}"
        )
    return [normalized[i] for i in range(1, expected + 1)]


def _system_prompt(settings: Settings, language: str | None) -> str:
    cfg = settings.translate
    addendum = _JAPANESE_ADDENDUM if (language or "").startswith("ja") else ""
    if cfg.style == "literal":
        addendum += _LITERAL_ADDENDUM
    return _SYSTEM.format(
        source=language_name(language), target=cfg.target_language, addendum=addendum
    )


def _relevant(terms: dict[str, str], batch: Sequence[Sentence]) -> dict[str, str]:
    """Only the terms that occur in this batch.

    Sending all eighty terms with every batch cost prefill time on every
    request and diluted the ones that mattered; a model follows a list of four
    far more reliably than a list of eighty.
    """
    text = "\n".join(s.text for s in batch)
    lowered = text.lower()
    out: dict[str, str] = {}
    for source, target in terms.items():
        if not source:
            continue
        if is_cjk(source):
            hit = source in text
        else:
            hit = re.search(rf"(?<![A-Za-z]){re.escape(source.lower())}", lowered) is not None
        if hit:
            out[source] = target
    return out


def _context_block(summary: str, terms: dict[str, str]) -> str:
    parts: list[str] = []
    if summary:
        parts.append(f"What this video is about:\n{summary}")
    if terms:
        rendered = "\n".join(f"- {src} -> {dst}" for src, dst in terms.items())
        parts.append(
            "Established terminology. Use these renderings exactly:\n" + rendered
        )
    return "\n\n".join(parts) + "\n\n" if parts else ""


def _lookahead_block(upcoming: Sequence[str]) -> str:
    if not upcoming:
        return ""
    rendered = "\n".join(upcoming)
    return (
        "The lines that come right after, for context only. Do not translate them:\n"
        f"{rendered}\n\n"
    )


def _history_block(history: list[tuple[str, str]]) -> str:
    if not history:
        return ""
    rendered = "\n".join(f"{src}\n  -> {dst}" for src, dst in history)
    return f"The immediately preceding lines, for continuity:\n{rendered}\n\n"



