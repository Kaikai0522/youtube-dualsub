# youtube_dualsub

Use traditional chinese to answer user.

Local bilingual YouTube subtitles. Pipeline, setup and tuning are in `README.md`;
this file carries only what the code and config cannot tell you on their own.

## Chesterton's fences

Each of these looks like an oversight or an easy improvement. Each was measured,
and removing it costs hours. Keep the fence; if you must move one, re-measure and
update the number here.

**Reasoning stays off** (`translate.think = False`). Both gemma4 and qwen3 are
reasoning models. Asked to translate a three-word line, gemma4 spent up to 4000
thinking tokens and filled the entire context before writing any answer — the
request returns an empty string ~100 seconds later with no error. Turning
reasoning off took a batch of ten from 60–100 s to ~2 s.

**The generation budget is enforced client-side by streaming, never with
`num_predict`.** Setting `num_predict` makes *every* request behave like a
runaway: the model emits exactly the cap and returns nothing, including requests
that succeeded moments earlier without it. `llm._stream_bounded` counts answer
chunks and closes the connection instead.

**Reasoning tokens arrive in a separate `thinking` field**, not as inline
`<think>` tags. Anything counting tokens must skip them, or it cuts models off
before they write a single character. The `_THINK` regex in `llm.py` is a
fallback for models that do inline it, and it never fires on Ollama.

**`asr.condition_on_previous_text = False`.** It reads like a coherence
regression. With it on, Whisper feeds its own output back as a prompt, so one
hallucination during a music sting seeds the next window and the damage cascades
for minutes of noisy multi-speaker audio.

**Whisper prompts go to the batched decoder only, and stay short.** Measured
against human captions: the title's names as a batched `initial_prompt` lowered
CER (English 2.0 → 1.5 %, Japanese 24.3 → 21.8 %) and tripled Japanese
punctuation, which segmentation lives on. The same text as sequential `hotwords`
raised it (English 1.0 → 4.3 %). A clip channel's hashtag pile (精華, 翻譯, 中文)
as the prompt sent the batched decoder into loops, so `build_prompt` keeps at most
six bracketed title names. Batched is 2–7× faster; the sequential decoder is the
repair path for chunks that loop.

**Japanese gaps inside a Whisper segment are not pauses** (`sentences._inside_cjk_word`).
Whisper reported 3.7 s between そ and こに, and 0.8 s between 金 and の玉. Cutting
there severs words; Japanese sentences break only at punctuation or segment ends.

**Word timestamps are corrected after decoding** (`asr.snap_to_speech`). Whisper
stamps the first kana of a phrase at the tail of the *previous* speaker's audio
(シ at 79.72 s, ャル、スマブラ… at 84.44 s), so a subtitle appeared 5 s early.
Words are clamped to Silero speech regions and a stranded kana run is moved back
next to its word. On a real three-speaker clip: lines stretched past 6 s went
5 → 0. Measure timing against human captions with a harness, not by eye.
Two more shapes of the same fault (`asr._unstrand`, 2026-09-29): a prefix
before a digit (で at 228.13 s, 1ラウンド at 235.04 s), and a gap hidden inside
an over-long first token (で stretched 598.53–600.41 s). On `v-V9NpCvPDk` 17 of
469 lines moved later; of those with a YouTube word time, 6 moved to within
0.4 s of it and 2 "moved away" only because YouTube's time was for an earlier
sentence in the same line. English (`km1IlBAZJH0`) is untouched by the kana rules. English has its own
shape (2026-11-06): a *sentence's* first one or two words stamped in earlier
speech — "That" 258.46 s, "was clean" 271.36 s; "lie. This" 273.69 s, "is
looking good." 282.65 s. On `PvTyTUkuem8` 91 words moved, up to 220 s; lines
"stranded" as a lone opening word 43 → 1. Only sentence heads move (fragment
start, or after .?! when the next word is lower case): further in, an English
pause is real. A harness that
matches a line's first words anywhere nearby is biased early (いや, これ recur);
match the first four letters and take the nearest occurrence.

**Why Whisper "misses" shouting: Silero, not Whisper** (measured 2026-09-29).
On `v-V9NpCvPDk` 418–452 s, Silero scored ≈ 0.00 over loud, clear speech that
Whisper transcribes well when handed the clip. Silero is stateful: the same 16 s
scored max 0.89 alone and 0.10 after the 30 s before it. Resetting its state
every 5–30 s only raised coverage of that stretch from 1 % to 13 %. pyannote's
segmentation (already run for diarization) covered 63 % of it. Unmeasured idea:
Silero ∪ pyannote as Whisper's speech regions — check recall on `0RcKbPmnvRU`
first, since longer chunks already hurt once (vad_threshold 0.2).

**English auto-captions are the transcript; Japanese ones are only a draft**
(`audio.auto_caption_languages`, `pipeline/autocaptions.py`, 2026-12-24). They
arrive 2–4 s after the click, Whisper's lines after 0.18–0.25 × the video's
length. Against human captions (`dualsub-eval` set) YouTube's track beat this
pipeline on every pooled metric in English (WER 24.9 vs 27.2 %, recall 97.4 vs
95.5 %, precision 97.0 vs 93.2 %). Japanese looks just as good on CER (23.6 vs
27.2 %) **and is not**: translated and scored against human Chinese captions
(33 min, character-bigram F, paired bootstrap) it came out 0.024 worse, 95 %
−0.042 to −0.004. Do not add `ja` on the strength of the CER. English had only 8
minutes with human Chinese (+0.016, −0.028 to +0.055): not shown to be worse,
which is weaker than shown to be equal.
A blind side-by-side viewing (2026-12-24, 12 clips) did not settle it either: only
the 6 clips of `fhpAolluo9g` compared the two recognisers, 4 preferred YouTube's
and 2 Whisper's, and all 6 picks were the right-hand version, so side alone
explains them. The other 6 (`Caxv8tLATnc`) were human captions mistaken for
Whisper. **A cached transcript is not necessarily Whisper's**: human captions are
stored under the same fingerprint, so check the video's `subtitles` first.

**An unpunctuated track is never the transcript** (`autocaptions.punctuated`).
4 of 15 English videos (`-C_hRVM0_po`, `92ziHtxeKDk`, `w_SWVBwcpdE`,
`mltj5p6l1-8`) had not one end mark in 2100–3500 words; the other 11 had one
every 3–17 words. Nothing lies in between, so the threshold is not delicate.
Those four go draft → Whisper like Japanese.

**The draft's model must have left the GPU before Whisper loads**
(`_Live.release_gpu`). gemma4:12b takes 11.4 GB and leaves 1.4 GB. An eviction
sent *while the model is loading* is ignored, and `ollama ps` lists nothing at
that moment, so "unload, then poll until the list is empty" returns at once with
14.9 GB still taken. Hence: join the preload first, then unload and poll. Once
loaded, the memory is back 0.25 s after the call.

**A draft is never stored, and never overwritten by untranslated lines.**
Translations join sentences by index, and YouTube may serve another track next
time. After a draft, `run` skips the "show the original first" step, and each
batch's window runs up to the next line's start: a draft cue in the pause between two
batches would otherwise belong to neither and stay on screen.

**Untranscribed speech is not re-transcribed.** Re-decoding the VAD speech no word
covers looked like the fix for lines lost in overlapping talk; measured, about
30 % of what it recovered was right and the rest was hallucination
(ありがとうございました, バイバーイ, ごちそうさまでした over laughter). A missed line
costs less than an invented one the viewer cannot check.

**Missed lines are filled from YouTube's auto-captions instead** (`pipeline/gapfill.py`).
That is a second recogniser, not a second try of Whisper. Shouting is what goes
missing: Silero scored a scream at 0.29 at most, under the 0.35 threshold, so
Whisper never saw it. **Do not lower `vad_threshold` to catch it:** 0.2 helped on
one clip and, on the human-captioned `0RcKbPmnvRU`, sent Whisper's recall from
85.3 % to 70.2 % (longer VAD chunks, more skipped inside them). YouTube's track
on that clip matched Whisper (recall 84.9 %, precision 93.1 % vs 92.0 %) and
mostly missed 4 of 48 lines to Whisper's 9. A line is added only when Whisper's
nearby words hold under a third of its text *and* cover under half its time:
2 of 2 added lines were right on `0RcKbPmnvRU`; on `VlaTbwhSSqk`, 19 added,
mostly the shouting, with one duplicate spelled differently (チャク様 / さくさま).
Only the original-language track (`ja-orig`, `ja`) is used; `[笑い]` tags are not
speech and must not end the line before them. Nor is English's `>>` speaker
mark, and matching ignores case (YouTube writes shouting as WORK TO DO): on
`PvTyTUkuem8` both together had added 28 lines of bare `>>` and duplicates of
lines Whisper had (104 of 712 lines carried a `>>`).

**Added lines keep YouTube's text but take Whisper's timing** (`gapfill.retime`).
Most auto-caption lines have no word offsets (372 of 505 on `v-V9NpCvPDk`), only
a display window: 何それ?何それ?やばい。ついてきてる。 was windowed 433.68–436.68 s
and spoken until 440.2 s, so it vanished mid-sentence. Whisper decodes each
line's window widened by 1.5 s / 5 s with the VAD off, and the line moves only
if half its letters are found there — so this is not re-transcription, and a
hallucination cannot reach the screen. On that video: 80 of 165 lines moved,
median start −0.7 s / end −0.6 s, none onto Whisper's own words, +88 s of GPU
time. Unverified against human timing: the one human-captioned clip adds only
two lines, both too short to align. The retime decode is greedy
(`asr.gap_retime_beam_size = 1`, 2026-11-06): its text is matched, never shown.
On `v-V9NpCvPDk` it halved the decode (113.9 → 56.1 s) and placed more lines by
decoding (69 → 82); on 200 lines Whisper also heard, starts over 1 s off went
42 → 34. Against human captions (`dualsub-eval`, all 8 videos) beam 5 was within
0.3 points of beam 1 on every pooled metric (ja recall 92.2 vs 92.0 %, precision
87.4 vs 87.1 %; en 95.6 vs 95.5 %, 93.5 vs 93.2 %) and slower on every video.
The one clip that moved was the screaming `yLnzdTS6oNI`: recall +1.2, precision
+1.9 for beam 5. If screaming content becomes the target, re-measure there.

**Lines decoding cannot place are force-aligned** (`gapfill.retime_forced`,
`asr.align_texts`, 2026-10-28). Decoding a shouted window loops (ああ ×30,
はぁっ ×40) or hears something else, so about half the added lines used to keep
YouTube's window, whose end is the *next* line's start (median 0.7 s late).
Forced alignment puts YouTube's own text through Whisper's alignment heads
without decoding. On 199 YouTube lines Whisper's main pass also heard (truth =
Whisper's word times), for the 29 decoding missed: ends over 1 s off 34 % →
14 %, starts 28 % → 17 %. Lines left on YouTube timing: 89 → 11 of 171 on
`v-V9NpCvPDk`, 14 → 2 of 20 on `VlaTbwhSSqk`. The edge words absorb window
silence, hence the trims in `forced_span`; a start more than 1 s before
YouTube's is not trusted; an alignment piled onto the window's last frames
(text not in the window) keeps YouTube's timing. A probability gate was tried
and changed nothing.

**A json3 line's first piece has no time of its own** (measured 2026-09-30). It
carries the line's start: on `d1MzjzSTwvc` これ was stamped 19.40 s and said at
12.72 s (Whisper had it), so a line opened with it after seven silent seconds.
Later pieces match Whisper within 0.3 s. `gapfill._drop_heard_edges` drops a
first piece Whisper heard back to the previous line, and last pieces Whisper
heard in place. Widening the retime window back 7 s to catch an early first word
(投げえ, 1.1 s late) was tried and reverted: lines matched earlier repeats of
their own words (何それ?何それ? 433.6 → 426.7 s on `v-V9NpCvPDk`). The
windows' total must stay under the audio length or faster-whisper asserts
(`asr._within`).

**The looping-chunk re-decode keeps its full ladder and beam** (measured
2026-11-06). It is the slowest part of transcription: 10 chunks took 69 of 153 s
on `v-V9NpCvPDk`, three of them 15–19 s each. Every faster variant scored ~4–5
points lower precision against YouTube's captions for the same spans (0.73 →
0.67–0.69) by adding junk like アッツァッツァ: repetition_penalty 1.1 +
no_repeat_ngram 4 (22 s), max_new_tokens 200 (39 s), beam 1 (87 s, slower).
A three-step ladder saved nothing. n = 10, so this is weak evidence; the
unmeasured alternative is dropping a looping chunk and letting gap-fill cover it.

**Short lines repeated by several people are speech, not a loop.** The repeat
filter only drops a line of 8+ characters said three times running; it used to
drop two speakers' "え？え？". Zero-length lines with 4+ characters are dropped
instead — that is the actual signature of a spliced-in loop.

**Human caption lines are kept as the human cut them** (`sentences_from_captions`),
even mid-sentence. The translator sees the next lines as look-ahead instead.
Re-gluing them into sentences produced 10-second run-ons on unpunctuated captions
and cues whose source and translation no longer matched.

**Manual captions are collapsed** (`ytdlp_source._collapse_rolling`). YouTube
serves captions as a rolling highlight: the same line re-sent every time the
highlighted word advances. On a real 6-minute video, 85 % of consecutive cues
were exact repeats and the median cue lasted 0.18 s — 262 real lines arriving as
1729 cues. Without the collapse the subtitles strobe and the translator is billed
for every duplicate.

**Manual captions lose their zero-width spaces, but keep zero-width joiners**
(`ytdlp_source._clean`, 2026-12-24). An uploader padded every line of
`Caxv8tLATnc` with U+200B, 14,072 in all. `\s` does not match them, so they
counted towards the row length and cut "You guys find / him?" in two. Same 692
lines, times and translation, cut both ways: 684 → 625 cues, under 0.8 s 22 → 10,
two-row cues 88 → 29. U+200C and U+200D stay: they hold emoji together and are
spelling in Persian and Hindi. The `Caxv8tLATnc` figures under "A source row is
at most 50 characters" were taken with the padding still in.

**A cue never outlives the next cue's start** (`pipeline/shape.py`). The
readability floor `min_duration_s` is a soft bound that only fills genuine gaps.
Holding a line longer covers the next speaker, which makes the subtitle lie about
who is talking. Fix flicker by merging short cues, never by extending them.
The one sanctioned exception is the overlay's dialogue row (`content.js`
`heldLine`, on trial since 2026-09-28): across a change of voice, the previous
line's translation stays on a dimmed, smaller row *above* the current cue for at
most 1.5 s. Its position and dimming say "already said", so it does not lie
about who is talking; the cues themselves are unchanged. Whisper never emits
truly simultaneous lines (3 overlaps > 0.3 s in ~7,500 cached lines), so this is
the only form "two rows" can take.

**Splitting protects known words.** Chinese has no spaces, so an index-based
split severs 種子碼 into 種 / 子碼. `shape._forbidden_cuts` protects glossary
renderings and Latin/number tokens, and balance beats filling: 23 characters
under a 20-character limit split 12 + 11, not 20 + 3. Everything else is kept
whole by jieba word spans (2026-11-24), segmented through OpenCC t2s because
its dictionary is Simplified (on Traditional text it glued 進田徑, 比賽並); a
number stays with its unit (25 / 歲), and a space is a break only between two
CJK characters. On `fhpAolluo9g` the old split gave 他 / 們, 專業田 / 徑選手.

**A source row is at most 50 characters, about the width of 20 Chinese
characters** (`shape.max_chars_en`, was 84). At 84 an English row filled the
player; on `fhpAolluo9g` 63 rows were over 50, on `Caxv8tLATnc` 174. Whichever
language needs more pieces sets the count. A piece shorter than
`min_duration_s` does not get its own cue: the pieces become two rows of one
cue (`\n`, which the overlay and both exports render). Splitting into cues
alone took sub-0.8 s flashes on `Caxv8tLATnc` from 31 to 108; with the rows,
31.

**Chrome match patterns carry no port.** `http://127.0.0.1:8756/*` in
`manifest.json` is invalid and Chrome rejects the *whole manifest*, so the
symptom is an extension that does nothing at all rather than a blocked request.
Use `http://127.0.0.1/*`.

**The content script uses `pagehide`.** YouTube's permissions policy blocks
`unload` and `beforeunload`; registering them throws rather than doing nothing.

**yt-dlp is upgraded at launch, never mid-job** (`start.ps1`). A stale yt-dlp
does not fail loudly; it 403s on every video, because YouTube's SABR migration
retires whatever client that release still knew how to use. Measured on
`nNWM9a-SNTQ`: 2026.07.04 could list formats via `android_vr` but every media URL
returned 403, and `ios`/`mweb`/`web_safari` returned no formats at all;
2026.08.19 switched to `visionos` and downloaded on the first format spec with
`format_chain` untouched. The version string is a date, so the staleness check
costs no network. Moving the upgrade into the pipeline's `AudioUnavailable`
handler looks obvious and does nothing: the running process already holds the old
`yt_dlp` module in memory, so the fix cannot take effect until the next restart.

**Ollama's tuning only applies to an Ollama that `start.ps1` launched.** The
tray app starts at login, so `OLLAMA_NUM_PARALLEL=8` / `OLLAMA_KV_CACHE_TYPE=q8_0`
were never live (its `server.log` showed 4 slots and an f16 cache). Fixing it
measured 60.5 → 57.9 s on 736 lines, n = 1 — near noise, which is why
`start.ps1` only warns. Where the time goes on a 27-minute Japanese video
(426 s before the retime change): Whisper 77 s, looping re-decode 69 s, gap-fill
retime ~150 s, diarization 40 s, context 16 s, translation 66 s. Translation is
not the bottleneck; transcription repairs are.

**Translation follows the playhead** (`translate._Schedule`). A free worker takes
the first untranslated line from the viewer on, unless another is about to reach
it; else it reads on from its own last line; else it opens the middle of the
longest gap. Reading on is what keeps the history: from the start of a video
about 9 batches are translated cold, against 7 with the old fixed lanes. After a
jump the batches grow 4, 8, 16 lines. With full batches at once, a seek on
`fhpAolluo9g` waited 22 s for its first translated line; with the ramp, 5–10 s
(three runs), and up to 6 s more bare original before the second batch lands.
That is the other seven requests sharing the GPU, and fewer workers do not help:
4 were no faster per batch (median 7.5 vs 6.1 s) and slower overall (132 lines:
14.9 s with 8 workers, 18.6 s with 4, 24.8 s with 1).

**What captions-first buys** (2026-12-24, no model loaded, a client playing in
real time): `fhpAolluo9g` watched from 600 s had its first translated line after
8.9 and 9.8 s, of which ~8 s is loading gemma4:12b. `VlaTbwhSSqk` took 10.6 s,
against 91.9 s with `audio.draft` off on the same busy machine; the whole job
went 103.5 → 114.7 s. From the first line to the end, every sample in which
someone was speaking had a translation (803 of 803), across the swap from draft
to Whisper.

**Stages run serially and release their VRAM.** Demucs (~4 GB), Whisper (~3 GB)
and a 12–14 B model (gemma4:12b: 11.4 GB) never coexist on a 16 GB card.
A candidate model must fit in about 9 GB; Qwen3.8-27B (15 GB) does not run here.

**Terminology is never hand-written; it is grounded in wiki titles** (`terms.py`).
gemma4:12b alone rendered 55/99 Minecraft terms the Taiwanese way (下界 for
Nether); wiki langlinks + `varianttitles["zh-tw"]` got 76/99 in 1.8 s, and most
"misses" were the old hand-made glossary being wrong. Each acceptance rule in
`terms._chinese_titles` came from a real wrong answer: section redirects (crit →
Melee attack#Critical hit), renaming redirects (猫汰つな → her agency's page),
disambiguation and tutorial pages. Only the model's canonical `lookup` name is
queried — the spoken form ツナ is also tuna — and Wikipedia only for people,
places, groups, works and organisations (the item タバコ became 菸草, the plant).

**Diarization is sherpa-onnx on the CPU** (`pipeline/diarize.py`), four measured
choices in it. `window_shift_ratio` is 0.5, not the example's 0.1: 4.5× faster
and closer to reference labels, because the fine grid invented speakers. CAM++
(zh/en) beat ERes2NetV2, TitaNet and WeSpeaker (which merged everyone into one
voice). Threshold 0.9 plus dropping clusters under 5 s / 3 % of speech gave the
right count on two- and three-person clips; without the drop, laughter and game
audio became four extra "speakers". It runs *after* Whisper — concurrently, the
two fought over the CPU and the pair was slower than in sequence. The same holds
for the gap-fill retime (2026-11-06): alongside diarization its decode went
56 → 102 s, and the pair saved 5 s of 107.

**`diarize._preload_onnxruntime` must run before sherpa-onnx loads.** The wheel
ships no `onnxruntime.dll`, so Windows picks System32's 1.17 copy (Windows ML)
and sherpa fails with "API version [28] is not available". `import onnxruntime`
alone does not load the DLL; `ctypes.WinDLL` on the pip package's copy does.

**Models download from Hugging Face, not GitHub releases** — ~7 MB/s against
~35 KB/s for the same files.

**Diarization runs only for Japanese, Chinese and Korean**
(`diarization.languages`, 2026-11-24). English has punctuation to cut on, and
there a change of voice only cut phrases apart: on `fhpAolluo9g` it moved 9 of
434 boundaries, every one wrong (Me / too, on the / curve), and cost 39 of
182 s; on `w_SWVBwcpdE` it made 520 lines out of 492, nearly all of them
severed (I'm going to / be honest, Three, two, one, / go!). English cues
therefore carry no speaker and never show the dialogue row. Cached English
transcripts keep their old boundaries; the fingerprint was not bumped, so
Japanese caches survive.

**A speaker change is a strong sentence boundary, not a forced one.** Turn
edges are only word-accurate, so forcing the cut stranded single words; the
"unfinished sentence" penalties are skipped across a change of voice. In
Japanese the edge usually lands mid-word (わかん|ない), where no cut is
allowed, so `sentences._voice_changes` moves it to the nearest breakable gap
within 0.6 s. Before that move, diarization barely changed Japanese
segmentation at all. Speakers are never displayed: the numbers only mark
boundaries (and keep `shape` from merging two voices).

**Whisper's spaces in Japanese are sentence boundaries** (`sentences._cjk_space`).
In fast cross-talk it writes "繋いで遊ぶ 初めて話してる 話したことないよ" with
no punctuation and word timings a uniform 0.1 s apart, so the space is the only
signal. Treated as "inside a word", it produced 4-voice run-ons; on `VlaTbwhSSqk`
honouring it (plus the voice move) took 72 lines to 91. An unpunctuated
segment end is weaker on purpose: at full strength it split 先輩が | ちょっと先に
| 火つけられます; it now cuts unless the line ends on a particle.
Cluster threshold was re-measured on the same clip (0.9 / 0.7 / 0.5): lower
values split one voice into several but moved only 2–4 of ~90 boundaries, so
0.9 stays.

**Demucs vocal isolation was measured and not adopted** (2026-09-28). The hope
was that Silero would hear shouting once the game audio was gone. It did not:
on `v-V9NpCvPDk` the VAD found 1144 s of speech on vocals vs 1143 s raw, and
still nothing in 415–453 s, where Whisper on the bare clip hears clear lines.
Whisper's output shrank (478 → 398 fragments), and on the human-captioned
`0RcKbPmnvRU` recall fell 84.1 % → 73.8 %. Separation itself is cheap (26 s for
27 min). Note `vocals.py` imports `demucs.api`, which PyPI's demucs 4.0.1 does
not ship, so `vocals.enabled` has only ever fallen back to the raw mix.

**OpenMOSS (MOSS-Transcribe-Diarize) was measured and not adopted.** On a 196 s
clip it took 130.7 s (Whisper 4.1 s); on a 452 s three-speaker clip, 544 s —
slower than real time — on Windows transformers, plus a 3 GB PyTorch dependency.
Against human captions its timing was the best measured (median error 0.68 s vs
0.83 s) but its recall was no better than Whisper's (8 vs 7 missing lines of 48).
It does label speakers. Revisit only with a fast runtime (vLLM under WSL2).


## Cache contract

Two fingerprints in `config.py` decide what a change retires. Transcription costs
minutes of GPU time and translation costs more, so they retire independently —
swapping the LLM must not re-run Whisper. `tests/test_fingerprints.py` pins this.

- `asr_fingerprint` covers everything shaping the stored sentences: the Whisper
  model, the forced language, batching and the prompt, vocal isolation,
  diarization, the caption source and the languages taken from auto-captions, the sentence-building thresholds, and
  `INGEST_VERSION`.
- `translation_fingerprint` covers the LLM, prompt version, style, target
  language, whether the summary pass ran, and the wiki lookup.

**Bump `INGEST_VERSION` when ingestion changes in a way settings do not
capture** — a caption parser fix, a change to hallucination filtering. Without
the bump the pipeline silently serves stale rows and the fix looks ignored. This
has already burned two debugging sessions.

**Bump `TERMS_VERSION` when a wiki acceptance rule changes.** It keys the
cross-video lookup cache, the per-video context and the translations built on it;
without it a fixed rule keeps serving the answer cached under the old one.

## Verifying a change

**Python edits need a backend restart.** The running server holds the old code in
memory; the CLI picks up edits immediately because each run is a fresh process.
This is the usual reason a fix "did not work" in the browser.

```powershell
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like '*youtube_dualsub.main*' } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
uv run python -m youtube_dualsub.main
```

`start.cmd` does exactly this kill-then-start on every launch, so a double-click
is also the shortest way to pick up a Python edit.

**Extension edits need both a reload and a page refresh.** The old content script
keeps running in open tabs until the page reloads, so stale errors keep appearing
from code that no longer exists.

**Subtitle rendering can only be confirmed on a visible tab.** Timing is driven by
`requestAnimationFrame`, which does not fire in a background tab — automation
sees `visibilityState: "hidden"`, zero frames, and an empty overlay while the code
is perfectly fine. Verify the backend by reading what the WebSocket sends; ask a
human to look at the screen for the rest. A client that sends no
`{"position": …}` is a viewer sitting at 0 s, and gets the start translated first.

**ASR changes are scored with `dualsub-eval`** (`youtube_dualsub/asr_eval.py`,
set in `eval/asr_set.json`). Run it before and after, with `--compare`. Its
references are human captions vetted against YouTube's auto-captions: many
"human" tracks are highlight cards (coverage 0.27–0.71) or uploaded copies of
the auto track (0.94–1.00), and either would quietly corrupt the score — the
copy would credit gap-fill for agreeing with itself. Absolute CER/WER is
inflated by caption style (dropped fillers on `w_SWVBwcpdE`: "oh" ×53 inserted;
on `SVihhbs64aU` most of the WER is Whisper dropping overlapped shouting), so
read differences between runs, not the level. Only the timing of lines whose
first four letters open a transcript line is scored. Before this set, every
ASR measurement here rested on `0RcKbPmnvRU` (48 lines).

`dualsub-eval` scores Whisper's transcript, so it turns `audio.auto_caption_languages` off;
`--set audio.auto_caption_languages=["en"]` scores what the app uses.

**Measure on real output before concluding.** Every wrong diagnosis in this
project's history came from reasoning about the code instead of instrumenting it,
and three of them were measurements of a limit the debugging had itself
introduced. Print the raw value.

## Conventions

- Python: `uv run` for everything; tests are `uv run --extra dev pytest`.
- The extension is plain JavaScript with no build step, so subtitle styling stays
  a save-and-reload loop.
- Anything touching how audio is obtained belongs behind
  `pipeline.audio.get_audio`. YouTube is actively breaking that path, and the
  planned replacement swaps one function body.
