# How Mimic-5 works

This page is the long version of the README's pipeline. Every number below is a default you can change in `config.toml`
(`mimic5 config show` prints them all with comments).

```text
capture ─► VAD ─► ASR (words + times) ─► Chain-Lock Slicer ─► clip bank ─┐
                                                                          ├─► planner ─► stitcher ─► virtual mic
                              your text / push-to-talk ─► lexicon ────────┘
              ▲                                                                              │
              └──────────────────── listening is muted while we speak ◄──────────────────────┘
```

## 1. Capture and voice detection (`vad.py`)

* Audio is mono float32 at 16 kHz, in 20 ms blocks (`audio.block_ms`).
* The gate looks at energy in the **speech band (300-3400 Hz)**, in dB, against a *tracked noise floor*
  (`vad.margin_db = 11` above the floor, never below `vad.abs_min_db = -55`).
* An utterance starts after `onset_ms = 60` of speech, ends after `hang_ms = 420` of silence, and keeps `preroll_ms = 160`
  before the onset so soft starts are not clipped. Utterances shorter than `min_speech_ms = 220` are dropped.
* Anyone who talks without a breath for more than `max_utt_s = 14` is split at the quietest moment, not at an arbitrary sample.

## 2. Recognition (`asr.py`)

* **Vosk** (small English model, ~40 MB, CPU, offline) returns every word with `start`, `end` and `conf`.
  Words below `asr.min_word_conf = 0.45` are not stored.
* A queue of 12 utterances feeds the recogniser on its own thread. When recognition falls behind, the **oldest** waiting utterances are
  dropped on purpose; **learning never delays speaking**.
* With the optional speaker model (`mimic5 models fetch spk`) Vosk also returns an x-vector per utterance.
  Without it, `speakers.py` builds a fingerprint from pitch (YIN) and MFCC statistics and clusters it online
  (`speakers.threshold`, at most `speakers.max_speakers = 24` voices).
* No model installed? Mimic-5 still starts, can still speak from an existing bank, and the app tells you so.

## 3. The Chain-Lock Slicer (`slicer.py`)

Recognisers give word boundaries, but *physical* word boundaries are fuzzy: in connected speech the end of one word is
acoustically part of the next. Cutting there makes clicks and "robot stutter". The slicer therefore **measures** every boundary.

For each pair of neighbouring words it:

1. **Refines the seam** to the minimum of the RMS envelope within ±`refine_ms = 40` of the recogniser's boundary.
2. Computes **depth** (0..1: how far the envelope drops relative to the quieter neighbouring word and the noise floor) and
   **pause_ms** (how long the near-silence lasts).
3. Calls the seam **clean** if `pause_ms ≥ min_gap_ms (25)` **and** `depth ≤ gap_depth (0.55)`, *or* `depth ≤ dip_ratio (0.25)`
   (a stop closure such as *p, t, k* has no pause but a deep dip). Everything else is **bleeding**.
4. Cuts are clamped to the recogniser's own word bounds, because soft consonants (*th, f, h*) have almost no energy and look like silence.

Bleeding words are **fused into a locked phrase** (at most `max_chain = 4` words; a longer run is split at its least-bad seam).
Locked phrases are stored as one clip and reused whole. With `slicer.forced_cuts = true` each word of a locked phrase is also cut
out on its own as a lower-priority fallback (its quality is multiplied by 0.75), so a lonely "wanna" can still be used when the phrase is not wanted.

Clip quality (0..1) is `0.35·edge cleanliness + 0.20·level + 0.20·tonality + 0.15·recogniser confidence + 0.10·duration plausibility`.
Clips that are too short/long (`min_clip_ms 70`, `max_clip_ms 2200`), too quiet (`min_clip_db -52`) or too noisy
(spectral flatness above `max_flatness 0.55`) are rejected.

`mimic5 inspect some.wav` prints every seam with its depth, pause and verdict, which is the fastest way to see what the slicer thinks of a recording.

## 4. The clip bank (`store.py`, `codec.py`)

* **Audio log:** append-only segment files of 4 MiB each. Clips are G.711 **µ-law** by default at 12 kHz (`storage.format = mulaw12k`):
  about 4× smaller than 16-bit PCM and deliberately a little crunchy. Other formats: `pcm16k`, `mulaw16k`, `mulaw8k`.
* **Index:** SQLite in WAL mode (text, word span, utterance id, speaker, pitch, level, edge cleanliness, quality, uses, pinned, timestamps).
* **Variants:** up to `slots_per_text = 5` clips per word or phrase. A new clip replaces the weakest variant only if it is better;
  a variant from a voice that is not yet represented gets a small bonus (`+0.12`), pinned clips `+0.3`, starter-pack clips `−1.0`.
* **Eviction:** when audio on disk exceeds `storage.cap_mb`, the lowest-*value* unpinned clips are removed first
  (`value = (0.5 + quality) · (1 + 0.3·ln(1 + uses)) · (0.4 + rarity) · recency`), then sparse segments are compacted.
  `retention_days > 0` additionally expires old unpinned clips.
* **Crash safety:** index rows whose bytes are missing from the log are dropped at startup; the utterance counter is recovered from the data.
* The default 200 MB holds hours of speech: 27 s of clips measured about 0.3 MB.

## 5. Planning (`lexicon.py`, `planner.py`)

1. **Normalise** the text: lower-case, numbers to words ("42" → "forty two"), symbols to words, contractions in both directions.
2. For every position, build the **candidate spans** (up to `max_span = 5` words, `candidates_per_span = 6` clips each). For a word the bank has never
   heard, the **lexicon** proposes stand-ins in order of preference: contraction forms, homophones, inflections, synonyms,
   *sounds-alike* (a consonant-skeleton match) and, with the optional `semantic` model, nearest neighbours in embedding space
   (above `min_similarity = 0.62`). If nothing works the word is skipped (`skip_missing`), at a high cost (9.0) so it is a last resort.
3. **Viterbi search** over the lattice. The path cost is the sum of
   * *target cost*: `(1 − similarity)·6` for stand-ins, `(1 − quality)·1.5`, a small penalty for starter-pack clips (+0.8) and for forced single-word cuts out of
     a locked phrase (+1.2), and a bonus for covering several words with one clip;
   * *join cost*: clip A followed by clip B is nearly **free (0.05)** when they were neighbours in the same original utterance
     (same `utt_id`, `A.w1 == B.w0`); any other join costs 0.8, plus a penalty for a pitch jump (0.08 per semitone, capped at 1.2);
   * *mode cost*: `natural` adds 0.5 for changing voice, `chaos` rewards changing voice (and punishes staying), `mimic` penalises other speakers
     (3.2 per clip, or 60 with `mimic_strict`), `low` / `high` penalise pitch away from the preferred end (`low_hz 135`, `high_hz 175`), and `random` adds seeded noise.
4. In `mimic` mode with no explicit speaker, the target is whoever spoke within the last `recent_window_s = 20` seconds.

Because replaying neighbours is free, a recorded phrase that matches your text is reproduced exactly as it was said, and the search only pays for the seams it must create.

## 6. Stitching (`synth.py`)

* Each clip is decoded, resampled to the output rate (48 kHz) and **level-matched** to `target_dbfs = -20` (gain clamped to +12 / −14 dB).
* **Natural neighbours** are butted together exactly as spoken, with their original pause (at most `natural_gap_max_ms = 220`).
* **Other joins** get 4 ms fades. Clean edges are separated by `gap_ms = 28`; ragged edges are crossfaded for `crossfade_ms = 8`.
* A 12 ms lead and 40 ms tail avoid clicks in the device; the result is peak-limited to 0.95.
* If nothing could be placed the renderer returns *no audio at all*, and the engine reports "nothing to say yet" instead of playing a silent file.

## 7. Playback and half-duplex (`engine.py`, `audio.py`)

* Playback runs on its own thread. While it plays, `_mute_until` makes the capture thread discard blocks; after playback there is a
  `cooldown_ms = 120` tail so room echo is not learned. Mimic-5 **never records its own voice**.
* On Linux the output is a PulseAudio null sink; a remapped source on top of it appears as the "Mimic-5 Microphone" input device.
  On Windows the output is the VB-CABLE playback device.
* Threads: capture, learn (ASR + slicer + store), playback, puppet (push-to-talk), janitor (flush, eviction, expiry).
* **Push-to-talk puppet mode:** hold the key, speak into your real microphone, release; the recogniser transcribes what you said and the
  planner re-speaks it in the active voice mode.

## 8. Latency

The "typing → voice" path is: keystroke → normalise → Viterbi → render → hand buffer to the audio device.
In the synthetic self-test, plan + render takes **5-10 ms for a sentence** on a small CI-class machine. The audio device adds its own buffer
(the output block is 40 ms), so expect well under a quarter of a second from Enter to first sound; the self-test budget is 250 ms on a slow laptop.
Recognition is the expensive part, and it runs in the background, never on this path.

## 9. Language support

Nothing is hard-coded to English except the lexicon's word lists (contractions, homophones, synonyms) and the starter words.
Another language works with a Vosk model for it: `mimic5 models fetch --url <model.zip> --as de`, then `asr.model = "de"`.
The planner then simply gets fewer stand-ins to try. The slicer and store are language-agnostic.
