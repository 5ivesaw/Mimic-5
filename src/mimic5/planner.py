"""Unit-selection planner: chooses which clips say your sentence.

Given tokenised input ``w[0..N)``, we build a small lattice of candidate spans
``(i, j, clip)`` for every word and every phrase up to ``max_span`` words, and
find the lowest-cost path from ``0`` to ``N`` (Viterbi).

Combines:
* **Archive A**: Exact-match priority, strict single-speaker Mimic mode, acoustic-bucket
  candidate pruning (`_prune`), `phonetic_fallback` + `closest_recorded_sound()`, and
  `Plan.approximated` reporting.
* **Archive B**: 7-dimensional acoustic & prosodic join cost (natural adjacency,
  same-utterance continuity, speaker consistency, F0 pitch jump, spectral centroid,
  spectral flatness, RMS loudness, speaking rate, and seam boundary cleanliness)
  plus subword/syllable reconstruction metadata (`sub_range`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from mimic5.config import PlannerCfg
from mimic5.lexicon import Lexicon, tokenize
from mimic5.store import ClipRow, ClipStore

MODES = ("natural", "mimic", "chaos", "low", "high", "random")
_EXACTISH = {"exact", "expand", "contract", "homophone"}
INF = float("inf")


@dataclass
class PlanItem:
    i: int
    j: int
    wanted: str
    clip: ClipRow | None  # None = skipped (the word is not in the bank)
    used: str
    kind: str  # exact | expand | homophone | stem | synonym | semantic | subword | syllable | phonetic-approx | skipped
    sim: float = 1.0
    cost: float = 0.0
    sub_range: tuple[float, float] | None = None  # optional fractional slice (frac_start, frac_end) for subword recovery

    @property
    def requested(self) -> str:
        return self.wanted

    @property
    def similarity(self) -> float:
        return self.sim


@dataclass
class Plan:
    words: list[str]
    items: list[PlanItem] = field(default_factory=list)
    cost: float = 0.0
    mode: str = "natural"
    target_speaker: int = 0

    @property
    def clips(self) -> list[PlanItem]:
        return [it for it in self.items if it.clip is not None]

    @property
    def missing(self) -> list[str]:
        return [it.wanted for it in self.items if it.clip is None]

    @property
    def coverage(self) -> float:
        """Share of requested words covered by the exact words (or a contraction / homophone of them)."""
        n = len(self.words)
        if not n:
            return 1.0
        return sum(it.j - it.i for it in self.items if it.clip is not None and it.kind in _EXACTISH) / n

    @property
    def approximated(self) -> list[tuple[str, str]]:
        return [
            (it.wanted, it.used)
            for it in self.items
            if it.clip is not None and it.kind in ("phonetic-approx", "subword", "syllable")
        ]

    @property
    def usable(self) -> float:
        n = len(self.words)
        return sum(it.j - it.i for it in self.items if it.clip is not None) / n if n else 1.0

    def describe(self, speaker_names: dict[int, str] | None = None) -> str:
        parts = []
        for it in self.items:
            if it.clip is None:
                parts.append(f"[skip {it.wanted}]")
                continue
            who = (speaker_names or {}).get(it.clip.speaker, f"#{it.clip.speaker}")
            if it.kind == "subword":
                tag = f"{it.wanted}~slice({it.used})"
            elif it.kind in {"exact", "syllable"}:
                tag = it.used
            else:
                tag = f"{it.wanted}~{it.used}"
            parts.append(f'"{tag}"({who})')
        return " + ".join(parts)


@dataclass(slots=True)
class _Cand:
    i: int
    j: int
    row: ClipRow | None
    used: str
    kind: str
    sim: float
    tc: float = 0.0
    sub_range: tuple[float, float] | None = None


class Planner:
    def __init__(self, store: ClipStore, cfg: PlannerCfg, lexicon: Lexicon | None = None):
        self.store = store
        self.cfg = cfg
        self.lex = lexicon or Lexicon()
        self.rng = np.random.default_rng(cfg.seed or None)
        self._uni_ver: object = None
        self._uni: set[str] = set()
        self._voice_vocab_cache: dict[int, tuple[tuple[int, int], set[str]]] = {}

    # ------------------------------------------------------------------ public
    def plan(self, text: str | list[str], mode: str | None = None, speaker: str | int | None = None) -> Plan:
        cfg = self.cfg
        toks = tokenize(text) if isinstance(text, str) else [t for t in text if t]
        toks = toks[:60]
        mode = (mode or cfg.mode or "natural").lower()
        if mode not in MODES:
            mode = "natural"
        target = self._target_speaker(mode, speaker if speaker not in (None, "") else cfg.speaker)
        strict_voice = bool(mode == "mimic" and target and cfg.mimic_strict)

        # Pre-expand any single unknown word that can be decomposed into 2 known recorded syllables/sub-words
        syllable_origins: dict[int, str] = {}
        if cfg.phonetic_fallback and toks:
            vocab = self._speaker_unigrams(target) if strict_voice else self._unigrams()
            expanded: list[str] = []
            for w in toks:
                if w not in vocab and not self.store.has(w):
                    splits = self.lex.syllable_decomposition(w, vocab)
                    if splits:
                        for p_w in splits[0][0]:
                            if len(expanded) < 60:
                                syllable_origins[len(expanded)] = w
                                expanded.append(p_w)
                        continue
                if len(expanded) < 60:
                    expanded.append(w)
            toks = expanded[:60]

        plan = Plan(toks, [], 0.0, mode, target)
        if not toks:
            return plan
        n = len(toks)
        nodes: list[_Cand] = []
        by_end: dict[int, list[int]] = {}
        for i in range(n):
            for j in range(i + 1, min(n, i + cfg.max_span) + 1):
                cands = self._candidates(toks, i, j, mode, target)
                for c in cands:
                    c.tc = self._target_cost(c, mode, target)
                cands.sort(key=lambda c: c.tc)
                for c in self._prune(cands, mode):
                    by_end.setdefault(j, []).append(len(nodes))
                    nodes.append(c)
            # a word may always be skipped, at a price
            skip = _Cand(i, i + 1, None, toks[i], "skipped", 0.0, 9.0 if cfg.skip_missing else 60.0)
            by_end.setdefault(i + 1, []).append(len(nodes))
            nodes.append(skip)

        order = sorted(range(len(nodes)), key=lambda k: nodes[k].i)
        cost = [INF] * len(nodes)
        back = [-1] * len(nodes)
        for k in order:
            c = nodes[k]
            if c.i == 0:
                cost[k] = c.tc
                continue
            best, bp = INF, -1
            for p in by_end.get(c.i, ()):
                if cost[p] == INF:
                    continue
                v = cost[p] + self._join(nodes[p], c, mode)
                if v < best:
                    best, bp = v, p
            if bp >= 0:
                cost[k] = best + c.tc
                back[k] = bp
        finals = by_end.get(n, [])
        if not finals:
            return plan
        k = min(finals, key=lambda q: cost[q])
        plan.cost = cost[k]
        seq: list[_Cand] = []
        while k >= 0:
            seq.append(nodes[k])
            k = back[k]
        seq.reverse()
        for c in seq:
            kind = c.kind
            if c.i in syllable_origins and c.j == c.i + 1 and kind == "exact":
                kind = "syllable"
            plan.items.append(
                PlanItem(c.i, c.j, " ".join(toks[c.i : c.j]), c.row, c.used, kind, c.sim, c.tc, c.sub_range)
            )
        return plan

    # ------------------------------------------------------------------ candidates
    def _unigrams(self) -> set[str]:
        if self._uni_ver != self.store.version:
            self._uni = self.store.unigrams()
            self._uni_ver = self.store.version
        return self._uni

    def _speaker_unigrams(self, voice: int) -> set[str]:
        ver_key = (self.store.version, len(self.store.rows))
        cached = self._voice_vocab_cache.get(voice)
        if cached and cached[0] == ver_key:
            return cached[1]
        words = {r.text for r in self.store.rows.values() if r.speaker == voice and " " not in r.text}
        self._voice_vocab_cache[voice] = (ver_key, words)
        return words

    def _candidates(self, toks: list[str], i: int, j: int, mode: str, target: int) -> list[_Cand]:
        text = " ".join(toks[i:j])
        strict_voice = bool(mode == "mimic" and target and self.cfg.mimic_strict)
        out = [
            _Cand(i, j, r, text, "exact", 1.0)
            for r in self.store.lookup(text)
            if not strict_voice or r.speaker == target
        ]
        if self.cfg.substitute:
            for alt, sim, kind in self.lex.alternatives(text):
                if sim >= self.cfg.min_similarity:
                    out.extend(
                        _Cand(i, j, r, alt, kind, sim)
                        for r in self.store.lookup(alt)
                        if not strict_voice or r.speaker == target
                    )
            if not out and j - i == 1:
                for alt, sim, kind in self.lex.neighbors(
                    text, self._unigrams(), self.store.version, 4, self.cfg.min_similarity
                ):
                    out.extend(
                        _Cand(i, j, r, alt, kind, sim)
                        for r in self.store.lookup(alt)
                        if not strict_voice or r.speaker == target
                    )
        if getattr(self.cfg, "phonetic_fallback", True) and j - i == 1:
            available_exact = any((not strict_voice or c.row.speaker == target) for c in out if c.row)
            if not available_exact:
                for alt, sim, kind in self.lex.exact_equivalents(text):
                    for row in self.store.lookup(alt):
                        if not strict_voice or row.speaker == target:
                            out.append(_Cand(i, j, row, alt, kind, sim))
                if not any((not strict_voice or c.row.speaker == target) for c in out if c.row):
                    vocab = self._speaker_unigrams(target) if strict_voice else self._unigrams()
                    for src_word, sim, sub_rng in self.lex.subword_sources(text, vocab):
                        for row in self.store.lookup(src_word):
                            if not strict_voice or row.speaker == target:
                                out.append(_Cand(i, j, row, src_word, "subword", sim, 0.0, sub_rng))
                    for alt, sim, kind in self.lex.closest_recorded_sound(
                        text,
                        vocab,
                        version=(self.store.version, len(self.store.rows), target if strict_voice else 0),
                    ):
                        for row in self.store.lookup(alt):
                            if not strict_voice or row.speaker == target:
                                out.append(_Cand(i, j, row, alt, kind, sim))
        return out

    def _prune(self, cands: list[_Cand], mode: str) -> list[_Cand]:
        k = max(1, self.cfg.candidates_per_span)
        if len(cands) <= k:
            return cands
        keep = list(cands[: max(1, k // 3)])
        seen = {id(x) for x in keep}
        bins = {
            (
                x.row.speaker,
                round((x.row.f0 or 160.0) / 25.0),
                round((x.row.centroid or 1200.0) / 350.0),
                round((x.row.rms_db or -22.0) / 5.0),
            )
            for x in keep
            if x.row
        }
        for x in cands:
            if len(keep) >= k:
                break
            if not x.row or id(x) in seen:
                continue
            bucket = (
                x.row.speaker,
                round((x.row.f0 or 160.0) / 25.0),
                round((x.row.centroid or 1200.0) / 350.0),
                round((x.row.rms_db or -22.0) / 5.0),
            )
            if bucket not in bins:
                keep.append(x)
                seen.add(id(x))
                bins.add(bucket)
        for x in cands:
            if len(keep) >= k:
                break
            if id(x) not in seen:
                keep.append(x)
                seen.add(id(x))
        if mode == "chaos":  # make sure other voices stay available
            seen_spk = {c.row.speaker for c in keep if c.row}
            for c in cands[k:]:
                if c.row and c.row.speaker not in seen_spk:
                    keep.append(c)
                    seen_spk.add(c.row.speaker)
        return keep

    def _target_speaker(self, mode: str, requested: str | int) -> int:
        if mode != "mimic":
            return 0
        if requested not in ("", None):
            s = self.store.book.find(str(requested))
            if s:
                return s.id
            if isinstance(requested, int) or str(requested).isdigit():
                return int(requested)
        sid = self.store.last_speaker(getattr(self.cfg, "recent_window_s", 12.0))
        if sid:
            return sid
        counts = self.store.clip_counts_by_speaker()
        return max(counts, key=counts.get) if counts else 0

    # ------------------------------------------------------------------ costs
    def _target_cost(self, c: _Cand, mode: str, target: int) -> float:
        r = c.row
        if r is None:
            return c.tc
        cost = (1.0 - c.sim) * 6.0 + (1.0 - r.quality) * 1.5
        if c.kind == "subword":
            cost += 3.8
        elif c.kind == "phonetic-approx":
            cost += 5.0
        if r.priority == 0:
            cost += 0.8
        if r.forced:
            cost += 1.2
        if c.sim >= 0.9 and c.j - c.i > 1:
            cost -= 0.5 * (c.j - c.i - 1)
        cfg = self.cfg
        if mode == "mimic" and target and r.speaker != target:
            cost += 60.0 if cfg.mimic_strict else 3.2
        elif mode == "low":
            cost += 2.5 * float(np.clip((r.f0 - getattr(cfg, "low_hz", 125.0)) / 80.0, 0, 1)) if r.f0 > 0 else 1.0
        elif mode == "high":
            cost += 2.5 * float(np.clip((getattr(cfg, "high_hz", 235.0) - r.f0) / 80.0, 0, 1)) if r.f0 > 0 else 1.0
        elif mode == "random":
            cost += float(np.clip(self.rng.normal(0.0, 1.2), -1.5, 3.0))
        else:
            cost += float(self.rng.uniform(0.0, 0.06))
        return cost

    def _join(self, a: _Cand, b: _Cand, mode: str) -> float:
        """Acoustic & prosodic transition cost between adjacent clips ``a`` and ``b``."""
        ra, rb = a.row, b.row
        if ra is None or rb is None:
            return 0.3
        natural = ra.utt_id == rb.utt_id and ra.w1 == rb.w0 and a.sub_range is None and b.sub_range is None
        if natural:
            return 0.05

        base = 0.8
        if ra.utt_id == rb.utt_id:
            base -= 0.22
        change = ra.speaker != rb.speaker
        if mode == "natural":
            base += 0.5 if change else 0.0
        elif mode == "chaos":
            base += -0.7 if change else 1.4
        elif mode in ("low", "high", "random"):
            base += 0.25 if change else 0.0
        elif mode == "mimic":
            base += 1.8 if change else 0.0

        if mode != "chaos":
            # 1. Pitch (F0) contour continuity in semitones
            if ra.f0 > 0 and rb.f0 > 0:
                base += min(1.3, 0.11 * abs(12.0 * math.log2(max(ra.f0, 40.0) / max(rb.f0, 40.0))))
            # 2. Spectral centroid & flatness (timbre / brightness) compatibility
            if ra.centroid > 100 and rb.centroid > 100:
                base += min(0.85, 0.8 * abs(math.log(ra.centroid / rb.centroid)))
            base += min(0.45, 1.5 * abs(ra.flat - rb.flat))
            # 3. Loudness (RMS dB) continuity
            base += min(0.60, 0.025 * abs(ra.rms_db - rb.rms_db))
            # 4. Speaking-rate compatibility
            dur_a = (ra.seconds * (a.sub_range[1] - a.sub_range[0]) if a.sub_range else ra.seconds) / max(1, ra.n_words)
            dur_b = (rb.seconds * (b.sub_range[1] - b.sub_range[0]) if b.sub_range else rb.seconds) / max(1, rb.n_words)
            base += min(0.55, 0.35 * abs(math.log2(max(dur_b, 0.06) / max(dur_a, 0.06))))
            # 5. Seam cleanliness at the boundary
            base += 0.35 * (2.0 - min(1.0, ra.right_clean) - min(1.0, rb.left_clean))
        return base
