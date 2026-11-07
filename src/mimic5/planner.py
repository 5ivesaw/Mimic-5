"""Unit selection: which clips say this sentence, and in what voice?

The classic concatenative-synthesis recipe, with a twist: the "voice database" is
whatever the lobby happened to say in the last few minutes.

For every span of 1..``max_span`` words we collect candidate clips:

* the exact text                                 (a locked phrase beats five single words)
* contractions, homophones, synonyms             (``im`` <-> ``i am``, ``two`` -> ``too``)
* inflections / sounds-alike / embedding neighbours that exist in the bank

then run a Viterbi pass over the lattice minimising

    target cost  (how wrong is this clip for these words, and how good is the recording)
  + join cost    (voice change, pitch jump, ... - but *consecutive words from the same
                  original utterance join for free*, because they were already glued)
  + mode cost    (mimic one person / low voice / high voice / chaos / random)

A word with no usable clip is skipped (and reported), never faked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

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
    clip: ClipRow | None
    used: str
    kind: str
    sim: float
    cost: float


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
            tag = it.used if it.kind in {"exact"} else f"{it.wanted}~{it.used}"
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


class Planner:
    def __init__(self, store: ClipStore, cfg: PlannerCfg, lexicon: Lexicon | None = None):
        self.store = store
        self.cfg = cfg
        self.lex = lexicon or Lexicon()
        self.rng = np.random.default_rng(cfg.seed or None)
        self._uni_ver: object = None
        self._uni: set[str] = set()

    # ------------------------------------------------------------------ public
    def plan(self, text: str | list[str], mode: str | None = None, speaker: str | int | None = None) -> Plan:
        cfg = self.cfg
        toks = tokenize(text) if isinstance(text, str) else [t for t in text if t]
        toks = toks[:60]
        mode = (mode or cfg.mode or "natural").lower()
        if mode not in MODES:
            mode = "natural"
        target = self._target_speaker(mode, speaker if speaker not in (None, "") else cfg.speaker)
        plan = Plan(toks, [], 0.0, mode, target)
        if not toks:
            return plan
        n = len(toks)
        nodes: list[_Cand] = []
        by_end: dict[int, list[int]] = {}
        for i in range(n):
            for j in range(i + 1, min(n, i + cfg.max_span) + 1):
                cands = self._candidates(toks, i, j)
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
            plan.items.append(PlanItem(c.i, c.j, " ".join(toks[c.i : c.j]), c.row, c.used, c.kind, c.sim, c.tc))
        return plan

    # ------------------------------------------------------------------ candidates
    def _unigrams(self) -> set[str]:
        if self._uni_ver != self.store.version:
            self._uni = self.store.unigrams()
            self._uni_ver = self.store.version
        return self._uni

    def _candidates(self, toks: list[str], i: int, j: int) -> list[_Cand]:
        text = " ".join(toks[i:j])
        out = [_Cand(i, j, r, text, "exact", 1.0) for r in self.store.lookup(text)]
        if not self.cfg.substitute:
            return out
        min_sim = self.cfg.min_similarity
        for alt, sim, kind in self.lex.alternatives(text):
            if sim >= min_sim:
                out.extend(_Cand(i, j, r, alt, kind, sim) for r in self.store.lookup(alt))
        if not out and j - i == 1:
            for alt, sim, kind in self.lex.neighbors(text, self._unigrams(), self.store.version, 4, min_sim):
                out.extend(_Cand(i, j, r, alt, kind, sim) for r in self.store.lookup(alt))
        return out

    def _prune(self, cands: list[_Cand], mode: str) -> list[_Cand]:
        k = self.cfg.candidates_per_span
        keep = cands[:k]
        if mode == "chaos":  # make sure other voices stay available
            seen = {c.row.speaker for c in keep if c.row}
            for c in cands[k:]:
                if c.row and c.row.speaker not in seen:
                    keep.append(c)
                    seen.add(c.row.speaker)
        return keep

    def _target_speaker(self, mode: str, requested: str | int) -> int:
        if mode != "mimic":
            return 0
        if requested not in ("", None):
            s = self.store.book.find(requested)
            if s:
                return s.id
        sid = self.store.last_speaker(self.cfg.recent_window_s)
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
            cost += 2.5 * float(np.clip((r.f0 - cfg.low_hz) / 80.0, 0, 1)) if r.f0 > 0 else 1.0
        elif mode == "high":
            cost += 2.5 * float(np.clip((cfg.high_hz - r.f0) / 80.0, 0, 1)) if r.f0 > 0 else 1.0
        elif mode == "random":
            cost += float(np.clip(self.rng.normal(0.0, 1.2), -1.5, 3.0))
        else:
            cost += float(self.rng.uniform(0.0, 0.06))  # tiny variety between equally good variants
        return cost

    def _join(self, a: _Cand, b: _Cand, mode: str) -> float:
        ra, rb = a.row, b.row
        if ra is None or rb is None:
            return 0.3
        natural = ra.utt_id == rb.utt_id and ra.w1 == rb.w0
        base = 0.05 if natural else 0.8
        if natural:
            return base
        change = ra.speaker != rb.speaker
        if mode == "natural":
            base += 0.5 if change else 0.0
        elif mode == "chaos":
            base += -0.7 if change else 1.4
        elif mode in ("low", "high", "random"):
            base += 0.25 if change else 0.0
        if mode != "chaos" and ra.f0 > 0 and rb.f0 > 0:
            base += min(1.2, 0.08 * abs(12.0 * math.log2(ra.f0 / rb.f0)))
        return base
