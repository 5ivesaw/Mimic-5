"""The text & phonetic side of Mimic-5: tokenising, canonical word forms, and multi-tier fallback.

When the lobby never said the exact word you typed, the planner asks this module for
real recorded stand-ins, strictly ordered by phonetic/acoustic fidelity:

1. Exact recorded word / locked multi-word phrase
2. Contractions & homophones (``im`` <-> ``i am``, ``two`` -> ``too``, ``there`` <-> ``their``)
3. Recoverable subword segment from a longer recorded word (``playing`` -> ``play``, ``outside`` -> ``out``)
4. Syllable-based compound reconstruction from recorded words (``outpost`` -> ``out`` + ``post``)
5. Inflections & phoneme-sequence / consonant-skeleton approximations (``closest_recorded_sound``)
6. Optional synonyms / static embeddings (only when semantic ``substitute=True`` is explicitly enabled)
"""

from __future__ import annotations

from collections.abc import Iterable
from difflib import SequenceMatcher
from functools import lru_cache
import re
from typing import Protocol

import numpy as np

# --------------------------------------------------------------------------- tokenising


def canon(word: str) -> str:
    """Canonical key for one word: lower-case, letters/digits only, apostrophes removed (``I'm`` -> ``im``)."""
    w = word.lower().replace("’", "'")
    return re.sub(r"[^a-z0-9]", "", w)


_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_to_words(n: int) -> list[str]:
    if n < 0:
        return ["minus", *number_to_words(-n)]
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        return [_TENS[n // 10], *([_ONES[n % 10]] if n % 10 else [])]
    if n < 1000:
        return [_ONES[n // 100], "hundred", *(number_to_words(n % 100) if n % 100 else [])]
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= size:
            return [*number_to_words(n // size), name, *(number_to_words(n % size) if n % size else [])]
    return []  # pragma: no cover


_TOKEN_RE = re.compile(r"\d+|[a-z]+(?:'[a-z]+)*")
_SYMBOLS = {"&": " and ", "+": " plus ", "%": " percent ", "@": " at ", "#": " number "}


def tokenize(text: str) -> list[str]:
    """Text -> list of canonical word keys. Numbers are spelled out, symbols named."""
    t = text.lower().replace("’", "'")
    for sym, name in _SYMBOLS.items():
        t = t.replace(sym, name)
    out: list[str] = []
    for m in _TOKEN_RE.finditer(t):
        tok = m.group()
        if tok.isdigit():
            if len(tok) > 9:
                out.extend(_ONES[int(d)] for d in tok)
            else:
                out.extend(number_to_words(int(tok)))
        else:
            c = canon(tok)
            if c:
                out.append(c)
    return out


# --------------------------------------------------------------------------- static tables (English)

_CONTRACTIONS = {
    "im": "i am", "ive": "i have", "ill": "i will", "id": "i would",
    "youre": "you are", "youve": "you have", "youll": "you will", "youd": "you would",
    "hes": "he is", "shes": "she is", "its": "it is", "thats": "that is", "whats": "what is",
    "theres": "there is", "heres": "here is", "whos": "who is", "wheres": "where is", "lets": "let us",
    "were": "we are", "weve": "we have", "theyre": "they are", "theyve": "they have", "theyll": "they will",
    "dont": "do not", "doesnt": "does not", "didnt": "did not", "cant": "can not", "cannot": "can not",
    "couldnt": "could not", "wouldnt": "would not", "shouldnt": "should not", "wont": "will not",
    "isnt": "is not", "arent": "are not", "wasnt": "was not", "werent": "were not",
    "havent": "have not", "hasnt": "has not", "hadnt": "had not", "yall": "you all",
    "gonna": "going to", "wanna": "want to", "gotta": "got to", "lemme": "let me", "gimme": "give me",
    "kinda": "kind of", "sorta": "sort of", "aint": "is not",
}

_HOMOPHONES = [
    "there their theyre", "to too two", "for four fore", "write right rite", "hear here", "by buy bye",
    "no know", "new knew", "see sea", "be bee", "would wood", "your youre", "one won", "son sun",
    "whole hole", "week weak", "wait weight", "way weigh", "meet meat", "mail male", "read red",
    "peace piece", "plain plane", "pair pear", "ate eight", "night knight", "not knot", "our hour",
    "or oar", "are r", "you u", "why y", "oh owe", "eye i", "so sew", "tail tale", "steal steel",
    "role roll", "sail sale", "made maid", "flower flour", "hi high", "bear bare", "brake break",
    "cell sell", "cent sent scent", "dear deer", "die dye", "fair fare", "flew flu", "heal heel",
    "hair hare", "mind mined", "course coarse", "board bored", "died dyed", "ewe you", "great grate",
    "groan grown", "idle idol", "lead led", "loan lone", "main mane", "morning mourning", "pause paws",
    "pray prey", "principal principle", "rain reign", "raise rays", "sight site cite", "some sum",
    "stair stare", "street", "threw through", "toe tow", "waist waste", "weather whether", "which witch",
    "wore war", "yoke yolk", "ok okay", "its it's",
]

_SYNONYMS = [
    ("hello hi hey yo hiya howdy heya", 0.86),
    ("yes yeah yep yup yea sure okay ok alright aye", 0.82),
    ("no nope nah", 0.86),
    ("bye goodbye cya later farewell", 0.8),
    ("human person guy man dude someone somebody people bro buddy mate fella", 0.78),
    ("real actual true genuine legit", 0.8),
    ("really actually truly literally seriously honestly", 0.78),
    ("very so super too", 0.72),
    ("stop halt wait freeze hold", 0.74),
    ("look see watch check", 0.72),
    ("behind back", 0.7),
    ("huh what", 0.74),
    ("thing stuff", 0.74),
    ("friend buddy pal mate bro dude", 0.8),
    ("fast quick quickly hurry", 0.76),
    ("good great nice cool awesome fine", 0.76),
    ("bad terrible awful", 0.76),
    ("big huge large giant", 0.8),
    ("small little tiny", 0.8),
    ("scary creepy spooky", 0.8),
    ("funny hilarious", 0.78),
    ("sorry apologies", 0.8),
    ("thanks thank thx ty", 0.84),
    ("please pls plz", 0.9),
    ("kill murder", 0.76),
    ("run flee go", 0.7),
    ("help assist", 0.76),
    ("come follow", 0.66),
    ("here there", 0.66),
    ("this that", 0.7),
    ("these those", 0.7),
    ("my mine", 0.7),
    ("im iam", 0.8),
    ("lol haha lmao", 0.8),
    ("gonna going", 0.7),
    ("whatever anything", 0.7),
    ("take grab get", 0.7),
    ("drop throw", 0.68),
    ("sword blade knife", 0.7),
    ("gun weapon", 0.72),
    ("house home", 0.74),
    ("quiet silent shh", 0.76),
    ("loud noisy", 0.74),
    ("tired sleepy", 0.74),
    ("afraid scared frightened", 0.82),
    ("wrong incorrect", 0.78),
    ("right correct", 0.76),
    ("enemy foe", 0.78),
    ("hurt pain", 0.7),
    ("die dead", 0.7),
    ("alive living", 0.74),
    ("now right", 0.62),
    ("again once", 0.6),
]


def _build_tables() -> tuple[dict[str, list[tuple[str, float]]], dict[str, list[tuple[str, float]]]]:
    homo: dict[str, list[tuple[str, float]]] = {}
    for grp in _HOMOPHONES:
        ws = grp.split()
        for w in ws:
            for v in ws:
                if v != w:
                    homo.setdefault(w, []).append((v, 0.96))
    syn: dict[str, list[tuple[str, float]]] = {}
    for grp, sim in _SYNONYMS:
        ws = grp.split()
        for w in ws:
            for v in ws:
                if v != w:
                    syn.setdefault(w, []).append((v, sim))
    return homo, syn


_HOMO, _SYN = _build_tables()
_EXPAND = dict(_CONTRACTIONS)
_CONTRACT = {v: k for k, v in _CONTRACTIONS.items() if k not in {"cannot", "aint"}}


# --------------------------------------------------------------------------- phonetic & phoneme keys


@lru_cache(maxsize=4096)
def sound_key(word: str) -> str:
    """A crude consonant skeleton: good enough to pair ``wreck``/``rack`` or ``knight``/``night``."""
    w = canon(word)
    if not w:
        return ""
    for a, b in (
        ("ough", "o"), ("augh", "af"), ("tion", "sn"), ("sion", "sn"), ("ph", "f"), ("ck", "k"),
        ("qu", "kw"), ("x", "ks"), ("wr", "r"), ("kn", "n"), ("gn", "n"), ("ght", "t"),
        ("th", "t"), ("sh", "s"), ("ch", "c"), ("wh", "w"), ("c", "k"), ("z", "s"), ("q", "k"),
        ("dg", "j"), ("g", "g"),
    ):
        w = w.replace(a, b)
    head, tail = w[0], re.sub(r"[aeiouyhw]", "", w[1:])
    key = head + tail
    return re.sub(r"(.)\1+", r"\1", key)


@lru_cache(maxsize=8192)
def phoneme_key(word: str) -> str:
    """Compact English grapheme-to-phoneme approximation preserving vowel nuclei and consonant classes."""
    w = canon(word)
    if not w:
        return ""
    if len(w) > 3 and w.endswith("e") and w[-2] not in "aeiouy":
        w = w[:-1]
    for a, b in (
        ("tion", "shun"), ("sion", "zhun"), ("ough", "o"), ("igh", "ai"), ("eigh", "ei"),
        ("ee", "i"), ("ea", "i"), ("oo", "u"), ("ou", "au"), ("ow", "au"), ("ai", "ei"), ("ay", "ei"),
        ("oa", "o"), ("ph", "f"), ("sh", "S"), ("ch", "C"), ("th", "T"), ("ck", "k"), ("qu", "kw"),
        ("wr", "r"), ("kn", "n"), ("gn", "n"), ("wh", "w"), ("dg", "j"), ("ng", "N"),
    ):
        w = w.replace(a, b)
    w = w.replace("c", "k").replace("q", "k").replace("x", "ks").replace("y", "i")
    return re.sub(r"(.)\1+", r"\1", w)


def sound_sim(a: str, b: str) -> float:
    ka, kb = sound_key(a), sound_key(b)
    if not ka or not kb or ka[0] != kb[0]:
        return 0.0
    return SequenceMatcher(None, ka, kb).ratio()


@lru_cache(maxsize=30000)
def _fallback_score(a: str, b: str) -> float:
    """Cheap approximate English sound ranking, no downloaded model required.

    Combines phoneme-sequence similarity, consonant skeleton, onset/coda match, and spelling.
    """
    x, y = canon(a), canon(b)
    if not x or not y:
        return 0.0
    cx, cy = sound_key(x), sound_key(y)
    px, py = phoneme_key(x), phoneme_key(y)
    spelling = SequenceMatcher(None, x, y).ratio()
    consonants = SequenceMatcher(None, cx, cy).ratio()
    phonemes = SequenceMatcher(None, px, py).ratio()
    onset = 1.0 if (px[:1] == py[:1] or cx[:1] == cy[:1]) else 0.0
    ending = 1.0 if len(px) >= 2 and len(py) >= 2 and px[-1:] == py[-1:] else 0.0
    return min(0.90, 0.22 * spelling + 0.30 * consonants + 0.28 * phonemes + 0.12 * onset + 0.08 * ending)


# --------------------------------------------------------------------------- embeddings (optional)


class Embedder(Protocol):
    def embed(self, words: list[str]) -> np.ndarray: ...


class Model2VecEmbedder:
    """Static word embeddings (minishlab/potion-base-8M): a lookup table, no neural network at run time."""

    def __init__(self, path: str):
        from model2vec import StaticModel  # optional dependency

        self._m = StaticModel.from_pretrained(path)

    def embed(self, words: list[str]) -> np.ndarray:
        v = np.asarray(self._m.encode(words), dtype=np.float32)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.maximum(n, 1e-9)


# --------------------------------------------------------------------------- lexicon


def _inflections(w: str) -> list[str]:
    """Plausible base forms / siblings of an English word (cheap suffix rules)."""
    out: list[str] = []
    for suf, rep in (
        ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"), ("es", ""), ("s", ""), ("ly", ""),
        ("er", ""), ("ers", ""), ("est", ""),
    ):
        if w.endswith(suf) and len(w) - len(suf) >= 2:
            base = w[: -len(suf)] + rep
            out.append(base)
            if len(base) > 2 and base[-1] == base[-2]:  # running -> run
                out.append(base[:-1])
    for suf in ("s", "ed", "ing", "ly", "er"):
        out.append(w + suf)
    out.append(w + "e")
    return list(dict.fromkeys(out))


class Lexicon:
    """Substitution and phonetic-fallback knowledge."""

    def __init__(self, language: str = "en", embedder: Embedder | None = None):
        self.language = language
        self.embedder = embedder
        self._vocab_ver: object = None
        self._key_index: dict[str, list[str]] = {}
        self._emb_words: list[str] = []
        self._emb_mat: np.ndarray | None = None
        self._rough_cache: dict[tuple, list[tuple[str, float, str]]] = {}

    # ---- static alternatives (no vocabulary needed) ------------------------------
    def exact_equivalents(self, text: str) -> list[tuple[str, float, str]]:
        """Contractions and homophones that preserve exact spoken sound without semantic guessing."""
        out: list[tuple[str, float, str]] = []
        if text in _EXPAND:
            out.append((_EXPAND[text], 0.97, "expand"))
        if text in _CONTRACT:
            out.append((_CONTRACT[text], 0.93, "contract"))
        if " " not in text:
            out.extend((v, s, "homophone") for v, s in _HOMO.get(text, ()))
        out.sort(key=lambda t: -t[1])
        return out

    def alternatives(self, text: str) -> list[tuple[str, float, str]]:
        """Alternative *texts* for a span, as ``(text, similarity, kind)`` best-first."""
        out = self.exact_equivalents(text)
        if " " not in text:
            out.extend((v, s, "synonym") for v, s in _SYN.get(text, ()))
        out.sort(key=lambda t: -t[1])
        return out

    # ---- subword & syllable recovery from recorded vocabulary --------------------
    def subword_sources(
        self, word: str, vocab: Iterable[str]
    ) -> list[tuple[str, float, tuple[float, float]]]:
        """Find longer recorded words in ``vocab`` that contain ``word`` as a recoverable prefix or suffix.

        Returns ``[(source_word, similarity, (start_frac, end_frac)), ...]``.
        """
        w = canon(word)
        if len(w) < 3 or " " in w:
            return []
        from mimic5.align import syllables

        w_syl = max(1, syllables(w))
        out: list[tuple[str, float, tuple[float, float]]] = []
        for cand in vocab:
            if " " in cand or len(cand) <= len(w) or len(cand) > len(w) + 6:
                continue
            c_syl = max(1, syllables(cand))
            if cand.startswith(w):
                frac = min(0.88, max(0.35, (w_syl / max(c_syl, w_syl + 0.5)) * 0.85 + 0.15 * (len(w) / len(cand))))
                out.append((cand, 0.76, (0.0, round(frac, 3))))
            elif cand.endswith(w) and len(cand) - len(w) >= 2:
                frac = min(0.85, max(0.35, (w_syl / max(c_syl, w_syl + 0.5)) * 0.85 + 0.15 * (len(w) / len(cand))))
                out.append((cand, 0.72, (round(1.0 - frac, 3), 1.0)))
        out.sort(key=lambda t: (-t[1], len(t[0])))
        return out[:4]

    def syllable_decomposition(self, word: str, vocab: set[str]) -> list[tuple[list[str], float]]:
        """Check whether ``word`` can be reconstructed by concatenating 2 recorded sub-words/syllables in ``vocab``."""
        w = canon(word)
        if len(w) < 4 or " " in w:
            return []
        out: list[tuple[list[str], float]] = []
        for k in range(2, len(w) - 1):
            left, right = w[:k], w[k:]
            if left in vocab and right in vocab:
                out.append(([left, right], 0.74))
        return out[:2]

    # ---- vocabulary-aware neighbours ---------------------------------------------
    def neighbors(
        self,
        word: str,
        vocab: Iterable[str],
        version: object = None,
        k: int = 6,
        min_sim: float = 0.6,
    ) -> list[tuple[str, float, str]]:
        """Words that *are in the bank* and could stand in for ``word``."""
        vset = vocab if isinstance(vocab, (set, frozenset, dict)) else set(vocab)
        found: dict[str, tuple[float, str]] = {}

        def offer(w: str, sim: float, kind: str) -> None:
            if w != word and w in vset and sim >= min_sim and found.get(w, (0.0, ""))[0] < sim:
                found[w] = (sim, kind)

        for w in _inflections(word):
            offer(w, 0.78, "inflection")
        self._refresh(vset, version)
        for w in self._key_index.get(sound_key(word), ()):
            offer(w, 0.62 + 0.3 * sound_sim(word, w), "sounds-like")
        if self.embedder is not None and self._emb_mat is not None and self._emb_words:
            try:
                q = self.embedder.embed([word])[0]
                sims = self._emb_mat @ q
                for i in np.argsort(-sims)[: k * 2]:
                    offer(self._emb_words[int(i)], float(sims[int(i)]), "semantic")
            except Exception:  # an embedding hiccup must never break speech
                pass
        ranked = sorted(((w, s, kind) for w, (s, kind) in found.items()), key=lambda t: -t[1])
        return ranked[:k]

    def closest_recorded_sound(
        self,
        text: str,
        vocab: Iterable[str],
        k: int = 5,
        version: object = None,
    ) -> list[tuple[str, float, str]]:
        """Find the nearest stored pronunciations, even when none is a great fit."""
        key = (text, version, k)
        if version is not None and key in self._rough_cache:
            return self._rough_cache[key]
        ranked = sorted(
            ((_fallback_score(text, w), w) for w in vocab if w and " " not in w and w != text),
            key=lambda x: (-x[0], abs(len(x[1]) - len(text)), x[1]),
        )
        result = [(w, max(0.01, sim), "phonetic-approx") for sim, w in ranked[:k]]
        if version is not None:
            if len(self._rough_cache) >= 2048:
                self._rough_cache.clear()
            self._rough_cache[key] = result
        return result

    def _refresh(self, vset: set[str] | frozenset[str] | dict, version: object) -> None:
        if version is not None and version == self._vocab_ver:
            return
        self._vocab_ver = version
        idx: dict[str, list[str]] = {}
        for w in vset:
            if " " not in w:
                idx.setdefault(sound_key(w), []).append(w)
        self._key_index = idx
        if self.embedder is not None:
            words = sorted(w for w in vset if " " not in w)
            self._emb_words = words
            try:
                self._emb_mat = self.embedder.embed(words) if words else None
            except Exception:
                self._emb_mat = None
