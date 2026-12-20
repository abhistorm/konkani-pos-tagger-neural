"""Token features for the taggers.

Devanagari is an abugida: dependent vowel signs (matras) and the virama
are separate code points, so suffixes are taken over *grapheme-ish
clusters* (base character + following combining marks) rather than raw
code points.  Suffix features are the workhorse for unseen stems, because
Konkani-like inflection (``-ता`` present, ``-लो`` past, ``-चो`` genitive,
``-क`` dative, ``-पाक`` infinitive-dative, ...) lives at the word edge.
"""

from __future__ import annotations

import unicodedata

COMBINING = {"Mn", "Mc", "Me"}


def clusters(word: str) -> list:
    """Split into base+combining-mark clusters (approximate graphemes)."""
    out = []
    for ch in word:
        if out and unicodedata.category(ch) in COMBINING:
            out[-1] += ch
        else:
            out.append(ch)
    return out


def suffixes(word: str, max_len: int = 4) -> list:
    cl = clusters(word)
    return ["".join(cl[-k:]) for k in range(1, min(max_len, len(cl)) + 1)]


def prefixes(word: str, max_len: int = 3) -> list:
    cl = clusters(word)
    return ["".join(cl[:k]) for k in range(1, min(max_len, len(cl)) + 1)]


def char_ngrams(word: str, n: int = 3) -> list:
    cl = ["^"] + clusters(word) + ["$"]
    if len(cl) < n:
        return ["".join(cl)]
    return ["".join(cl[i:i + n]) for i in range(len(cl) - n + 1)]


def word_shape(word: str) -> str:
    """Coarse shape: length bucket + final-cluster class."""
    cl = clusters(word)
    last = cl[-1] if cl else ""
    if last.endswith("्"):
        kind = "halant"
    elif "ं" in last or "ँ" in last:
        kind = "anusvara"
    elif any(unicodedata.category(c) == "Mc" for c in last):
        kind = "matra"
    else:
        kind = "bare"
    return f"{min(len(cl), 8)}:{kind}"


def token_features(words: list, i: int) -> list:
    """Feature strings for token i (emission features only)."""
    w = words[i]
    feats = ["bias", f"w={w}", f"shape={word_shape(w)}",
             f"len={min(len(clusters(w)), 10)}"]
    feats += [f"suf{k}={s}" for k, s in enumerate(suffixes(w), 1)]
    feats += [f"pre{k}={p}" for k, p in enumerate(prefixes(w), 1)]
    feats += [f"ng={g}" for g in char_ngrams(w, 3)]
    if i == 0:
        feats.append("BOS")
    else:
        prev = words[i - 1]
        feats.append(f"pw={prev}")
        feats += [f"psuf{k}={s}" for k, s in enumerate(suffixes(prev, 2), 1)]
    if i == len(words) - 1:
        feats.append("EOS")
    else:
        nxt = words[i + 1]
        feats.append(f"nw={nxt}")
        feats += [f"nsuf{k}={s}" for k, s in enumerate(suffixes(nxt, 2), 1)]
    suf = suffixes(w, 3)
    if len(suf) >= 2:
        feats.append(f"suf2+pos_end={suf[1]}|{min(len(words) - 1 - i, 4)}")
        if i > 0:
            ps = suffixes(words[i - 1], 2)
            feats.append(f"psuf+suf={ps[-1]}|{suf[1]}")
        if i < len(words) - 1:
            ns = suffixes(words[i + 1], 2)
            feats.append(f"suf+nsuf={suf[1]}|{ns[-1]}")
    feats.append(f"pos={min(i, 6)}")
    feats.append(f"pos_end={min(len(words) - 1 - i, 6)}")
    return feats


class FeatureEncoder:
    """Maps feature strings to indices; unseen features are dropped."""

    def __init__(self):
        self.index = {}

    def fit(self, sentences):
        for sent in sentences:
            words = [w for w, _ in sent]
            for i in range(len(words)):
                for f in token_features(words, i):
                    if f not in self.index:
                        self.index[f] = len(self.index)
        return self

    def encode(self, words, i):
        idx = self.index
        return [idx[f] for f in token_features(words, i) if f in idx]

    def __len__(self):
        return len(self.index)
