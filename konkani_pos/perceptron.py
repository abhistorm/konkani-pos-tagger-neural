"""Averaged structured perceptron with Viterbi decoding (from scratch).

Score of a tag sequence = sum over tokens of emission weights for the
token's features + sum over adjacent pairs of transition weights.
Training is the classic Collins structured perceptron: decode with the
current weights, and on a mistake add the gold feature counts and subtract
the predicted ones.  Weights are averaged over training (the standard
trick that makes perceptrons behave like a regularised model), using the
lazy timestamped-accumulation scheme so averaging costs O(1) per update.

Only NumPy + the standard library.  ``use_transitions=False`` gives the
ablation (independent per-token classification with the same features).
"""

from __future__ import annotations

import random

import numpy as np

from .features import FeatureEncoder
from .lexicon import TAGS, TAG_INDEX


class StructuredPerceptron:
    def __init__(self, use_transitions: bool = True, epochs: int = 10,
                 seed: int = 13):
        self.use_transitions = use_transitions
        self.epochs = epochs
        self.seed = seed
        self.tags = list(TAGS)
        self.encoder = FeatureEncoder()

    # -- scoring ---------------------------------------------------------
    def _emission_scores(self, words, weights, encoded=None):
        """(n_tokens, n_tags) emission score matrix."""
        n, T = len(words), len(self.tags)
        scores = np.zeros((n, T))
        for i in range(n):
            idx = encoded[i] if encoded is not None else \
                self.encoder.encode(words, i)
            if idx:
                scores[i] = weights[idx].sum(axis=0)
        return scores

    def _viterbi(self, emission, trans, start):
        n, T = emission.shape
        if n == 0:
            return []
        dp = np.empty((n, T))
        back = np.zeros((n, T), dtype=int)
        dp[0] = start + emission[0]
        for i in range(1, n):
            cand = dp[i - 1][:, None] + trans          # (prev, cur)
            back[i] = cand.argmax(axis=0)
            dp[i] = cand[back[i], np.arange(T)] + emission[i]
        path = [int(dp[-1].argmax())]
        for i in range(n - 1, 0, -1):
            path.append(int(back[i, path[-1]]))
        return path[::-1]

    def _decode(self, words, weights, trans, start, encoded=None):
        emission = self._emission_scores(words, weights, encoded)
        if not self.use_transitions:
            return [int(t) for t in emission.argmax(axis=1)]
        return self._viterbi(emission, trans, start)

    # -- training --------------------------------------------------------
    def fit(self, sentences, dev=None):
        self.encoder.fit(sentences)
        F, T = len(self.encoder), len(self.tags)
        W = np.zeros((F, T))
        trans = np.zeros((T, T))
        start = np.zeros(T)
        # Averaging accumulators (lazy, timestamped).
        W_acc = np.zeros_like(W)
        W_ts = np.zeros((F, T), dtype=np.int64)
        trans_acc = np.zeros_like(trans)
        trans_ts = np.zeros_like(trans, dtype=np.int64)
        start_acc = np.zeros_like(start)
        start_ts = np.zeros_like(start, dtype=np.int64)
        step = 0

        def bump_W(idx, tag, delta):
            W_acc[idx, tag] += W[idx, tag] * (step - W_ts[idx, tag])
            W_ts[idx, tag] = step
            W[idx, tag] += delta

        encoded_all = []
        for sent in sentences:
            words = [w for w, _ in sent]
            encoded_all.append([self.encoder.encode(words, i)
                                for i in range(len(words))])
        rng = random.Random(self.seed)
        order = list(range(len(sentences)))
        self.history = []
        for epoch in range(self.epochs):
            rng.shuffle(order)
            mistakes = 0
            for oi in order:
                sent = sentences[oi]
                words = [w for w, _ in sent]
                gold = [TAG_INDEX[t] for _, t in sent]
                pred = self._decode(words, W, trans, start,
                                    encoded_all[oi])
                step += 1
                if pred == gold:
                    continue
                mistakes += 1
                for i, (g, p) in enumerate(zip(gold, pred)):
                    if g == p:
                        continue
                    for idx in encoded_all[oi][i]:
                        bump_W(idx, g, +1.0)
                        bump_W(idx, p, -1.0)
                if self.use_transitions:
                    pairs_g = [(-1, gold[0])] + list(zip(gold, gold[1:]))
                    pairs_p = [(-1, pred[0])] + list(zip(pred, pred[1:]))
                    for (a, b), delta in [(p, 1.0) for p in pairs_g] + \
                            [(p, -1.0) for p in pairs_p]:
                        if a == -1:
                            start_acc[b] += start[b] * (step - start_ts[b])
                            start_ts[b] = step
                            start[b] += delta
                        else:
                            trans_acc[a, b] += trans[a, b] * \
                                (step - trans_ts[a, b])
                            trans_ts[a, b] = step
                            trans[a, b] += delta
            # Snapshot averaged weights for dev scoring / final model.
            W_avg = (W_acc + W * (step - W_ts)) / max(step, 1)
            trans_avg = (trans_acc + trans * (step - trans_ts)) / max(step, 1)
            start_avg = (start_acc + start * (step - start_ts)) / max(step, 1)
            self.W_, self.trans_, self.start_ = W_avg, trans_avg, start_avg
            rec = {"epoch": epoch + 1, "sentence_mistakes": mistakes}
            if dev is not None:
                correct = total = 0
                for sent in dev:
                    words = [w for w, _ in sent]
                    pred = self.predict(words)
                    for (_, gold_t), p in zip(sent, pred):
                        total += 1
                        correct += int(p == gold_t)
                rec["dev_accuracy"] = correct / total
            self.history.append(rec)
        return self

    def predict(self, words):
        idx = self._decode(words, self.W_, self.trans_, self.start_)
        return [self.tags[i] for i in idx]

    def top_features(self, tag: str, k: int = 10):
        """Strongest positive features for a tag (for inspection/README)."""
        inv = {i: f for f, i in self.encoder.index.items()}
        col = self.W_[:, TAG_INDEX[tag]]
        order = np.argsort(-col)[:k]
        return [(inv[i], float(col[i])) for i in order]
