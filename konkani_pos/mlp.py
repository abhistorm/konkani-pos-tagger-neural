"""Small NumPy MLP emission tagger (no sequence decoding).

Token features (same strings as the perceptron uses) are hashed into a
fixed-size bag, passed through one tanh hidden layer and a softmax over
tags, and trained with Adam implemented by hand.  It exists as a neural
comparison point: it can learn feature interactions the linear perceptron
cannot, but it has no transition model, so it cannot enforce tag-sequence
consistency.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .features import token_features
from .lexicon import TAGS, TAG_INDEX


def _hash(feature: str, dim: int) -> int:
    return int(hashlib.md5(feature.encode("utf-8")).hexdigest(), 16) % dim


class MLPTagger:
    def __init__(self, dim: int = 1024, hidden: int = 96, epochs: int = 14,
                 lr: float = 0.01, batch: int = 256, seed: int = 5,
                 l2: float = 1e-5):
        self.dim, self.hidden, self.epochs = dim, hidden, epochs
        self.lr, self.batch, self.seed, self.l2 = lr, batch, seed, l2
        self.tags = list(TAGS)

    def _vectorise(self, sentences):
        rows, labels = [], []
        for sent in sentences:
            words = [w for w, _ in sent]
            for i, (_, tag) in enumerate(sent):
                rows.append([_hash(f, self.dim)
                             for f in token_features(words, i)])
                labels.append(TAG_INDEX[tag])
        return rows, np.array(labels)

    def _design(self, rows):
        X = np.zeros((len(rows), self.dim), dtype=np.float32)
        for r, idxs in enumerate(rows):
            for j in idxs:
                X[r, j] += 1.0
            norm = np.sqrt((X[r] ** 2).sum()) or 1.0
            X[r] /= norm
        return X

    def fit(self, sentences, dev=None):
        rng = np.random.default_rng(self.seed)
        rows, y = self._vectorise(sentences)
        X = self._design(rows)
        T = len(self.tags)
        W1 = rng.normal(0, np.sqrt(2 / self.dim), (self.dim, self.hidden))
        b1 = np.zeros(self.hidden)
        W2 = rng.normal(0, np.sqrt(2 / self.hidden), (self.hidden, T))
        b2 = np.zeros(T)
        params = [W1, b1, W2, b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step = 0
        self.history = []
        n = len(y)
        for epoch in range(self.epochs):
            perm = rng.permutation(n)
            total_loss = 0.0
            for s in range(0, n, self.batch):
                idx = perm[s:s + self.batch]
                xb, yb = X[idx], y[idx]
                h_pre = xb @ W1 + b1
                h = np.tanh(h_pre)
                logits = h @ W2 + b2
                logits -= logits.max(axis=1, keepdims=True)
                exp = np.exp(logits)
                probs = exp / exp.sum(axis=1, keepdims=True)
                total_loss += -np.log(probs[np.arange(len(yb)), yb] + 1e-12).sum()
                dlogits = probs
                dlogits[np.arange(len(yb)), yb] -= 1
                dlogits /= len(yb)
                dW2 = h.T @ dlogits + self.l2 * W2
                db2 = dlogits.sum(axis=0)
                dh = (dlogits @ W2.T) * (1 - h ** 2)
                dW1 = xb.T @ dh + self.l2 * W1
                db1 = dh.sum(axis=0)
                step += 1
                for j, grad in enumerate([dW1, db1, dW2, db2]):
                    m[j] = 0.9 * m[j] + 0.1 * grad
                    v[j] = 0.999 * v[j] + 0.001 * grad ** 2
                    m_hat = m[j] / (1 - 0.9 ** step)
                    v_hat = v[j] / (1 - 0.999 ** step)
                    params[j] -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                W1, b1, W2, b2 = params
            rec = {"epoch": epoch + 1, "train_loss": float(total_loss / n)}
            self.W1_, self.b1_, self.W2_, self.b2_ = W1, b1, W2, b2
            if dev is not None:
                correct = total = 0
                for sent in dev:
                    words = [w for w, _ in sent]
                    for (_, gold), p in zip(sent, self.predict(words)):
                        total += 1
                        correct += int(p == gold)
                rec["dev_accuracy"] = correct / total
            self.history.append(rec)
        return self

    def predict_proba(self, words):
        rows = [[_hash(f, self.dim) for f in token_features(words, i)]
                for i in range(len(words))]
        X = self._design(rows)
        h = np.tanh(X @ self.W1_ + self.b1_)
        logits = h @ self.W2_ + self.b2_
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, words):
        if not words:
            return []
        return [self.tags[i] for i in self.predict_proba(words).argmax(axis=1)]
