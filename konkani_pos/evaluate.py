"""Evaluation: accuracy slices, per-tag P/R/F1, confusion pairs."""

from __future__ import annotations

from collections import Counter

from .lexicon import TAGS


def evaluate(predict_fn, sentences, train_vocab=None):
    """Score a tagger on [(sentence, template), ...] or plain sentences.

    Returns overall / sentence accuracy, unseen-word accuracy (words not in
    ``train_vocab``), per-tag precision/recall/F1/support, the confusion
    matrix as nested dicts, and the top confusion pairs.
    """
    if sentences and isinstance(sentences[0], tuple):
        sents = [s for s, _ in sentences]
    else:
        sents = sentences
    correct = total = 0
    sent_correct = 0
    unseen_correct = unseen_total = 0
    seen_correct = seen_total = 0
    confusion = {g: Counter() for g in TAGS}
    for sent in sents:
        words = [w for w, _ in sent]
        pred = predict_fn(words)
        ok = True
        for (w, gold), p in zip(sent, pred):
            total += 1
            correct += int(p == gold)
            ok = ok and (p == gold)
            confusion[gold][p] += 1
            if train_vocab is not None:
                if w in train_vocab:
                    seen_total += 1
                    seen_correct += int(p == gold)
                else:
                    unseen_total += 1
                    unseen_correct += int(p == gold)
        sent_correct += int(ok)
    per_tag = {}
    for tag in TAGS:
        tp = confusion[tag][tag]
        support = sum(confusion[tag].values())
        predicted = sum(confusion[g][tag] for g in TAGS)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        per_tag[tag] = {"precision": precision, "recall": recall,
                        "f1": f1, "support": support}
    pairs = []
    for gold in TAGS:
        for pred, count in confusion[gold].items():
            if pred != gold and count:
                pairs.append((gold, pred, count))
    pairs.sort(key=lambda x: -x[2])
    macro_f1 = sum(per_tag[t]["f1"] for t in TAGS) / len(TAGS)
    return {
        "accuracy": correct / total if total else 0.0,
        "sentence_accuracy": sent_correct / len(sents) if sents else 0.0,
        "tokens": total,
        "sentences": len(sents),
        "seen_word_accuracy": seen_correct / seen_total if seen_total else None,
        "unseen_word_accuracy": (unseen_correct / unseen_total
                                 if unseen_total else None),
        "unseen_word_tokens": unseen_total,
        "unseen_word_fraction": unseen_total / total if total else 0.0,
        "macro_f1": macro_f1,
        "per_tag": per_tag,
        "confusion": {g: dict(confusion[g]) for g in TAGS},
        "top_confusions": [{"gold": g, "pred": p, "count": c}
                           for g, p, c in pairs[:15]],
    }


def corpus_stats(sentences):
    if sentences and isinstance(sentences[0], tuple):
        sents = [s for s, _ in sentences]
        templates = Counter(t for _, t in sentences)
    else:
        sents, templates = sentences, Counter()
    vocab = Counter(w for s in sents for w, _ in s)
    tags = Counter(t for s in sents for _, t in s)
    ambiguous = sum(1 for w in vocab
                    if len({t for s in sents for ww, t in s if ww == w}) > 1) \
        if len(sents) <= 2000 else None
    return {
        "sentences": len(sents),
        "tokens": sum(len(s) for s in sents),
        "vocab_types": len(vocab),
        "mean_length": (sum(len(s) for s in sents) / len(sents)
                        if sents else 0.0),
        "tag_counts": dict(tags),
        "templates": dict(templates),
        "ambiguous_types": ambiguous,
    }
