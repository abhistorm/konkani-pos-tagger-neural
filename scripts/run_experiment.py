"""Run the full experiment: train all systems, evaluate, write results
and figures.

    python scripts/run_experiment.py

Outputs:
    results/results.json      every number quoted in the README
    docs/images/*.png         figures generated from the actual run
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from konkani_pos.baselines import MostFrequentTag, SuffixRuleTagger
from konkani_pos.evaluate import corpus_stats, evaluate
from konkani_pos.generator import make_splits
from konkani_pos.lexicon import TAGS
from konkani_pos.mlp import MLPTagger
from konkani_pos.perceptron import StructuredPerceptron

plt.rcParams.update({"figure.dpi": 150, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    t0 = time.time()
    splits = make_splits()
    train = [s for s, _ in splits["train"]]
    dev = [s for s, _ in splits["dev"]]
    train_vocab = {w for s in train for w, _ in s}

    systems = {}
    print("training most-frequent-tag baseline ...")
    systems["Most-frequent-tag"] = MostFrequentTag().fit(train)
    systems["Suffix rules"] = SuffixRuleTagger()
    print("training MLP tagger ...")
    systems["MLP (no transitions)"] = MLPTagger().fit(train, dev=dev)
    print("training structured perceptron (no transitions) ...")
    systems["Perceptron, no transitions"] = StructuredPerceptron(
        use_transitions=False, epochs=10).fit(train, dev=dev)
    print("training structured perceptron (full) ...")
    full = StructuredPerceptron(epochs=10).fit(train, dev=dev)
    systems["Structured perceptron"] = full

    results = {
        "corpus": {name: corpus_stats(splits[name])
                   for name in ("train", "dev", "test_unseen_stem",
                                "test_unseen_template")},
        "pools": {
            "seen_nouns": len(splits["seen_pools"].nouns),
            "unseen_nouns": len(splits["unseen_pools"].nouns),
            "seen_verbs": len(splits["seen_pools"].verbs),
            "unseen_verbs": len(splits["unseen_pools"].verbs),
            "seen_adjectives": len(splits["seen_pools"].adjectives),
            "unseen_adjectives": len(splits["unseen_pools"].adjectives),
        },
        "systems": {},
        "perceptron_history": full.history,
        "mlp_history": systems["MLP (no transitions)"].history,
    }
    for name, model in systems.items():
        results["systems"][name] = {}
        for split in ("dev", "test_unseen_stem", "test_unseen_template"):
            r = evaluate(model.predict, splits[split],
                         train_vocab=train_vocab)
            results["systems"][name][split] = r
            print(f"{name:32s} {split:22s} acc={r['accuracy']:.4f} "
                  f"sent={r['sentence_accuracy']:.4f} "
                  f"unseen-word={r['unseen_word_accuracy']}")

    # Per-template breakdown on the unseen-template test set.
    by_template = defaultdict(list)
    for sent, tmpl in splits["test_unseen_template"]:
        by_template[tmpl].append(sent)
    results["unseen_template_breakdown"] = {
        tmpl: evaluate(full.predict, sents, train_vocab=train_vocab)
        for tmpl, sents in sorted(by_template.items())
    }

    # Learning curve: structured perceptron vs training-set size,
    # evaluated on the unseen-stem test set.
    print("learning curve ...")
    curve = []
    for n in (500, 1000, 2000, 4000, 6000):
        model = StructuredPerceptron(epochs=8).fit(train[:n])
        r = evaluate(model.predict, splits["test_unseen_stem"],
                     train_vocab={w for s in train[:n] for w, _ in s})
        curve.append({"train_sentences": n, "accuracy": r["accuracy"],
                      "unseen_word_accuracy": r["unseen_word_accuracy"]})
        print(f"  n={n}: acc={r['accuracy']:.4f}")
    results["learning_curve"] = curve

    # Example tagged sentences (gold vs predicted) from unseen-stem test.
    examples = []
    for sent, tmpl in splits["test_unseen_stem"][:200]:
        words = [w for w, _ in sent]
        pred = full.predict(words)
        examples.append({
            "template": tmpl,
            "gold": [f"{w}/{t}" for w, t in sent],
            "pred": [f"{w}/{t}" for w, t in zip(words, pred)],
            "correct": pred == [t for _, t in sent],
        })
        if len(examples) >= 6 and sum(e["correct"] for e in examples) >= 4:
            break
    results["examples"] = examples[:6]
    results["top_features"] = {
        tag: full.top_features(tag, k=8) for tag in ("VERB", "NOUN", "ADJ")
    }
    results["runtime_seconds"] = time.time() - t0

    out = ROOT / "results" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"wrote {out}")

    make_figures(results)
    print(f"done in {results['runtime_seconds']:.0f}s")


def make_figures(results):
    img = ROOT / "docs" / "images"
    img.mkdir(parents=True, exist_ok=True)
    systems = list(results["systems"])
    splits = [("dev", "Dev\n(seen stems)"),
              ("test_unseen_stem", "Test: unseen stems"),
              ("test_unseen_template", "Test: unseen templates")]

    # 1. Model vs baselines across the three conditions.
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(splits))
    width = 0.8 / len(systems)
    for i, name in enumerate(systems):
        accs = [results["systems"][name][s]["accuracy"] for s, _ in splits]
        bars = ax.bar(x + i * width, accs, width, label=name)
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width() / 2, acc + 0.012,
                    f"{acc:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x + width * (len(systems) - 1) / 2)
    ax.set_xticklabels([label for _, label in splits])
    ax.set_ylabel("Token accuracy")
    ax.set_ylim(0, 1.12)
    ax.set_title("POS tagging accuracy by system and held-out condition\n"
                 "(synthetic Konkani-like corpus)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(img / "model_vs_baselines.png")
    plt.close(fig)

    # 2. Per-tag F1 of the full model on unseen stems.
    per_tag = results["systems"]["Structured perceptron"][
        "test_unseen_stem"]["per_tag"]
    tags = sorted(TAGS, key=lambda t: per_tag[t]["f1"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    f1s = [per_tag[t]["f1"] for t in tags]
    bars = ax.barh(tags, f1s, color="#3b7ea1")
    for bar, f1, t in zip(bars, f1s, tags):
        ax.text(f1 + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{f1:.3f} (n={per_tag[t]['support']})", va="center",
                fontsize=8)
    ax.set_xlabel("F1 on unseen-stem test set")
    ax.set_xlim(0, 1.22)
    ax.set_title("Per-tag F1, structured perceptron, unseen stems")
    fig.tight_layout()
    fig.savefig(img / "per_tag_f1.png")
    plt.close(fig)

    # 3. Confusion matrix heatmap (row-normalised), unseen stems.
    confusion = results["systems"]["Structured perceptron"][
        "test_unseen_stem"]["confusion"]
    mat = np.zeros((len(TAGS), len(TAGS)))
    for i, gold in enumerate(TAGS):
        row = np.array([confusion[gold].get(p, 0) for p in TAGS],
                       dtype=float)
        mat[i] = row / row.sum() if row.sum() else row
    fig, ax = plt.subplots(figsize=(8.4, 7))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(TAGS)), TAGS, rotation=45, ha="left")
    ax.set_yticks(range(len(TAGS)), TAGS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title("Confusion matrix (row-normalised), unseen-stem test")
    for i in range(len(TAGS)):
        for j in range(len(TAGS)):
            if mat[i, j] >= 0.03:
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                        fontsize=7,
                        color="white" if mat[i, j] > 0.55 else "black")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(img / "confusion_matrix.png")
    plt.close(fig)

    # 4. Learning curve on unseen stems.
    curve = results["learning_curve"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ns = [c["train_sentences"] for c in curve]
    ax.plot(ns, [c["accuracy"] for c in curve], "o-",
            label="Overall accuracy (unseen-stem test)")
    ax.plot(ns, [c["unseen_word_accuracy"] for c in curve], "s-",
            label="Unseen-word accuracy")
    for c in curve:
        ax.annotate(f"{c['accuracy']:.3f}",
                    (c["train_sentences"], c["accuracy"]),
                    textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8)
    ax.set_xlabel("Training sentences")
    ax.set_ylabel("Accuracy")
    ax.set_title("Learning curve: structured perceptron, unseen stems")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(img / "learning_curve.png")
    plt.close(fig)
    print("figures written to", img)


if __name__ == "__main__":
    main()
