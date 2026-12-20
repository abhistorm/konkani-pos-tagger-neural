"""Command-line interface.

    python -m konkani_pos.cli tag "हांव घरांत वता"
    python -m konkani_pos.cli demo
    python -m konkani_pos.cli stats

The CLI trains the structured perceptron on the synthetic training split
(a few seconds) and tags the given sentence.  Remember: the model is
trained on synthetic Konkani-like data, so treat its output on real
Konkani as a demonstration, not a production tagger.
"""

from __future__ import annotations

import argparse
import sys

from .generator import make_splits
from .perceptron import StructuredPerceptron

_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        splits = make_splits()
        train = [s for s, _ in splits["train"]]
        _MODEL = StructuredPerceptron(epochs=10).fit(train)
    return _MODEL


def tag_sentence(text: str):
    words = text.strip().split()
    return list(zip(words, get_model().predict(words)))


DEMO_SENTENCES = [
    "हांव फाल्यां बाजारांत वतलों",
    "तिणें म्हाका बरें पुस्तक दिलें",
    "भुरगो शाळेंत खूब बेगीन धांवता",
    "हो मनीस बाजारांत भाजी विकता",
    "ती आतां घरांत आसा",
]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="konkani-pos")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_tag = sub.add_parser("tag", help="tag one sentence")
    p_tag.add_argument("text")
    sub.add_parser("demo", help="tag the built-in demo sentences")
    sub.add_parser("stats", help="print synthetic corpus statistics")
    args = parser.parse_args(argv)

    if args.cmd == "tag":
        for word, tag in tag_sentence(args.text):
            print(f"{word}\t{tag}")
    elif args.cmd == "demo":
        for sent in DEMO_SENTENCES:
            tagged = " ".join(f"{w}/{t}" for w, t in tag_sentence(sent))
            print(tagged)
    elif args.cmd == "stats":
        from .evaluate import corpus_stats
        splits = make_splits()
        for name in ("train", "dev", "test_unseen_stem",
                     "test_unseen_template"):
            stats = corpus_stats(splits[name])
            print(f"{name}: {stats['sentences']} sentences, "
                  f"{stats['tokens']} tokens, {stats['vocab_types']} types, "
                  f"mean length {stats['mean_length']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
