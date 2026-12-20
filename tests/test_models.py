import numpy as np
import pytest

from konkani_pos.baselines import MostFrequentTag, SuffixRuleTagger
from konkani_pos.evaluate import corpus_stats, evaluate
from konkani_pos.generator import make_splits
from konkani_pos.lexicon import TAGS
from konkani_pos.mlp import MLPTagger
from konkani_pos.perceptron import StructuredPerceptron


@pytest.fixture(scope="module")
def splits():
    return make_splits(n_train=1500, n_dev=300, n_test_stem=300,
                       n_test_template=200)


@pytest.fixture(scope="module")
def train(splits):
    return [s for s, _ in splits["train"]]


def test_mft_memorises_and_backs_off(train):
    mft = MostFrequentTag().fit(train)
    assert mft.predict(["हांव"]) == ["PRON"]
    assert mft.predict(["झझझअज्ञात"]) == [mft.default]
    assert mft.default in TAGS


def test_suffix_rules_closed_class_and_endings():
    tagger = SuffixRuleTagger()
    assert tagger.predict_one("आनी") == "CONJ"
    assert tagger.predict_one("करतात") == "VERB"
    assert tagger.predict_one("करपाक") == "VERB"
    assert tagger.predict_one("घरांत") == "NOUN"
    assert tagger.predict_one("दोन") == "NUM"
    assert tagger.predict_one("कडेन") == "ADP"


def test_perceptron_learns_dev(splits, train):
    dev = [s for s, _ in splits["dev"]]
    model = StructuredPerceptron(epochs=6).fit(train, dev=dev)
    result = evaluate(model.predict, splits["dev"])
    assert result["accuracy"] > 0.95
    assert model.history[-1]["dev_accuracy"] == pytest.approx(
        result["accuracy"], abs=1e-9)
    assert model.history[0]["sentence_mistakes"] > \
        model.history[-1]["sentence_mistakes"]


def test_perceptron_beats_mft_on_unseen_stems(splits, train):
    vocab = {w for s in train for w, _ in s}
    model = StructuredPerceptron(epochs=6).fit(train)
    mft = MostFrequentTag().fit(train)
    r_model = evaluate(model.predict, splits["test_unseen_stem"],
                       train_vocab=vocab)
    r_mft = evaluate(mft.predict, splits["test_unseen_stem"],
                     train_vocab=vocab)
    assert r_model["accuracy"] > r_mft["accuracy"] + 0.1
    assert r_model["unseen_word_accuracy"] > \
        r_mft["unseen_word_accuracy"] + 0.2


def test_perceptron_no_transitions_ablation_runs(splits, train):
    model = StructuredPerceptron(use_transitions=False, epochs=4).fit(train)
    result = evaluate(model.predict, splits["dev"])
    assert result["accuracy"] > 0.9


def test_perceptron_predict_empty_and_single(train):
    model = StructuredPerceptron(epochs=2).fit(train[:200])
    assert model.predict([]) == []
    assert len(model.predict(["हांव"])) == 1


def test_perceptron_top_features(train):
    model = StructuredPerceptron(epochs=3).fit(train)
    feats = model.top_features("VERB", k=5)
    assert len(feats) == 5
    assert all(isinstance(w, float) for _, w in feats)


def test_mlp_learns_and_probabilities_sum_to_one(splits, train):
    dev = [s for s, _ in splits["dev"]]
    mlp = MLPTagger(epochs=12, hidden=64, dim=512).fit(train, dev=dev)
    result = evaluate(mlp.predict, splits["dev"])
    assert result["accuracy"] > 0.85  # small-config MLP; full run in README
    probs = mlp.predict_proba(["हांव", "वता"])
    assert probs.shape == (2, len(TAGS))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert mlp.history[-1]["train_loss"] < mlp.history[0]["train_loss"]


def test_mlp_empty_input(train):
    mlp = MLPTagger(epochs=1, hidden=16, dim=128).fit(train[:100])
    assert mlp.predict([]) == []


def test_evaluate_perfect_and_zero():
    sents = [[("हांव", "PRON"), ("वता", "VERB")]]
    perfect = evaluate(lambda ws: ["PRON", "VERB"], sents,
                       train_vocab={"हांव"})
    assert perfect["accuracy"] == 1.0
    assert perfect["sentence_accuracy"] == 1.0
    assert perfect["unseen_word_accuracy"] == 1.0
    zero = evaluate(lambda ws: ["NOUN", "NOUN"], sents)
    assert zero["accuracy"] == 0.0
    assert zero["top_confusions"][0]["count"] == 1


def test_evaluate_per_tag_support_sums(splits, train):
    result = evaluate(lambda ws: ["NOUN"] * len(ws), splits["dev"])
    assert sum(v["support"] for v in result["per_tag"].values()) == \
        result["tokens"]
    assert set(result["per_tag"]) == set(TAGS)


def test_corpus_stats(splits):
    stats = corpus_stats(splits["train"])
    assert stats["sentences"] == 1500
    assert stats["tokens"] > stats["sentences"]
    assert stats["vocab_types"] > 100
    assert sum(stats["tag_counts"].values()) == stats["tokens"]
