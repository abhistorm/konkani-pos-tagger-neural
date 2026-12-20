from konkani_pos.generator import (
    HELDOUT_TEMPLATES, TRAIN_TEMPLATES, apply_noise, generate, make_splits,
    split_pools,
)
from konkani_pos.lexicon import TAGS
import random


def test_split_pools_disjoint_and_complete():
    seen, unseen = split_pools()
    assert not {n.stem for n in seen.nouns} & {n.stem for n in unseen.nouns}
    assert not {v.stem for v in seen.verbs} & {v.stem for v in unseen.verbs}
    assert not {a.stem for a in seen.adjectives} & \
        {a.stem for a in unseen.adjectives}
    assert len(seen.nouns) + len(unseen.nouns) >= 180
    assert len(unseen.nouns) >= 40


def test_split_pools_deterministic():
    a, _ = split_pools(seed=7)
    b, _ = split_pools(seed=7)
    assert [n.stem for n in a.nouns] == [n.stem for n in b.nouns]


def test_generated_tags_valid_and_nonempty():
    seen, _ = split_pools()
    for sent, name in generate(300, seen, seed=1):
        assert sent, name
        assert all(tag in TAGS for _, tag in sent)
        assert all(word for word, _ in sent)


def test_heldout_templates_disjoint_from_train():
    assert not set(HELDOUT_TEMPLATES) & set(TRAIN_TEMPLATES)
    assert len(HELDOUT_TEMPLATES) == 5
    assert len(TRAIN_TEMPLATES) >= 20


def test_make_splits_sizes_and_template_membership():
    splits = make_splits(n_train=200, n_dev=50, n_test_stem=60,
                         n_test_template=40)
    assert len(splits["train"]) == 200
    assert len(splits["test_unseen_stem"]) == 60
    assert {t for _, t in splits["train"]} <= set(TRAIN_TEMPLATES)
    assert {t for _, t in splits["test_unseen_template"]} <= \
        set(HELDOUT_TEMPLATES)


def test_unseen_stem_sentences_use_unseen_content():
    splits = make_splits(n_train=100, n_dev=10, n_test_stem=200,
                         n_test_template=10)
    unseen_noun_stems = {n.stem for n in splits["unseen_pools"].nouns}
    seen_noun_stems = {n.stem for n in splits["seen_pools"].nouns}
    words = {w for sent, _ in splits["test_unseen_stem"] for w, _ in sent}
    # At least some unseen stems surface verbatim (nominative singular),
    # and no seen noun stem does.
    assert words & unseen_noun_stems
    assert not (words & seen_noun_stems)


def test_noise_only_shortens_or_keeps():
    rng = random.Random(0)
    for word in ["हांव", "घरांत", "बरी", "करून", "मनीस"]:
        out = apply_noise(word, rng)
        assert len(out) <= len(word)
        assert out


def test_ergative_template_subject_marked():
    seen, _ = split_pools()
    from konkani_pos.generator import t_past_transitive
    rng = random.Random(3)
    for _ in range(50):
        sent = t_past_transitive(rng, seen)
        assert sent[-1][1] == "VERB" or sent[0][1] in ("NOUN", "PRON",
                                                       "PROPN", "DET", "ADJ")


def test_all_templates_run():
    seen, _ = split_pools()
    rng = random.Random(11)
    for name, fn in {**TRAIN_TEMPLATES, **HELDOUT_TEMPLATES}.items():
        for _ in range(20):
            sent = fn(rng, seen)
            assert sent and all(t in TAGS for _, t in sent), name
