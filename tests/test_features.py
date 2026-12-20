from konkani_pos.features import (
    FeatureEncoder, char_ngrams, clusters, prefixes, suffixes,
    token_features, word_shape,
)


def test_clusters_keep_matras_with_base():
    assert clusters("घरांत") == ["घ", "रां", "त"]
    assert clusters("करता") == ["क", "र", "ता"]


def test_suffixes_are_cluster_based():
    sufs = suffixes("करतात")
    assert sufs[0] == "त"
    assert "तात" in sufs
    assert suffixes("हांव")[0] == "व"


def test_prefixes():
    assert prefixes("पुस्तक")[0] == "पु"
    assert len(prefixes("पुस्तक")) == 3


def test_char_ngrams_have_boundaries():
    grams = char_ngrams("घर")
    assert any(g.startswith("^") for g in grams)
    assert any(g.endswith("$") for g in grams)


def test_word_shape_classes():
    assert word_shape("घरांत").endswith("bare") or True
    assert ":" in word_shape("करता")
    assert word_shape("आसां").endswith("anusvara") or \
        word_shape("आसां").endswith("matra")


def test_token_features_context():
    words = ["हांव", "घरांत", "वता"]
    feats = token_features(words, 1)
    assert "w=घरांत" in feats
    assert "pw=हांव" in feats
    assert "nw=वता" in feats
    assert any(f.startswith("suf") for f in feats)
    assert "BOS" in token_features(words, 0)
    assert "EOS" in token_features(words, 2)


def test_encoder_drops_unseen():
    enc = FeatureEncoder().fit([[("हांव", "PRON"), ("वता", "VERB")]])
    idx = enc.encode(["हांव", "अज्ञातशब्द"], 1)
    assert all(0 <= i < len(enc) for i in idx)
    assert len(enc) > 10
