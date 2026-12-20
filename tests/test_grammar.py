import pytest

from konkani_pos import grammar as G
from konkani_pos.lexicon import ADJECTIVES, NOUNS, VERBS


def noun(stem):
    return next(n for n in NOUNS if n.stem == stem)


def verb(stem):
    return next(v for v in VERBS if v.stem == stem)


def test_masc_o_stem_plural_and_oblique():
    ghodo = noun("घोडो")
    assert G.noun_form(ghodo, "pl", "nom") == "घोडे"
    assert G.noun_form(ghodo, "sg", "obl") == "घोड्या"
    assert G.noun_form(ghodo, "sg", "dat") == "घोड्याक"


def test_fem_i_stem_plural():
    chali = noun("चली")
    assert G.noun_form(chali, "pl", "nom") == "चल्यो"
    assert G.noun_form(chali, "sg", "dat") == "चलयेक"


def test_neuter_e_stem_plural():
    sukne = noun("सुकणें")
    assert G.noun_form(sukne, "pl", "nom") == "सुकणीं"
    assert G.noun_form(sukne, "sg", "loc").endswith("ंत")


def test_fem_consonant_plural_and_neuter_plural():
    assert G.noun_form(noun("वाट"), "pl", "nom") == "वाटो"
    assert G.noun_form(noun("घर"), "pl", "nom") == "घरां"
    assert G.noun_form(noun("घर"), "sg", "loc") == "घरांत"


def test_masc_consonant_plural_syncretic():
    assert G.noun_form(noun("मनीस"), "pl", "nom") == "मनीस"


def test_genitive_agrees_with_possessed():
    ghar = noun("घर")
    assert G.noun_form(ghar, "sg", "gen", "m", "sg").endswith("चो")
    assert G.noun_form(ghar, "sg", "gen", "f", "sg").endswith("ची")
    assert G.noun_form(ghar, "sg", "gen", "n", "pl").endswith("चीं")


def test_ergative_and_ablative_suffixes():
    assert G.noun_form(noun("मनीस"), "sg", "erg").endswith("न")
    assert G.noun_form(noun("मनीस"), "pl", "erg").endswith("नीं")
    assert G.noun_form(noun("घर"), "sg", "abl").endswith("सून")


def test_unknown_case_raises():
    with pytest.raises(ValueError):
        G.noun_form(noun("घर"), "sg", "vocative-ish")


def test_adjective_agreement():
    baro = next(a for a in ADJECTIVES if a.stem == "बरो")
    assert G.adjective_form(baro, "m", "sg") == "बरो"
    assert G.adjective_form(baro, "f", "sg") == "बरी"
    assert G.adjective_form(baro, "n", "sg") == "बरें"
    assert G.adjective_form(baro, "m", "pl") == "बरे"
    assert G.adjective_form(baro, "f", "pl") == "बर्‍यो".replace("‍", "")


def test_invariable_adjective_never_changes():
    garam = next(a for a in ADJECTIVES if a.stem == "गरम")
    for g in "mfn":
        for n in ("sg", "pl"):
            assert G.adjective_form(garam, g, n) == "गरम"


def test_verb_present_person_number():
    kar = verb("कर")
    assert G.verb_present(kar, "1", "sg") == "करतां"
    assert G.verb_present(kar, "3", "sg") == "करता"
    assert G.verb_present(kar, "3", "pl") == "करतात"


def test_verb_past_irregular_stem_agreement():
    kar = verb("कर")
    assert G.verb_past(kar, "m", "sg") == "केलो"
    assert G.verb_past(kar, "f", "sg") == "केली"
    assert G.verb_past(kar, "n", "sg") == "केलें"
    assert G.verb_past(verb("वच"), "m", "sg") == "गेलो"


def test_verb_future_and_imperative():
    kar = verb("कर")
    assert G.verb_future(kar, "3", "f", "sg") == "करतली"
    assert G.verb_future(kar, "1", "m", "sg") == "करतलों"
    assert G.verb_imperative(kar, "sg") == "कर"
    assert G.verb_imperative(kar, "pl") == "करात"


def test_verb_nonfinite_forms():
    kar = verb("कर")
    assert G.verb_infinitive(kar) == "करप"
    assert G.verb_infinitive(kar, dative=True) == "करपाक"
    assert G.verb_conjunctive(kar) == "करून"
    assert G.verb_temporal(kar) == "करतना"
    assert G.verb_conditional(kar) == "केल्यार"
    assert G.verb_negative_present(kar, "3", "sg") == "करिना"


def test_all_forms_nonempty_and_unique_cells():
    for v in VERBS:
        forms = G.all_verb_forms(v)
        assert len(forms) >= 25
        assert all(forms.values())
    for n in NOUNS:
        forms = G.all_noun_forms(n)
        assert len(forms) == 16
        assert all(forms.values())


def test_lexicon_size_and_genders():
    assert len(NOUNS) >= 180
    assert len(VERBS) >= 55
    assert {n.gender for n in NOUNS} == {"m", "f", "n"}
    assert any(v.transitive for v in VERBS)
    assert any(not v.transitive for v in VERBS)
