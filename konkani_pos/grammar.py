"""Rule-based inflection for the synthetic Konkani-like grammar.

Simplified, Konkani-inspired morphology:

* Nouns inflect for number (sg/pl) and case.  Case is realised either as a
  bound suffix on the oblique stem (dative ``-क/-आंक``, locative ``-त``,
  instrumental/ergative ``-न/-नीं``, ablative ``-सून``, genitive
  ``-चो/-ची/-चें`` agreeing with the possessed noun) or by a following
  postposition (ADP) on the oblique stem.
* Adjectives ending in ``-ो`` agree in gender/number with their noun
  (``बरो/बरी/बरें/बरे/बऱ्यो/बरीं``); invariable adjectives do not.
* Verbs inflect for tense/aspect with gender-number (and partly person)
  agreement: present ``-ता/-तात``, past participle ``-लो/-ली/-लें...``
  (with a list of irregular past stems), future ``-तलो/-तली...``,
  imperative, infinitive ``-प/-पाक``, conjunctive participle ``-न``
  (``करून``), temporal ``-तना`` and conditional ``-ल्यार``.

The syncretisms are deliberate and realistic: e.g. masculine past ``-लो``,
masculine adjective ``-ो``, masculine noun ``-ो`` and genitive ``-चो`` all
share surface endings, which is exactly what makes the tagging task
non-trivial for unseen stems.
"""

from __future__ import annotations

from .lexicon import AdjStem, NounStem, VerbStem

GENDERS = ("m", "f", "n")
NUMBERS = ("sg", "pl")
CASES = ("nom", "dat", "loc", "ins", "abl", "gen", "erg", "obl")


def _strip_final(stem: str, endings: tuple) -> str:
    for e in endings:
        if stem.endswith(e):
            return stem[: -len(e)]
    return stem


def noun_oblique(noun: NounStem, number: str) -> str:
    """Oblique stem (base for case suffixes / postpositions)."""
    s, g = noun.stem, noun.gender
    if number == "sg":
        if s.endswith("ो"):
            return s[:-1] + "्या"         # घोडो -> घोड्या
        if s.endswith("ी"):
            return s[:-1] + "ये"          # चली -> चलये
        if s.endswith("ें"):
            return s[:-2] + "्या"         # सुकणें -> सुकण्या
        if s.endswith("ा"):
            return s + "य"                # शाळा -> शाळाय (simplified)
        return s + "ा"                    # घर -> घरा, बायल -> बायला
    # plural oblique
    if s.endswith("ो"):
        return s[:-1] + "्यां"
    if s.endswith("ी"):
        return s[:-1] + "यां"
    if s.endswith("ें"):
        return s[:-2] + "्यां"
    return s + "ां"


def noun_form(noun: NounStem, number: str = "sg", case: str = "nom",
              poss_gender: str = "m", poss_number: str = "sg") -> str:
    """Inflected noun form for (number, case).

    ``poss_gender``/``poss_number`` only matter for the genitive, whose
    suffix agrees with the possessed noun.
    """
    s = noun.stem
    if case == "nom":
        if number == "sg":
            return s
        if s.endswith("ो"):
            return s[:-1] + "े"           # घोडो -> घोडे
        if s.endswith("ी"):
            return s[:-1] + "्यो"         # चली -> चल्यो
        if s.endswith("ें"):
            return s[:-2] + "ीं"          # सुकणें -> सुकणीं
        if noun.gender == "f":
            return s + "ो"                # वाट -> वाटो, बायल -> बायलो
        if noun.gender == "n":
            return s + "ां"               # घर -> घरां
        return s                          # masc consonant stem: syncretic
    obl = noun_oblique(noun, number)
    if case == "obl":
        return obl
    if case == "dat":
        return obl + "क" if number == "sg" else obl[:-1] + "क" \
            if obl.endswith("ां") else obl + "क"
    if case == "loc":
        return obl + "ंत" if not obl.endswith("ं") else obl + "त"
    if case == "ins" or case == "erg":
        return obl + "न" if number == "sg" else obl + "नीं"
    if case == "abl":
        return obl + "सून"
    if case == "gen":
        suf = {("m", "sg"): "चो", ("f", "sg"): "ची", ("n", "sg"): "चें",
               ("m", "pl"): "चे", ("f", "pl"): "च्यो", ("n", "pl"): "चीं"}
        return obl + suf[(poss_gender, poss_number)]
    raise ValueError(f"unknown case {case!r}")


def adjective_form(adj: AdjStem, gender: str, number: str,
                   oblique: bool = False) -> str:
    """Agreeing adjective form; invariable adjectives never change."""
    if not adj.inflecting:
        return adj.stem
    base = adj.stem[:-1] if adj.stem.endswith("ो") else adj.stem
    if oblique:
        return base + ("्या" if number == "sg" else "्यां")
    endings = {("m", "sg"): "ो", ("f", "sg"): "ी", ("n", "sg"): "ें",
               ("m", "pl"): "े", ("f", "pl"): "्यो", ("n", "pl"): "ीं"}
    return base + endings[(gender, number)]


def genitive_pronoun_form(base_masc: str, gender: str, number: str) -> str:
    """म्हजो -> म्हजी / म्हजें / म्हजे ... (agreeing possessive pronoun)."""
    stem = base_masc[:-1] if base_masc.endswith("ो") else base_masc
    endings = {("m", "sg"): "ो", ("f", "sg"): "ी", ("n", "sg"): "ें",
               ("m", "pl"): "े", ("f", "pl"): "्यो", ("n", "pl"): "ीं"}
    return stem + endings[(gender, number)]


# --------------------------------------------------------------------------
# Verbs
# --------------------------------------------------------------------------
def verb_present(verb: VerbStem, person: str, number: str) -> str:
    if number == "pl":
        return verb.stem + "तात"
    if person == "1":
        return verb.stem + "तां"
    return verb.stem + "ता"


def verb_past(verb: VerbStem, gender: str, number: str) -> str:
    base = verb.past_stem or (verb.stem + "ल")
    endings = {("m", "sg"): "ो", ("f", "sg"): "ी", ("n", "sg"): "ें",
               ("m", "pl"): "े", ("f", "pl"): "्यो", ("n", "pl"): "ीं"}
    return base + endings[(gender, number)]


def verb_future(verb: VerbStem, person: str, gender: str, number: str) -> str:
    if person == "1" and number == "sg":
        return verb.stem + "तलों" if gender == "m" else verb.stem + "तलीं"
    endings = {("m", "sg"): "तलो", ("f", "sg"): "तली", ("n", "sg"): "तलें",
               ("m", "pl"): "तले", ("f", "pl"): "तल्यो", ("n", "pl"): "तलीं"}
    return verb.stem + endings[(gender, number)]


def verb_imperative(verb: VerbStem, number: str) -> str:
    return verb.stem if number == "sg" else verb.stem + "ात"


def verb_infinitive(verb: VerbStem, dative: bool = False) -> str:
    return verb.stem + ("पाक" if dative else "प")


def verb_conjunctive(verb: VerbStem) -> str:
    """करून / खावन / वचून style conjunctive participle."""
    s = verb.stem
    if s.endswith(("ा", "ी", "ू")):
        return s + "वन"
    return s + "ून"


def verb_temporal(verb: VerbStem) -> str:
    """करतना 'while doing'."""
    return verb.stem + "तना"


def verb_conditional(verb: VerbStem) -> str:
    """केल्यार 'if (one) does'."""
    base = verb.past_stem or (verb.stem + "ल")
    return base + "्यार"


def verb_negative_present(verb: VerbStem, person: str, number: str) -> str:
    """करिना / करिनात style negated present (single token)."""
    return verb.stem + ("िनात" if number == "pl" else "िना")


def verb_progressive(verb: VerbStem, gender: str, number: str) -> str:
    """करत + auxiliary is two tokens; this is the participle half."""
    endings = {("m", "sg"): "त", ("f", "sg"): "त", ("n", "sg"): "त",
               ("m", "pl"): "त", ("f", "pl"): "त", ("n", "pl"): "त"}
    return verb.stem + endings[(gender, number)]


def all_verb_forms(verb: VerbStem) -> dict:
    """Every generated form of a verb, keyed by a readable cell name."""
    forms = {}
    for person in ("1", "2", "3"):
        for number in NUMBERS:
            forms[f"pres.{person}{number}"] = verb_present(verb, person, number)
            forms[f"negpres.{person}{number}"] = verb_negative_present(
                verb, person, number)
    for gender in GENDERS:
        for number in NUMBERS:
            forms[f"past.{gender}.{number}"] = verb_past(verb, gender, number)
            forms[f"fut.3{number}.{gender}"] = verb_future(
                verb, "3", gender, number)
    forms["imp.sg"] = verb_imperative(verb, "sg")
    forms["imp.pl"] = verb_imperative(verb, "pl")
    forms["inf"] = verb_infinitive(verb)
    forms["inf.dat"] = verb_infinitive(verb, dative=True)
    forms["conj"] = verb_conjunctive(verb)
    forms["temporal"] = verb_temporal(verb)
    forms["conditional"] = verb_conditional(verb)
    forms["progressive"] = verb_progressive(verb, "m", "sg")
    return forms


def all_noun_forms(noun: NounStem) -> dict:
    forms = {}
    for number in NUMBERS:
        for case in CASES:
            forms[f"{case}.{number}"] = noun_form(noun, number, case)
    return forms
