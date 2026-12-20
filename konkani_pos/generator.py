"""Synthetic sentence generator: template grammar over the lexicon.

Every sentence is produced by an explicit template (SOV with word-order
variation, ergative past transitives, genitive NPs, postpositional phrases,
infinitive complements, questions, negation, ...).  Two held-out
conditions are supported:

* **Unseen stems** -- content-word stems (nouns, verbs, adjectives) are
  partitioned; the unseen-stem test set uses only stems never seen in
  training.  Closed-class words (pronouns, postpositions, ...) are shared,
  as they would be in a real low-resource setting.
* **Unseen templates** -- five template families (relative clause,
  conditional, clause coordination, comparative, quotative) never occur in
  training; the unseen-template test set uses seen stems inside them.

A small amount of orthographic noise (dropped anusvara, long/short vowel
swaps) is applied to surface forms, labels unchanged, to imitate spelling
variation in real Devanagari text.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from . import grammar as G
from .lexicon import (
    ADJECTIVES, ADVERBS, AUX_FORMS, CONJUNCTIONS, DETERMINERS,
    DETERMINERS_DISTAL, INTERJECTIONS, MODALS, NOUNS, NUMERALS,
    PARTICLES, POSTPOSITIONS, PROPN_PERSON, PROPN_PLACE, PRONOUNS_DAT,
    PRONOUNS_ERG, PRONOUNS_GEN, PRONOUNS_NOM, VERBS, WH_WORDS,
    AdjStem, NounStem, VerbStem,
)

Token = tuple  # (word, tag)
Sentence = list


@dataclass
class Pools:
    nouns: list
    verbs: list
    adjectives: list
    propn_person: list = field(default_factory=lambda: list(PROPN_PERSON))
    propn_place: list = field(default_factory=lambda: list(PROPN_PLACE))

    def nouns_by_sem(self, sems) -> list:
        return [n for n in self.nouns if n.sem in sems]


def split_pools(seed: int = 7, unseen_frac: float = 0.25):
    """Partition content stems into (seen, unseen) pools, deterministically."""
    rng = random.Random(seed)

    def part(items):
        items = list(items)
        rng.shuffle(items)
        k = max(1, int(round(len(items) * unseen_frac)))
        return items[k:], items[:k]

    n_seen, n_unseen = part(NOUNS)
    v_seen, v_unseen = part(VERBS)
    a_seen, a_unseen = part(ADJECTIVES)
    seen = Pools(n_seen, v_seen, a_seen)
    unseen = Pools(n_unseen, v_unseen, a_unseen)
    return seen, unseen


# --------------------------------------------------------------------------
# NP / VP builders.  Each returns (tokens, gender, number, person).
# --------------------------------------------------------------------------
def _adj_tokens(rng, pools, gender, number, oblique=False, p=0.45):
    if rng.random() > p:
        return []
    adj = rng.choice(pools.adjectives)
    return [(G.adjective_form(adj, gender, number, oblique), "ADJ")]


def noun_np(rng, pools, noun=None, case="nom", number=None,
            poss_gender="m", poss_number="sg", det_p=0.45, adj_p=0.55,
            num_p=0.12):
    noun = noun or rng.choice(pools.nouns)
    number = number or ("pl" if rng.random() < 0.3 else "sg")
    if case == "nom" and rng.random() < num_p:
        number = "pl"
        toks = [(rng.choice(NUMERALS[1:]), "NUM")]
        toks += _adj_tokens(rng, pools, noun.gender, number, p=adj_p)
        toks.append((G.noun_form(noun, number, case), "NOUN"))
        return toks, noun.gender, number, "3"
    toks = []
    if rng.random() < det_p and case in ("nom", "dat"):
        table = DETERMINERS if rng.random() < 0.6 else DETERMINERS_DISTAL
        toks.append((table[(noun.gender, number)], "DET"))
    toks += _adj_tokens(rng, pools, noun.gender, number,
                        oblique=(case != "nom"), p=adj_p)
    toks.append((G.noun_form(noun, number, case, poss_gender, poss_number),
                  "NOUN"))
    return toks, noun.gender, number, "3"


def pronoun_np(rng, case="nom", person=None, number=None, gender=None):
    person = person or rng.choice(["1", "2", "3", "3"])
    number = number or ("pl" if rng.random() < 0.3 else "sg")
    gender = gender or rng.choice(["m", "f", "n"] if person == "3"
                                   else ["m", "f"])
    if case == "nom":
        word = PRONOUNS_NOM[(person, number, gender)]
    elif case == "dat":
        key = (person, number) if (person, number) in PRONOUNS_DAT \
            else (person, number, gender)
        word = PRONOUNS_DAT[key]
    elif case == "erg":
        key = (person, number) if (person, number) in PRONOUNS_ERG \
            else (person, number, gender)
        word = PRONOUNS_ERG[key]
    else:
        raise ValueError(case)
    return [(word, "PRON")], gender, number, person


def propn_np(rng, pools, case="nom", place=False):
    name = rng.choice(pools.propn_place if place else pools.propn_person)
    if case == "dat":
        word = name + "क"
    elif case == "erg":
        word = name + "न"
    elif case == "gen":
        word = name + "चो"
    elif case == "loc":
        word = name + "त"
    else:
        word = name
    return [(word, "PROPN")], ("n" if place else rng.choice(["m", "f"])), \
        "sg", "3"


def subject_np(rng, pools, case="nom", sems=("person", "animal")):
    r = rng.random()
    if r < 0.38:
        return pronoun_np(rng, case=case)
    if r < 0.52 and case in ("nom", "erg", "dat"):
        return propn_np(rng, pools, case=case)
    cands = pools.nouns_by_sem(sems) or pools.nouns
    noun = rng.choice(cands)
    return noun_np(rng, pools, noun=noun, case=case)


def object_np(rng, pools, verb: VerbStem, case="nom"):
    sems = verb.obj_sem or ("object", "food", "abstract")
    cands = pools.nouns_by_sem(sems) or pools.nouns
    noun = rng.choice(cands)
    # animate / definite objects take dative-accusative marking
    if case == "nom" and (noun.animate or rng.random() < 0.25):
        case = "dat"
    return noun_np(rng, pools, noun=noun, case=case)


def pp(rng, pools):
    """Postpositional phrase: oblique noun + ADP (or locative suffix)."""
    noun = rng.choice(pools.nouns_by_sem(("place", "object", "nature",
                                          "person")) or pools.nouns)
    number = "pl" if rng.random() < 0.2 else "sg"
    if rng.random() < 0.3:
        return [(G.noun_form(noun, number, "loc"), "NOUN")]
    postp = rng.choice(POSTPOSITIONS)
    return [(G.noun_form(noun, number, "obl"), "NOUN"), (postp, "ADP")]


def adverb(rng):
    return [(rng.choice(ADVERBS), "ADV")]


def maybe(rng, p, fn):
    return fn() if rng.random() < p else []


def _order(rng, subj, obj, verb_toks, extra=()):
    """SOV canonical, with OSV / SVO variation; extras float pre-verbally."""
    extra = list(extra)
    r = rng.random()
    if obj and r < 0.15:
        return obj + subj + extra + verb_toks          # OSV topicalised
    if obj and r < 0.25:
        return subj + verb_toks + obj                  # SVO
    return subj + extra + obj + verb_toks              # SOV


# --------------------------------------------------------------------------
# Templates (training families)
# --------------------------------------------------------------------------
def t_present(rng, pools):
    verb = rng.choice([v for v in pools.verbs if v.transitive]
                      if rng.random() < 0.6 else pools.verbs)
    subj, g, num, person = subject_np(rng, pools)
    obj = []
    if verb.transitive:
        obj, _, _, _ = object_np(rng, pools, verb)
    extra = maybe(rng, 0.5, lambda: adverb(rng)) + \
        maybe(rng, 0.4, lambda: pp(rng, pools))
    vt = [(G.verb_present(verb, person, num), "VERB")]
    return _order(rng, subj, obj, vt, extra)


def t_past_transitive(rng, pools):
    """Ergative subject; past participle agrees with the object."""
    verb = rng.choice([v for v in pools.verbs if v.transitive])
    subj, _, _, _ = subject_np(rng, pools, case="erg")
    obj, og, onum, _ = object_np(rng, pools, verb)
    extra = maybe(rng, 0.45, lambda: adverb(rng)) + maybe(rng, 0.3, lambda: pp(rng, pools))
    vt = [(G.verb_past(verb, og, onum), "VERB")]
    return _order(rng, subj, obj, vt, extra)


def t_past_intransitive(rng, pools):
    verb = rng.choice([v for v in pools.verbs if not v.transitive])
    subj, g, num, _ = subject_np(rng, pools)
    extra = maybe(rng, 0.3, lambda: pp(rng, pools)) + \
        maybe(rng, 0.25, lambda: adverb(rng))
    return subj + extra + [(G.verb_past(verb, g, num), "VERB")]


def t_future(rng, pools):
    verb = rng.choice(pools.verbs)
    subj, g, num, person = subject_np(rng, pools)
    obj = []
    if verb.transitive:
        obj, _, _, _ = object_np(rng, pools, verb)
    extra = maybe(rng, 0.4, lambda: [("फाल्यां", "ADV")])
    vt = [(G.verb_future(verb, person, g, num), "VERB")]
    return _order(rng, subj, obj, vt, extra)


def t_progressive(rng, pools):
    verb = rng.choice(pools.verbs)
    subj, g, num, person = subject_np(rng, pools)
    obj = []
    if verb.transitive:
        obj, _, _, _ = object_np(rng, pools, verb)
    aux = AUX_FORMS[("pres", person, num)]
    vt = [(G.verb_progressive(verb, g, num), "VERB"), (aux, "AUX")]
    return _order(rng, subj, obj, vt)


def t_copular_adj(rng, pools):
    subj, g, num, person = subject_np(
        rng, pools, sems=("person", "animal", "place", "object", "nature"))
    adj = rng.choice(pools.adjectives)
    toks = subj + [(G.adjective_form(adj, g, num), "ADJ")]
    if rng.random() < 0.75:
        toks.append((AUX_FORMS[("pres", person, num)], "AUX"))
    else:
        toks.append((AUX_FORMS[("past", g, num)], "AUX"))
    return toks


def t_existential(rng, pools):
    place = rng.choice(pools.nouns_by_sem(("place",)) or pools.nouns)
    loc = [(G.noun_form(place, "sg", "loc"), "NOUN")]
    noun = rng.choice(pools.nouns)
    num = "pl" if rng.random() < 0.3 else "sg"
    subj, g, num, _ = noun_np(rng, pools, noun=noun, number=num)
    if rng.random() < 0.18:  # negative existential: ना as AUX
        return loc + [("कोण", "PRON"), ("ना", "AUX")]
    return loc + subj + [(AUX_FORMS[("pres", "3", num)], "AUX")]


def t_genitive_np(rng, pools):
    head = rng.choice(pools.nouns)
    hnum = "pl" if rng.random() < 0.25 else "sg"
    if rng.random() < 0.5:
        person = rng.choice(["1", "2", "3"])
        pnum = "pl" if rng.random() < 0.3 else "sg"
        pg = rng.choice(["m", "f"]) if person == "3" else "m"
        key = (person, pnum) if (person, pnum) in PRONOUNS_GEN \
            else (person, pnum, pg)
        poss = [(G.genitive_pronoun_form(PRONOUNS_GEN[key], head.gender,
                                         hnum), "PRON")]
    else:
        owner = rng.choice(pools.nouns_by_sem(("person",)) or pools.nouns)
        poss = [(G.noun_form(owner, "sg", "gen", head.gender, hnum), "NOUN")]
    subj = poss + _adj_tokens(rng, pools, head.gender, hnum, p=0.3) + \
        [(G.noun_form(head, hnum, "nom"), "NOUN")]
    adj = rng.choice(pools.adjectives)
    return subj + [(G.adjective_form(adj, head.gender, hnum), "ADJ"),
                   (AUX_FORMS[("pres", "3", hnum)], "AUX")]


def t_ditransitive(rng, pools):
    verb = rng.choice([v for v in pools.verbs
                       if v.stem in ("दी", "धाड", "सांग", "शिकय")] or
                      [v for v in pools.verbs if v.transitive])
    subj, _, _, _ = subject_np(rng, pools, case="erg")
    recip, _, _, _ = subject_np(rng, pools, case="dat")
    obj, og, onum, _ = object_np(rng, pools, verb)
    return subj + recip + obj + [(G.verb_past(verb, og, onum), "VERB")]


def t_imperative(rng, pools):
    verb = rng.choice(pools.verbs)
    num = "pl" if rng.random() < 0.35 else "sg"
    toks = []
    if rng.random() < 0.3:
        toks += [(rng.choice(INTERJECTIONS), "INTJ")]
    if rng.random() < 0.4:
        toks += pronoun_np(rng, person="2", number=num)[0]
    if verb.transitive:
        obj, _, _, _ = object_np(rng, pools, verb)
        toks += obj
    toks.append((G.verb_imperative(verb, num), "VERB"))
    if rng.random() < 0.25:
        toks.append((rng.choice(["च", "य"]), "PART"))
    return toks


def t_question_wh(rng, pools):
    wh, tag = rng.choice(list(WH_WORDS.items()))
    verb = rng.choice(pools.verbs)
    subj, g, num, person = subject_np(rng, pools)
    vt = [(G.verb_present(verb, person, num), "VERB")]
    if wh in ("कोण", "कितें"):
        return [(wh, tag)] + vt
    obj = []
    if verb.transitive:
        obj, _, _, _ = object_np(rng, pools, verb)
    return [(wh, tag)] + subj + obj + vt


def t_question_yesno(rng, pools):
    sent = t_present(rng, pools)
    if rng.random() < 0.6:
        sent = sent + [("काय", "PART")]
    return sent


def t_negation(rng, pools):
    verb = rng.choice(pools.verbs)
    subj, g, num, person = subject_np(rng, pools)
    obj = []
    if verb.transitive:
        obj, _, _, _ = object_np(rng, pools, verb)
    if rng.random() < 0.55:
        vt = [(G.verb_negative_present(verb, person, num), "VERB")]
    else:
        vt = [(G.verb_present(verb, person, num), "VERB"), ("ना", "PART")]
    return _order(rng, subj, obj, vt)


def t_infinitive_modal(rng, pools):
    verb = rng.choice(pools.verbs)
    subj, g, num, person = subject_np(rng, pools)
    obj = []
    if verb.transitive and rng.random() < 0.7:
        obj, _, _, _ = object_np(rng, pools, verb)
    modal = rng.choice(MODALS)
    return subj + obj + [(G.verb_infinitive(verb, dative=True), "VERB"),
                         (modal, "AUX")]


def t_infinitive_subject(rng, pools):
    """Verbal noun as subject: करप बरें आसा (infinitive tagged NOUN)."""
    verb = rng.choice(pools.verbs)
    adj = rng.choice(pools.adjectives)
    return [(G.verb_infinitive(verb), "NOUN"),
            (G.adjective_form(adj, "n", "sg"), "ADJ"),
            (AUX_FORMS[("pres", "3", "sg")], "AUX")]


def t_conjunctive(rng, pools):
    v1, v2 = rng.sample(pools.verbs, 2)
    subj, g, num, person = subject_np(rng, pools)
    obj = []
    if v2.transitive:
        obj, _, _, _ = object_np(rng, pools, v2)
    return subj + [(G.verb_conjunctive(v1), "VERB")] + obj + \
        [(G.verb_present(v2, person, num), "VERB")]


def t_temporal(rng, pools):
    v1, v2 = rng.sample(pools.verbs, 2)
    subj, g, num, person = subject_np(rng, pools)
    return [(G.verb_temporal(v1), "VERB")] + subj + \
        [(G.verb_past(v2, g, num), "VERB")]


def t_coordination_np(rng, pools):
    n1 = rng.choice(pools.nouns_by_sem(("person",)) or pools.nouns)
    n2 = rng.choice(pools.nouns_by_sem(("person",)) or pools.nouns)
    verb = rng.choice([v for v in pools.verbs if not v.transitive])
    subj = [(G.noun_form(n1, "sg", "nom"), "NOUN"), ("आनी", "CONJ"),
            (G.noun_form(n2, "sg", "nom"), "NOUN")]
    return subj + [(G.verb_present(verb, "3", "pl"), "VERB")]


def t_demonstrative_pronoun(rng, pools):
    """हो/ती/तें standing alone as pronoun (vs DET before a noun)."""
    g = rng.choice(["m", "f", "n"])
    num = "pl" if rng.random() < 0.3 else "sg"
    table = DETERMINERS if rng.random() < 0.6 else DETERMINERS_DISTAL
    subj = [(table[(g, num)], "PRON")]
    adj = rng.choice(pools.adjectives)
    return subj + [(G.adjective_form(adj, g, num), "ADJ"),
                   (AUX_FORMS[("pres", "3", num)], "AUX")]


def t_particle_focus(rng, pools):
    sent = t_present(rng, pools)
    part = rng.choice(["फकत", "लेगीत", "च"])
    pos = rng.randrange(1, len(sent))
    return sent[:pos] + [(part, "PART" if part != "फकत" or
                           rng.random() < 0.5 else "ADV")] + sent[pos:]


def t_interjection(rng, pools):
    if rng.random() < 0.5:
        return [(rng.choice(INTERJECTIONS), "INTJ")] + t_present(rng, pools)
    return [("वा", "INTJ")] + t_copular_adj(rng, pools)


def t_pp_adjunct(rng, pools):
    verb = rng.choice([v for v in pools.verbs if not v.transitive])
    subj, g, num, person = subject_np(rng, pools)
    return subj + pp(rng, pools) + [(G.verb_present(verb, person, num),
                                     "VERB")]


def t_adverbial_bare(rng, pools):
    """Bare वयर/भितर/... as ADV (same surface as postpositions)."""
    verb = rng.choice([v for v in pools.verbs if not v.transitive])
    subj, g, num, person = subject_np(rng, pools)
    adv = rng.choice(["वयर", "सकयल", "भितर", "भायर", "मुखार", "लागीं"])
    return subj + [(adv, "ADV")] + [(G.verb_past(verb, g, num), "VERB")]


def t_purpose(rng, pools):
    v1 = rng.choice(pools.verbs)
    go = rng.choice([v for v in pools.verbs if v.stem in ("वच", "ये")] or
                    pools.verbs)
    subj, g, num, person = subject_np(rng, pools)
    return subj + [(G.verb_infinitive(v1, dative=True), "VERB"),
                   (G.verb_past(go, g, num), "VERB")]


TRAIN_TEMPLATES = {
    "present": t_present, "past_transitive": t_past_transitive,
    "past_intransitive": t_past_intransitive, "future": t_future,
    "progressive": t_progressive, "copular_adj": t_copular_adj,
    "existential": t_existential, "genitive_np": t_genitive_np,
    "ditransitive": t_ditransitive, "imperative": t_imperative,
    "question_wh": t_question_wh, "question_yesno": t_question_yesno,
    "negation": t_negation, "infinitive_modal": t_infinitive_modal,
    "infinitive_subject": t_infinitive_subject,
    "conjunctive": t_conjunctive, "temporal": t_temporal,
    "coordination_np": t_coordination_np,
    "demonstrative_pronoun": t_demonstrative_pronoun,
    "particle_focus": t_particle_focus, "interjection": t_interjection,
    "pp_adjunct": t_pp_adjunct, "adverbial_bare": t_adverbial_bare,
    "purpose": t_purpose,
}
_TEMPLATE_WEIGHTS = {
    "present": 14, "past_transitive": 10, "past_intransitive": 8,
    "future": 8, "progressive": 6, "copular_adj": 8, "existential": 5,
    "genitive_np": 6, "ditransitive": 5, "imperative": 5,
    "question_wh": 5, "question_yesno": 4, "negation": 6,
    "infinitive_modal": 5, "infinitive_subject": 3, "conjunctive": 5,
    "temporal": 4, "coordination_np": 4, "demonstrative_pronoun": 4,
    "particle_focus": 4, "interjection": 3, "pp_adjunct": 6,
    "adverbial_bare": 4, "purpose": 4,
}


# --------------------------------------------------------------------------
# Held-out template families (never in training)
# --------------------------------------------------------------------------
def t_relative(rng, pools):
    noun = rng.choice(pools.nouns_by_sem(("person", "animal")) or pools.nouns)
    v1 = rng.choice([v for v in pools.verbs if not v.transitive])
    v2 = rng.choice(pools.verbs)
    rel = {"m": "जो", "f": "जी", "n": "जें"}[noun.gender]
    corr = DETERMINERS_DISTAL[(noun.gender, "sg")]
    toks = [(rel, "PRON"), (G.noun_form(noun, "sg", "nom"), "NOUN"),
            (G.verb_present(v1, "3", "sg"), "VERB"),
            (corr, "PRON")]
    obj = []
    if v2.transitive:
        obj, _, _, _ = object_np(rng, pools, v2)
    return toks + obj + [(G.verb_present(v2, "3", "sg"), "VERB")]


def t_conditional(rng, pools):
    v1, v2 = rng.sample(pools.verbs, 2)
    subj, g, num, person = subject_np(rng, pools)
    return [("जर", "CONJ")] + subj + [(G.verb_conditional(v1), "VERB"),
                                       ("तर", "CONJ"),
                                       (G.verb_future(v2, person, g, num),
                                        "VERB")]


def t_clause_coordination(rng, pools):
    left = t_present(rng, pools)
    right = t_present(rng, pools)
    conj = rng.choice(["आनी", "पूण", "वा"])
    return left + [(conj, "CONJ")] + right


def t_comparative(rng, pools):
    n1 = rng.choice(pools.nouns)
    n2 = rng.choice(pools.nouns)
    adj = rng.choice(pools.adjectives)
    return [(G.noun_form(n1, "sg", "nom"), "NOUN"),
            (G.noun_form(n2, "sg", "obl"), "NOUN"), ("पेक्षा", "ADP"),
            ("चड", "ADV"),
            (G.adjective_form(adj, n1.gender, "sg"), "ADJ"),
            (AUX_FORMS[("pres", "3", "sg")], "AUX")]


def t_quotative(rng, pools):
    subj, g, num, person = subject_np(rng, pools, case="erg")
    inner = t_present(rng, pools)
    say = rng.choice([v for v in pools.verbs if v.stem == "सांग"] or
                     [v for v in pools.verbs if v.transitive])
    return subj + inner + [("म्हण", "PART"),
                           (G.verb_past(say, "n", "sg"), "VERB")]


HELDOUT_TEMPLATES = {
    "relative": t_relative, "conditional": t_conditional,
    "clause_coordination": t_clause_coordination,
    "comparative": t_comparative, "quotative": t_quotative,
}

# --------------------------------------------------------------------------
# Orthographic noise + corpus assembly
# --------------------------------------------------------------------------
_NOISE_SUBS = [("ी", "ि"), ("ू", "ु"), ("ें", "े"), ("ां", "ा"), ("ं", "")]


def apply_noise(word: str, rng: random.Random) -> str:
    subs = [(a, b) for a, b in _NOISE_SUBS if a in word]
    if not subs:
        return word
    a, b = rng.choice(subs)
    return word.replace(a, b, 1)


def generate(n: int, pools: Pools, seed: int, templates: dict = None,
             noise_p: float = 0.025):
    """Return list of (sentence, template_name)."""
    rng = random.Random(seed)
    templates = templates or TRAIN_TEMPLATES
    names = list(templates)
    if templates is TRAIN_TEMPLATES:
        weights = [_TEMPLATE_WEIGHTS[name] for name in names]
    else:
        weights = None
    out = []
    for _ in range(n):
        name = rng.choices(names, weights=weights)[0]
        sent = templates[name](rng, pools)
        sent = [(apply_noise(w, rng) if rng.random() < noise_p else w, t)
                for (w, t) in sent]
        out.append((sent, name))
    return out


def make_splits(seed: int = 7, n_train: int = 6000, n_dev: int = 1000,
                n_test_stem: int = 1500, n_test_template: int = 1000):
    """Train/dev (seen stems+templates), unseen-stem test, unseen-template."""
    seen, unseen = split_pools(seed=seed)
    return {
        "train": generate(n_train, seen, seed + 1),
        "dev": generate(n_dev, seen, seed + 2),
        "test_unseen_stem": generate(n_test_stem, unseen, seed + 3),
        "test_unseen_template": generate(n_test_template, seen, seed + 4,
                                         templates=HELDOUT_TEMPLATES),
        "seen_pools": seen, "unseen_pools": unseen,
    }
