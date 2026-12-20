"""Baselines: most-frequent-tag-per-word and a hand-written suffix tagger."""

from __future__ import annotations

from collections import Counter, defaultdict

from .features import clusters
from .lexicon import ADVERBS, NUMERALS, POSTPOSITIONS


class MostFrequentTag:
    """Memorise the majority tag per word; back off to the global majority.

    This is the classic low-resource baseline: perfect on frequent closed
    class words, helpless (global-majority guess) on unseen stems.
    """

    def fit(self, sentences):
        per_word = defaultdict(Counter)
        global_counts = Counter()
        for sent in sentences:
            for w, t in sent:
                per_word[w][t] += 1
                global_counts[t] += 1
        self.table = {w: c.most_common(1)[0][0] for w, c in per_word.items()}
        self.default = global_counts.most_common(1)[0][0]
        self.vocab = set(self.table)
        return self

    def predict(self, words):
        return [self.table.get(w, self.default) for w in words]


# Ordered (suffix, tag) rules, longest / most specific first.  Written from
# the inflection tables in grammar.py, i.e. what a linguist with the grammar
# but no corpus could do.
_SUFFIX_RULES = [
    ("तल्यो", "VERB"), ("तलीं", "VERB"), ("तलो", "VERB"), ("तली", "VERB"),
    ("तलें", "VERB"), ("तले", "VERB"), ("तलों", "VERB"),
    ("तात", "VERB"), ("तां", "VERB"), ("तना", "VERB"), ("िनात", "VERB"),
    ("िना", "VERB"), ("पाक", "VERB"), ("्यार", "VERB"),
    ("आशिल्लो", "AUX"), ("आशिल्ली", "AUX"), ("आशिल्लें", "AUX"),
    ("जातलो", "AUX"), ("जातली", "AUX"), ("जातलें", "AUX"),
    ("आसात", "AUX"), ("आसा", "AUX"), ("आसां", "AUX"),
    ("च्यो", "NOUN"), ("चीं", "NOUN"), ("चो", "NOUN"), ("ची", "NOUN"),
    ("चें", "NOUN"), ("चे", "NOUN"),
    ("सून", "NOUN"), ("ंत", "NOUN"), ("नीं", "NOUN"),
    ("ल्यो", "VERB"), ("लीं", "VERB"), ("लो", "VERB"), ("ली", "VERB"),
    ("लें", "VERB"), ("ले", "VERB"),
    ("ता", "VERB"), ("त", "VERB"),
    ("प", "NOUN"),                      # bare infinitive as verbal noun
    ("क", "NOUN"), ("न", "NOUN"),
    ("यो", "NOUN"), ("ीं", "NOUN"), ("े", "NOUN"),
    ("ो", "NOUN"), ("ी", "NOUN"), ("ें", "NOUN"),
]

_CLOSED = {
    "हांव": "PRON", "तूं": "PRON", "आमी": "PRON", "तुमी": "PRON",
    "म्हाका": "PRON", "तुका": "PRON", "ताका": "PRON", "तिका": "PRON",
    "आमकां": "PRON", "तुमकां": "PRON", "तांकां": "PRON",
    "हांवें": "PRON", "तुवें": "PRON", "ताणें": "PRON", "तिणें": "PRON",
    "तांणीं": "PRON", "कोण": "PRON", "कितें": "PRON",
    "आनी": "CONJ", "पूण": "CONJ", "वा": "CONJ", "जर": "CONJ",
    "तर": "CONJ", "कारण": "CONJ", "म्हणून": "CONJ",
    "कडेन": "ADP", "खातीर": "ADP", "पासत": "ADP", "सयत": "ADP",
    "बगर": "ADP", "पर्यंत": "ADP", "वांगडा": "ADP", "विशीं": "ADP",
    "मदीं": "ADP", "पेक्षा": "ADP", "फाटल्यान": "ADP", "कडल्यान": "ADP",
    "थावन": "ADP", "आड": "ADP", "प्रमाण": "ADP", "बदल": "ADP",
    "द्वारा": "ADP",
    "आतां": "ADV", "काल": "ADV", "फाल्यां": "ADV", "आज": "ADV",
    "हांगा": "ADV", "थंय": "ADV", "खंय": "ADV", "केन्ना": "ADV",
    "बेगीन": "ADV", "हळू": "ADV", "खूब": "ADV", "सदां": "ADV",
    "मागीर": "ADV", "चड": "ADV", "थोडें": "ADV",
    "एक": "NUM", "दोन": "NUM", "तीन": "NUM", "चार": "NUM",
    "पांच": "NUM", "सात": "NUM", "आठ": "NUM", "धा": "NUM",
    "जाय": "AUX", "शकता": "AUX", "शकतात": "AUX", "मेळटा": "AUX",
    "पडटा": "AUX", "ना": "PART", "न्हय": "PART", "काय": "PART",
    "लेगीत": "PART", "म्हळ्यार": "PART",
    "अरे": "INTJ", "शाबास": "INTJ",
    "हो": "DET", "ही": "DET", "हें": "DET", "हे": "DET",
    "तो": "PRON", "ती": "PRON", "तें": "PRON", "ते": "PRON",
}


for _w in NUMERALS:
    _CLOSED.setdefault(_w, "NUM")
for _w in ADVERBS:
    _CLOSED.setdefault(_w, "ADV")
for _w in POSTPOSITIONS:
    _CLOSED.setdefault(_w, "ADP")


class SuffixRuleTagger:
    """Closed-class dictionary + ordered suffix rules; default NOUN."""

    def fit(self, sentences=None):
        return self

    def predict_one(self, word: str) -> str:
        if word in _CLOSED:
            return _CLOSED[word]
        for suf, tag in _SUFFIX_RULES:
            if word.endswith(suf) and len(clusters(word)) > len(clusters(suf)):
                return tag
        return "NOUN"

    def predict(self, words):
        return [self.predict_one(w) for w in words]
