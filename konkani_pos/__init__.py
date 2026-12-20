"""Konkani POS tagger (synthetic grammar, from-scratch NumPy models)."""

from .baselines import MostFrequentTag, SuffixRuleTagger
from .generator import make_splits
from .lexicon import TAGS
from .mlp import MLPTagger
from .perceptron import StructuredPerceptron

__all__ = ["TAGS", "make_splits", "MostFrequentTag", "SuffixRuleTagger",
           "MLPTagger", "StructuredPerceptron"]
__version__ = "1.0.0"
