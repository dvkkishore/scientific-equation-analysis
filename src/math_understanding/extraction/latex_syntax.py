from math_understanding.extraction.formula_reconstruction import syntax

from math_understanding.extraction.math_normalization import CANONICAL

def check(value):
    """Check original math tokens with the previously proved sealed compound exception."""
    syntax(value.replace(CANONICAL, r"\mathrel{\perp}"), preserve_token_boundaries=True)
