import re
from collections import Counter
from math_understanding.documents.mathml import values

WORDS = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
STOP = set("the a an as in of is for to from on and or with same both first second fixture".split())


def tokens(text):
    """Tokenize already supplied synthetic pair evidence for lexical comparison."""
    return Counter(t for w in WORDS.findall(text) if (t := w.casefold()) not in STOP)


def ordered_latex(latex):
    """Compare inert spelling and adjacent tokens, preserving order and multiplicity."""
    sequence = values(latex)
    return Counter([("token", t) for t in sequence] +
                   [("neighbor", a, b) for a, b in zip(sequence, sequence[1:])])
