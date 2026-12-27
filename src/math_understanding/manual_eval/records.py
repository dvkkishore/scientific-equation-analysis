"""Validate locally supplied answers without contacting providers."""
import re
import unicodedata

from math_understanding.manual_eval import jsonio
from math_understanding.manual_eval.dataset import require, text

PLACEHOLDER = re.compile(r"\[\[[A-Z][A-Z0-9_]*\]\]")
UNFINISHED = {"todo", "tbd", "placeholder", "not run", "not executed", "pending", "n/a", "<answer>"}

def _normalized(value):
    """Normalize ordinary identifiers and draft markers, keeping recorded bytes intact."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _question_identity(value):
    """Normalize whitespace and canonical Unicode while preserving mathematical case."""
    return " ".join(unicodedata.normalize("NFC", value).split())


def _filled(value):
    """Reject explicit draft markers while permitting natural-language refusals."""
    return text(value) and not PLACEHOLDER.search(value) and _normalized(value).rstrip(".! ") not in UNFINISHED


def _hash_text(value):
    """Hash the exact UTF-8 bytes of a protocol string."""
    return jsonio.sha256(value.encode("utf-8"))



def _answer(answer, expected_hash):
    """Check recorded response bytes and reject whole-string draft markers."""
    require(text(answer) and not PLACEHOLDER.fullmatch(answer.strip())
            and _normalized(answer).rstrip(".! ") not in UNFINISHED, "answer is blank or a draft marker")
    require(_hash_text(answer) == expected_hash, "answer hash mismatch")



def check_answers(records):
    """Check distinct questions and integrity of existing answers only."""
    require(isinstance(records, list) and records, "expected a nonempty answer list")
    seen = set()
    for record in records:
        require(isinstance(record, dict) and set(record) == {"question", "answer", "sha256"}, "invalid record shape")
        question = record["question"]
        require(_filled(question), "missing question")
        key = _question_identity(question)
        require(key not in seen, "duplicate question")
        seen.add(key)
        _answer(record["answer"], record["sha256"])
    return len(seen)
