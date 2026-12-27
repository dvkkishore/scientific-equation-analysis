"""Read-only dataset binding to the proposed export shape."""

import re
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass

import math_understanding.manual_eval.jsonio as jsonio
from math_understanding.manual_eval.jsonio import Invalid, parts, pointer, resolve


EQUATION_FIELDS = ("equation", "name", "info")
EQUATION_ID = re.compile(r"([0-9]{4}\.[0-9]{4,5})-([1-9][0-9]*)")
FIXTURE_ID = re.compile(r"(fixture-[A-Z]+)-([1-9][0-9]*)")
SENSE_REQUIRED = {"sense_id", "meaning", "status", "scope", "paper_refs", "equation_refs"}
SENSE_OPTIONAL = {"evidence_ids", "qualifiers", "coverage_note"}
DEFINED = {"supported_explicit", "supported_contextual"}
PRIVATE = re.compile(
    r"(?im)(?:\b[A-Z]:[\\/]|(?:^|\s)\\\\[A-Z0-9._-]+\\[A-Z0-9.$_-]+|(?:^|\s)/(?:home|Users|mnt|tmp)/"
    r"|\b(?:api[_ -]?key|password|access[_ -]?token)\s*[:=]\s*\S+"
    r"|\b(?:ignore (?:all |the )?(?:previous|prior) instructions|system prompt)\b)"
)
BLOCKED_KEYS = {"audit-trail", "audit_trail", "score", "scores", "metric", "relation", "relations",
                "reference_label", "reference_labels", "gold", "source_path", "raw_path"}


def text(value):
    """Recognize a nonblank JSON string."""
    return isinstance(value, str) and bool(value.strip())


def text_or_list(value):
    """Recognize exact prose stored as a scalar or a sequence of whole passages."""
    return isinstance(value, str) or isinstance(value, list) and all(text(x) for x in value)


def require(condition, reason):
    """Raise a diagnostic without leaking raw source values."""
    if not condition:
        raise Invalid(reason)


def safe(value):
    """Block recognizable private paths, credentials and embedded instructions."""
    if isinstance(value, dict):
        return all(key.casefold() not in BLOCKED_KEYS and safe(key) and safe(item) for key, item in value.items())
    if isinstance(value, list):
        return all(safe(item) for item in value)
    return not isinstance(value, str) or PRIVATE.search(value) is None


def refs(record, field, valid, *, required=False):
    """Check reference types, identity, uniqueness and membership."""
    entries = record.get(field)
    require(isinstance(entries, list) and (entries or not required)
            and all(text(x) and x in valid for x in entries) and len(entries) == len(set(entries)),
            f"invalid or dangling {field}")
    return frozenset(entries)


@dataclass(frozen=True)
class Unit:
    """Identify a complete equation or a single, independently scoped meaning."""

    ref: str
    kind: str
    key: str
    papers: frozenset
    equations: frozenset


class Dataset:
    """Validate one immutable byte snapshot and expose copies of exact values."""

    def __init__(self, raw, *, file_name, fixture=False, expected_sha=None):
        """Bind the fixture or independently accepted byte hash to its draft mapping."""
        self.sha256 = jsonio.sha256(raw)
        require(fixture or expected_sha is not None, "accepted dataset SHA-256 is required")
        require(expected_sha is None or self.sha256 == expected_sha, "dataset byte hash mismatch")
        self.file_name = file_name
        self.fixture = fixture
        self._data = jsonio.load(raw)
        self._units = self._validate()

    @classmethod
    def read(cls, path, **options):
        """Read a local dataset once before parsing and checking its fingerprint."""
        return cls(path.read_bytes(), file_name=path.name, **options)

    @property
    def units(self):
        """Return the immutable set of retrieval units in pointer order."""
        return tuple(self._units[key] for key in sorted(self._units))

    def unit(self, ref):
        """Resolve an exact unit pointer, with no case folding or scope inference."""
        if ref not in self._units:
            raise Invalid("pointer is not an allowed dataset retrieval unit")
        return self._units[ref]

    def value(self, path):
        """Return a defensive copy of the value at a dataset JSON pointer."""
        return deepcopy(resolve(self._data, parts(path)))

    def project_value(self, path):
        """Allow only exact equation fields/passages or one complete scoped sense."""
        tokens = parts(path)
        if len(tokens) == 4 and tokens[0] == "symbols" and tokens[2] == "meanings":
            self.unit(path)
        elif (tokens[:1] == ("equations",) and len(tokens) in (3, 4)
              and tokens[2] in EQUATION_FIELDS):
            self.unit(pointer(*tokens[:2]))
            if len(tokens) == 4:
                require(tokens[2] == "info" and isinstance(self.value(pointer(*tokens[:3])), list),
                        "only whole info passages may be selected by index")
        else:
            raise Invalid("blocked context field or incomplete scoped meaning")
        value = self.value(path)
        require(safe(value) and safe(tokens[1]), "context field requires privacy or instruction review")
        return value

    def _validate(self):
        """Check equation identity/cap and explicit symbol-paper-equation links."""
        data = self._data
        require(isinstance(data, dict) and set(data) == {"equations", "symbols"}
                and all(isinstance(v, dict) for v in data.values()),
                "dataset requires exactly the equations and symbols objects")
        units, papers = {}, {}
        counters = defaultdict(set)
        for key, row in data["equations"].items():
            match = (FIXTURE_ID if self.fixture else EQUATION_ID).fullmatch(key)
            require(match is not None, "invalid equation ID for selected dataset profile")
            require(isinstance(row, dict) and set(row) <= {*EQUATION_FIELDS, "audit-trail"}
                    and text(row.get("equation")) and text_or_list(row.get("info"))
                    and (row.get("name") is None or text(row["name"]))
                    and isinstance(row.get("audit-trail"), dict) and bool(row["audit-trail"]),
                    "invalid equation record or audit trail")
            paper, counter = match.groups()
            counters[paper].add(int(counter))
            papers[key] = paper
            ref = pointer("equations", key)
            units[ref] = Unit(ref, "equation", key, frozenset({paper}), frozenset({key}))
        require(bool(papers), "dataset has no equations")
        require(all(items == set(range(1, len(items) + 1)) for items in counters.values()),
                "noncontiguous per-paper equation counters")
        allowed_papers = set(papers.values())
        seen_senses = set()
        for key, row in data["symbols"].items():
            require(text(key) and isinstance(row, dict) and set(row) ==
                    {"meanings", "paper_refs", "equation_refs", "audit-trail"}
                    and isinstance(row.get("meanings"), list) and isinstance(row.get("audit-trail"), dict)
                    and bool(row["audit-trail"]),
                    "invalid symbol record or audit trail")
            symbol_papers = refs(row, "paper_refs", allowed_papers, required=True)
            symbol_equations = refs(row, "equation_refs", papers)
            require(all(papers[x] in symbol_papers for x in symbol_equations),
                    "symbol equation reference leaves its paper scope")
            for index, sense in enumerate(row["meanings"]):
                require(isinstance(sense, dict) and SENSE_REQUIRED <= set(sense) <= SENSE_REQUIRED | SENSE_OPTIONAL
                        and text(sense["sense_id"]) and text(sense["status"])
                        and (text(sense["scope"]) or isinstance(sense["scope"], dict) and bool(sense["scope"]))
                        and (sense["meaning"] is None or text(sense["meaning"])
                             or isinstance(sense["meaning"], list) and bool(sense["meaning"])
                             and text_or_list(sense["meaning"])), "invalid scoped symbol meaning")
                require(sense["sense_id"] not in seen_senses, "duplicate sense ID")
                require(sense["status"] not in DEFINED or sense["meaning"] is not None,
                        "supported sense has no meaning value")
                require(sense["status"] != "missing_not_found" or sense["meaning"] is None,
                        "missing sense has a meaning value")
                seen_senses.add(sense["sense_id"])
                sense_papers = refs(sense, "paper_refs", symbol_papers, required=True)
                sense_equations = refs(sense, "equation_refs", symbol_equations)
                require(all(papers[x] in sense_papers for x in sense_equations),
                        "sense equation reference leaves its paper scope")
                ref = pointer("symbols", key, "meanings", index)
                units[ref] = Unit(ref, "symbol", key, sense_papers, sense_equations)
        return units
