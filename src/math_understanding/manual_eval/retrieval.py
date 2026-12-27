"""Deterministic exact, TF-IDF and BM25 retrieval on the same dataset units."""

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

import math_understanding.manual_eval.jsonio as jsonio
from math_understanding.manual_eval.dataset import EQUATION_FIELDS, require, safe, text
from math_understanding.manual_eval.jsonio import Invalid, pointer


VERSION = "offline-v1"
METHODS = ("exact", "tfidf", "bm25")
K1, B = 1.2, 0.75
WORD = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)
MATH_SPAN = re.compile(r"\$([^$\n]+)\$|`([^`\n]+)`|\\\((.*?)\\\)")
MATH_TOKEN = re.compile(r"(?:\\[A-Za-z]+|[^\W\d_]+)(?:[_^](?:\{[^{}]+\}|\\[A-Za-z]+|\w))*|[0-9]+")


@dataclass(frozen=True)
class Config:
    """Freeze the shared candidate and context budgets for all comparison arms."""

    k: int = 10
    max_equations: int = 4
    max_senses: int = 6
    max_chars: int = 12000
    max_bytes: int | None = None

    def __post_init__(self):
        """Require positive integer budgets where a limit is supplied."""
        limit = asdict(self)
        if self.max_bytes is None:
            del limit["max_bytes"]
        require(all(type(value) is int and value > 0 for value in limit.values()),
                "configuration budgets must be positive integers")

    def manifest(self):
        """Describe the actual scoring, tokenization and packing configuration."""
        return {"version": VERSION, "limits": asdict(self), "idf": "smoothed cosine; positive RSJ BM25",
                "bm25_k1": K1, "bm25_b": B, "bm25_query_tf_cap": 3,
                "tokenizer": "NFC casefold prose (min 2); exact math spans, tokens and symbol keys",
                "ties": "descending score then Unicode JSON pointer", "packing": "required, then optional whole selections"}

    @property
    def sha256(self):
        """Hash the compact UTF-8 bytes of the versioned config manifest."""
        return jsonio.sha256(jsonio.dump(self.manifest()).encode("utf-8"))


@dataclass(frozen=True)
class Query:
    """Record question/search terms and optional exact lookup targets and filters."""

    query: str
    equation_ids: tuple = ()
    symbols: tuple = ()
    paper: str | None = None
    equation_scope: str | None = None
    math_terms: tuple = ()

    def __post_init__(self):
        """Validate query controls without modifying raw query text or keys."""
        require(text(self.query) and safe(self.query), "query is blank or requires privacy review")
        for field in (self.equation_ids, self.symbols, self.math_terms):
            require(isinstance(field, (list, tuple)) and all(text(x) and safe(x) for x in field)
                    and len(field) == len(set(field)), "invalid or duplicate query controls")
        for field in (self.paper, self.equation_scope):
            require(field is None or text(field) and safe(field), "invalid query scope filter")


def _math(value, bag):
    """Index complete notation alongside its case-preserving lexical tokens."""
    if value.strip():
        bag.update("math:" + term for term in sorted({value, *MATH_TOKEN.findall(value)}))


def _prose(value, bag):
    """Separate marked math from normalized prose used in the lexical comparison."""
    for match in MATH_SPAN.finditer(value):
        _math(next(group for group in match.groups() if group is not None), bag)
    prose = unicodedata.normalize("NFC", MATH_SPAN.sub(" ", value)).casefold()
    bag.update("prose:" + term for term in WORD.findall(prose) if len(term) >= 2)


def eligible(unit, query):
    """Apply explicit scope filters using only exported references."""
    return ((query.paper is None or query.paper in unit.papers)
            and (query.equation_scope is None or query.equation_scope in unit.equations))


class Index:
    """Build sparse postings and exact scoped lookup over frozen source units."""

    def __init__(self, dataset, config=Config()):
        """Build one corpus for both rankers and record blocked indexing units."""
        self.dataset, self.config = dataset, config
        self.postings = defaultdict(dict)
        self.fields, self.excluded, self.lengths = {}, [], {}
        for unit in dataset.units:
            try:
                fields = self._fields(unit)
            except Invalid as error:
                self.excluded.append({"unit_ref": unit.ref if safe(unit.key) else "[private unit key]",
                                      "reason": str(error)})
                continue
            self.fields[unit.ref] = fields
            bag = sum(fields.values(), Counter())
            self.lengths[unit.ref] = sum(bag.values())
            for term, count in bag.items():
                self.postings[term][unit.ref] = count
        self.size = len(self.fields)
        self.mean = sum(self.lengths.values()) / max(self.size, 1) or 1
        norms = defaultdict(float)
        for term, posting in self.postings.items():
            weight = self._idf(term)
            for ref, count in posting.items():
                norms[ref] += (count * weight) ** 2
        self.norms = {ref: math.sqrt(value) for ref, value in norms.items()}

    def _fields(self, unit):
        """Index only the formula, approved prose and exact symbol notation."""
        bags = defaultdict(Counter)
        if unit.kind == "equation":
            row = self.dataset.value(unit.ref)
            for field in EQUATION_FIELDS:
                if field in row:
                    value = self.dataset.project_value(pointer("equations", unit.key, field))
                    if field == "equation":
                        _math(value, bags[field])
                    else:
                        for passage in value if isinstance(value, list) else [value or ""]:
                            _prose(passage, bags[field])
        else:
            sense = self.dataset.project_value(unit.ref)
            _math(unit.key, bags["symbol"])
            value = sense["meaning"]
            for passage in value if isinstance(value, list) else [value or ""]:
                _prose(passage, bags["meaning"])
        return dict(bags)

    def _idf(self, term):
        """Return the smoothed inverse document frequency for cosine TF-IDF."""
        return math.log((self.size + 1) / (len(self.postings.get(term, ())) + 1)) + 1

    def _exact(self, query):
        """Look up explicit targets and expand only equation-linked symbol senses."""
        result = []
        for unit in self.dataset.units:
            if not safe(unit.key) or not eligible(unit, query):
                continue
            if unit.kind == "equation" and unit.key in query.equation_ids:
                result.append((unit.ref, None, {"equation_id": [unit.key]}))
            elif unit.kind == "symbol":
                linked = sorted(unit.equations.intersection(query.equation_ids))
                if query.equation_ids and not linked:
                    continue
                if query.symbols and unit.key in query.symbols or linked and not query.symbols:
                    matched = {"symbol_key": [unit.key]} if query.symbols else {}
                    if linked:
                        matched["equation_scope"] = linked
                    result.append((unit.ref, None, matched))
        return result

    def _sparse(self, query, method):
        """Score only units with lexical overlap and report overlapping terms by field."""
        bag, scores = Counter(), defaultdict(float)
        _prose(query.query, bag)
        for term in query.math_terms:
            _math(term, bag)
        norm = math.sqrt(sum((bag[t] * self._idf(t)) ** 2 for t in sorted(bag))) or 1
        for term, qtf in sorted(bag.items()):
            posting = self.postings.get(term, {})
            weight = self._idf(term)
            idf = math.log1p((self.size - len(posting) + 0.5) / (len(posting) + 0.5))
            for ref, tf in posting.items():
                if method == "tfidf":
                    scores[ref] += tf * qtf * weight ** 2 / (norm * self.norms[ref])
                else:
                    penalty = K1 * (1 - B + B * self.lengths[ref] / self.mean)
                    scores[ref] += min(qtf, 3) * idf * tf * (K1 + 1) / (tf + penalty)
        ranked = sorted(scores, key=lambda ref: (-scores[ref], ref))
        return [(ref, scores[ref], {field: sorted(terms.keys() & bag.keys())
                                   for field, terms in self.fields[ref].items() if terms.keys() & bag.keys()})
                for ref in ranked if scores[ref] > 0 and eligible(self.dataset.unit(ref), query)]

    def search(self, method, query):
        """Retrieve dataset fields under the declared notation and scope constraints.

        Parameters
        ----------
        method : str
            Exact lookup, TF-IDF or BM25.
        query : Query
            Text, exact notation keys and optional paper or equation scope.

        Returns
        -------
        dict
            Ranked hits, the configuration and dataset digests, and omitted candidate lists.

        Raises
        ------
        Invalid
            The retrieval method is unsupported.

        Notes
        -----
        Direct lookup carries no numeric relevance score. Sparse retrieval uses
        positive scores only. Each hit retains matched fields and paper and
        equation references so the context can be checked against the dataset.
        """
        require(method in METHODS, "unsupported retrieval method")
        candidates = self._exact(query) if method == "exact" else self._sparse(query, method)
        hits = []
        for rank, (ref, score, matched) in enumerate(candidates[:self.config.k], 1):
            unit = self.dataset.unit(ref)
            hits.append({"unit_ref": ref, "method": method, "rank": rank, "score": score,
                         "matched_fields": matched, "paper_refs": sorted(unit.papers),
                         "equation_refs": sorted(unit.equations)})
        status = "direct_lookup" if method == "exact" else "ranked"
        return {"dataset_sha256": self.dataset.sha256, "fixture": self.dataset.fixture,
                "version": VERSION, "config": self.config.manifest(), "config_sha256": self.config.sha256,
                "query": asdict(query), "method": method, "status": status if hits else "no_hits",
                "candidate_hits": hits, "outside_candidate_budget": [row[0] for row in candidates[self.config.k:]],
                "excluded_from_index": self.excluded.copy(), "indexed_unit_count": self.size}
