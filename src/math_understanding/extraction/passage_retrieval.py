"""Paper-local sparse retrieval and source-bound clause candidates."""

import math
import re
from collections import Counter, defaultdict

from math_understanding.extraction.source_spans import MARKER, visible_reference_text
from math_understanding.extraction.lexical_semantics import NEGATIVE, REPORTED, QUALIFIER, PURPOSE, NAMES, BELOW, NAME_TYPE, group_applies

WORD = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)
STOPWORDS = set("a an and are as at be been by can eq equation for from has have in is it its of on or that the "
                "their these they this through to was we were which with will would where".split())
CUE_FIELDS = {
    "assumption": re.compile(r"\b(?:where|given|provided(?: that)?|assuming|under the assumption|valid only|in the limit|when|for all)\b", re.I),
    "purpose": re.compile(r"\b(?:used (?:for|to)|allows us to|in order to|we use|measures?|quantifies?)\b", re.I),
    "description": re.compile(r"\b(?:describes?|described by|represents?|denotes?|defines?|defined as|expresses?|"
                              r"accounts for|gives?|determines?|is given by|adjusts?|defined, as usual)\b", re.I),
    "derivation": re.compile(r"\b(?:follows? from|obtained (?:using|from|by)|derived (?:from|using|by)|"
                             r"decomposed into|substitut(?:ing|ion))\b", re.I),
}
LOCAL_SUBJECT = re.compile(r"^(?:\s|[,:])*"
                           r"(?:(?:where|with|under|assuming|provided|when|for all)\b|"
                           r"this (?:expression|equation|formula|result|identity)\b)", re.I)
CLAUSE_NAME = re.compile(r"\b(?:we (?:call|name|refer to)|is referred to as|known here as)\s+"
                         r"(?:this (?:expression|equation|formula)\s+(?:as\s+)?)?"
                         r"(?P<name>(?:the |our |an? )?[\w][\w -]{2,70}?)"
                         r"(?=(?:[,;:.!?]|\s+(?:where|under|because|if|for)\b|$))", re.I)
NAME_RELATION = re.compile(
    r"\b(?P<name>(?:(?:the|our|an?)\s+)?(?:[\w-]+\s+){0,6}"
    r"(?:equation|formula|identity|inequality|loss|functional|energy|residual|law|model))"
    r"\s+(?:is|are)\s+(?:given|defined|expressed|represented|written)\s+(?:by|in|as|below)\b", re.I)
INTRO_OBJECT = re.compile(
    r"\b(?:described|specified|governed|modeled|modelled|represented)\s+by\s+"
    r"(?P<name>(?:the\s+)?(?:[\w-]+\s+){0,4}(?:Hamiltonian|Lagrangian|operator|functional|kernel|constraint))"
    r"\s*[:.,;]?\s*$", re.I)
LEAD = re.compile(r"(?:\b(?:if|as follows|given by|defined as|defined, as usual|decomposed into"
                  r"|is given by|takes the form)\s*[:.,]?\s*$|:\s*$)", re.I)
SPECIFIC_SUBJECT = re.compile(r"\b(?:Hamiltonian|Lagrangian|operator|functional|kernel|constraint)\b", re.I)


def words(value):
    """Normalize prose while keeping math tokens on a separate case-sensitive channel."""
    return [w for token in WORD.findall(MARKER.sub(" ", value))
            if len(w := token.casefold()) > 1 and w not in STOPWORDS]


class SparseIndex:
    """Index the sentences of one document without pretrained resources or corpus fitting."""

    def __init__(self, projections, inline):
        """Index the token bags and document frequencies for local passage retrieval."""
        self.bags = {}
        self.postings = defaultdict(dict)
        self.surfaces = {}
        for p in projections:
            key, text = p["projection_id"], p["projection_text"]
            math_keys = {inline[m[2]] for m in MARKER.finditer(text) if m[1] == "M" and inline.get(m[2])}
            bag = Counter(words(text) + ["math:" + k for k in sorted(math_keys)])
            self.surfaces[key] = math_keys
            self.bags[key] = bag
            for token, count in bag.items():
                self.postings[token][key] = count
        self.size = max(1, len(projections))
        self.mean = max(1, sum(sum(c.values()) for c in self.bags.values()) / self.size)
        self.norms = {key: math.sqrt(sum((n * self.idf(t))**2 for t, n in bag.items()))
                      for key, bag in self.bags.items()}

    def idf(self, token):
        """Compute the smoothed inverse document frequency for one indexed token."""
        return math.log((self.size + 1) / (len(self.postings[token]) + 1)) + 1

    def query(self, query):
        """Return scores from the same observation-derived query for both sparse rankers."""
        cosine, bm25 = defaultdict(float), defaultdict(float)
        norm = math.sqrt(sum((n * self.idf(t))**2 for t, n in query.items())) or 1
        for token, n in sorted(query.items()):
            posting = self.postings[token]
            weight = self.idf(token)
            idf = math.log1p((self.size - len(posting) + .5)/(len(posting) + .5))
            for key, count in posting.items():
                cosine[key] += count * n * weight**2 / (norm * self.norms[key])
                length = sum(self.bags[key].values())
                bm25[key] += min(n, 3) * idf * count * 2.2 / (count + 1.2*(.25 + .75*length/self.mean))
        return dict(cosine), dict(bm25)


def ranked(scores, limit=8):
    """Sort descending passage scores and resolve ties by numeric source order."""
    return sorted(scores, key=lambda k: (-scores[k], int(k[1:])))[:limit]


def evidence_interval(projection, view_map, start, end, ledger, kind):
    """Project a matched visible clause back to exact semantic extraction baseline source segments."""
    a, b = view_map[start][0], view_map[end-1][1]
    return ledger.add(projection, a, b, kind=kind)


def linguistic(projection, ledger, *, explicit, nearby, own_head, conflicting):
    """Gate cue matches on a preceding or explicit subject and preserve their qualifiers."""
    text, mapping = visible_reference_text(projection, ledger.spans)
    if conflicting or not (explicit or own_head or nearby and LOCAL_SUBJECT.search(text)):
        return [], []
    if NEGATIVE.search(text) or REPORTED.search(text):
        return [], []
    name = []
    for pattern in (NAMES, CLAUSE_NAME, NAME_RELATION, BELOW, INTRO_OBJECT):
        for m in pattern.finditer(text):
            phrase = m["name"]
            if not (NAME_TYPE.search(phrase) or SPECIFIC_SUBJECT.search(phrase)) or MARKER.search(phrase):
                continue
            a, b = m.span("name")
            eid = evidence_interval(projection, mapping, a, b, ledger, "candidate_name")
            stored = ledger.records[eid]["source_segments"]
            if "".join(c["exact_quote"] or "" for c in stored) == phrase:
                name.append(dict(value=phrase, evidence_id=eid, rule=pattern.pattern,
                                 kind="display_descriptor" if pattern is INTRO_OBJECT else "explicit_name"))
    cues = [kind for kind, rx in CUE_FIELDS.items() if rx.search(text)]
    if not cues and (QUALIFIER.search(text) or PURPOSE.search(text)):
        cues = ["contextual"]
    info = [dict(evidence_id=ledger.add(projection, kind="candidate_info"), cue=c,
                 association="explicit_reference" if explicit else "display_clause") for c in cues]
    return name, info


def compare_windows(unit, baseline, projections, refs, sizes, sparse, occurrences, ledger, *, budget=8):
    """Compare local, exact-notation and sparse retrieval on a common passage pool.

    Parameters
    ----------
    unit, baseline : dict
        Target display and its original retrieval and evidence record.
    projections, refs : iterable of dict
        Source passage projections and equation references.
    sizes : dict
        Sizes of display groups referenced by candidates.
    sparse : SparseIndex
        Passage token and notation index for TF-IDF and BM25.
    occurrences : iterable of dict
        Notation occurrences admitted for the target display.
    ledger : object
        Ledger used to bind candidate phrases to exact source spans.
    budget : int, optional
        Maximum results retained per ranked retrieval arm.

    Returns
    -------
    dict
        Retrieved pools, ranker output, candidate names and supported information.

    Notes
    -----
    Use the same candidate pool for the two reranking methods. Geometry helps
    find candidates but cannot authorize a name or explanation by itself.
    Without a source anchor, the comparison remains unresolved.
    """
    index = {p["projection_id"]: p for p in projections}
    eid_to_projection = {e["evidence_id"]: e["projection_id"] for e in baseline["ledger"]}
    anchor = index.get(baseline["record"]["anchor_projection_id"])
    if not anchor:
        return dict(state="upstream_unresolved", retrieval={}, rankers={}, names=[], name_state="missing",
                    info=[], name=None, pool=[], compared_context={})
    record = baseline["record"]
    pools = {arm: {eid_to_projection[r["evidence_id"]] for r in area["info_links"]}
             for arm, area in record["comparison_arms"].items()}
    applies = lambda t: group_applies(t, unit, sizes)
    direct, conflicts, geometry = set(), set(), set()
    for r in refs:
        if not r["target_ids"]:
            continue
        pid = r["projection_id"]
        if len(r["target_ids"]) == 1 and applies(r["target_ids"][0]):
            if r["state"] == "resolved":
                direct.add(pid)
            if r["state"] == "geometry_candidate":
                geometry.add(pid)
        else:
            conflicts.add(pid)
    keys = {o["surface_key"] for o in occurrences if o["decision"] == "included"}
    observations = [anchor, *(p for p in projections if p["section"] == anchor["section"]
                             and abs(p["reader_order"]-anchor["reader_order"]) <= 1
                             and p["projection_id"] in pools["local1"])]
    query = Counter(w for p in observations for w in words(p["projection_text"]))
    query.update("math:" + k for k in sorted(keys))
    cosine, bm25 = sparse.query(query)
    exact_scores = {key: len(found & keys) + 10*(key in direct)
                    for key, found in sparse.surfaces.items() if found & keys or key in direct}
    retrieval = dict(local_ref=sorted(pools["reference_union"], key=lambda k: int(k[1:])),
                     exact_alias=ranked(exact_scores, budget), tfidf=ranked(cosine, budget), bm25=ranked(bm25, budget))
    # Both rerankers see this union. A ranking difference therefore comes from scoring the same
    # candidates rather than searching different pools.
    pool = set().union(*retrieval.values(), pools["local1"], direct, geometry)
    names, info, base_scores, clause_scores = [], [], {}, {}
    for key in sorted(pool, key=lambda k: int(k[1:])):
        p = index[key]
        distance = p["reader_order"] - anchor["reader_order"]
        local = p["section"] == anchor["section"] and abs(distance) == 1
        own = key == anchor["projection_id"] and sizes[unit["group_id"]] == 1
        before = local and distance == -1 and sizes[unit["group_id"]] == 1 and any(
            rule.search(p["projection_text"]) for rule in (BELOW, NAME_RELATION, INTRO_OBJECT, LEAD))
        attached = (key in direct or own or before)
        possible_names, possible_info = linguistic(p, ledger, explicit=key in direct,
                                                 nearby=local and distance == 1 and sizes[unit["group_id"]] == 1,
                                                 own_head=own or before, conflicting=key in conflicts)
        features = dict(explicit_reference=key in direct, geometry_candidate=key in geometry,
                        anchored=own, before_display=before, distance=distance,
                        matched_notation=len(sparse.surfaces[key] & keys), bm25=round(bm25.get(key, 0), 8),
                        cosine=round(cosine.get(key, 0), 8), clause_cue=bool(possible_names or possible_info))
        base_scores[key] = bm25.get(key, 0)
        clause_scores[key] = (2 * (key in direct) + 1.25 * features["clause_cue"] + .4 * attached +
                              .3 * local + .2 * features["matched_notation"] + cosine.get(key, 0))
        # A geometry-only edge expands the pool, but cannot by itself authorize a name or explanation.
        names.extend(dict(n, projection_id=key, features=features) for n in possible_names)
        info.extend(dict(o, projection_id=key, features=features) for o in possible_info)
    grouped = defaultdict(list)
    for item in names:
        grouped[item["value"].casefold()].append(item)
    name = next(iter(grouped.values()))[0]["value"] if len(grouped) == 1 else None
    rankers = dict(bm25_same_pool=ranked(base_scores, budget), clause_same_pool=ranked(clause_scores, budget))
    return dict(state="computed", retrieval=retrieval, pool=sorted(pool, key=lambda k: int(k[1:])), rankers=rankers,
                names=names, name=name, name_state="proposed" if name else "ambiguous" if names else "missing",
                info=info, compared_context=dict(old=list(retrieval["local_ref"]),
                                                 only_new=sorted(pool - pools["reference_union"])))
