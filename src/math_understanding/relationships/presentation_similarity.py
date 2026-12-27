"""Symmetric quantitative estimators for the provisional sample."""

from collections import Counter
import math

from math_understanding.relationships.features import tokens
from math_understanding.relationships.checked_scoring import WEIGHTS, estimate, fuse, signed_polarity

FORMAL = dict(status="real_input_admission_blocked", certificate=None, exact_value=None, input_admitted=False,
              worker_invoked=False, blockers=["author fidelity, interpreted roles and common domain unverified",
                                              "existing proof worker admits synthetic input only"])


def overlap(a, b):
    """Compute normalized overlap between two observed feature bags."""
    if not a or not b:
        return None
    small, large = (a, b) if len(a) < len(b) else (b, a)
    shared = sum(min(n, large.get(k, 0)) for k, n in small.items())
    return shared / (sum(a.values()) + sum(b.values()) - shared)


def document_terms(entries):
    """Collect context terms admitted for fitting and pairwise comparison."""
    unique = dict.fromkeys(" ".join(text.casefold().split()) for _, text in entries)
    return tokens(" ".join(unique))


def unit_vector(words, idf):
    """Apply inverse document frequency and normalize the observed term vector."""
    vec = {word: n * idf[word] for word, n in sorted(words.items())}
    norm = math.hypot(*vec.values())
    return {word: weight / norm for word, weight in vec.items()} if norm else {}


def fit(endpoints):
    """Fit on the entire provisional development snapshot. There is no validation split."""
    bags = {key: document_terms(e["context"]["entries"]) for key, e in endpoints.items()}
    active = sum(bool(bag) for bag in bags.values())
    df = Counter(term for bag in bags.values() for term in bag)
    idf = {word: 1 + math.log((1 + active) / (1 + freq)) for word, freq in df.items()}
    vectors = {key: unit_vector(bag, idf) for key, bag in bags.items()}
    return vectors, idf, dict(provisional_equations=len(bags), context_documents=active, vocabulary_size=len(idf))


def cosine(a, b):
    """Compare sparse context vectors while retaining missing or empty evidence."""
    if not a or not b:
        return None
    small, large = (a, b) if len(a) < len(b) else (b, a)
    return min(1., math.fsum(v * large.get(k, 0.) for k, v in small.items()))


def independent_context(a, b, tfidf, idf):
    """Remove shared source observations before comparing endpoint context."""
    raw = cosine(tfidf[a["archive"]["id"]], tfidf[b["archive"]["id"]])
    if raw is None or a["archive"]["paper"] != b["archive"]["paper"]:
        return raw, raw, 0
    x, y = [dict(e["context"]["entries"]) for e in (a, b)]
    shared = set(x) & set(y)
    if not shared:
        return raw, raw, 0
    trimmed = [unit_vector(document_terms((k, v) for k, v in e.items() if k not in shared), idf) for e in (x, y)]
    return raw, cosine(*trimmed), len(shared)


def channels(structure, scope, context):
    """Collect comparable mathematical and textual channels for both endpoints."""
    return {k: {"value": v} for k, v in zip(("structure", "scope", "context"), (structure, scope, context), strict=True)}


def pair(a, b, tfidf, idf, edges=()):
    """Two masked fusion arms, with polarity and certificate evaluated outside affinity."""
    a, b = sorted((a, b), key=lambda x: x["archive"]["id"])
    left, right = a["archive"], b["archive"]
    lexical = overlap(a["lexical"], b["lexical"])
    normalized = overlap(a["structure"], b["structure"])
    shape = overlap(a["shape"], b["shape"])
    role = overlap(a["roles"], b["roles"])
    context, independent, shared = independent_context(a, b, tfidf, idf)
    complete = left["whole_presentation"] and right["whole_presentation"]
    use_native = complete and not (a["force_lexical"] or b["force_lexical"])
    strict = channels(normalized, role, context)
    practical = channels(normalized if use_native else lexical, role, independent)
    balanced = WEIGHTS["balanced"]
    strict_result = fuse(strict, balanced)
    result = fuse(practical, balanced)
    anchored = fuse(practical, balanced, minimum_families=2)
    result_variants = {}
    for key in ("structure_first", "context_first"):
        result_variants[key] = fuse(practical, WEIGHTS[key])["value"]
    for key, value in practical.items():
        result_variants["without_" + key] = fuse(practical, balanced, drop=key)["value"] if value["value"] is not None else result["value"]
    votes = fuse(practical, balanced, ordinal=True)
    conflict = bool(left["masked_scope_symbols"] or right["masked_scope_symbols"]) if edges else False
    polarity = signed_polarity(edges, FORMAL, both_whole=complete, scope_conflict=conflict)
    signed = estimate(polarity, result["value"])
    frozen_edges = [e for e in edges if not e.get("extended_link")]
    strict_polarity = signed_polarity(frozen_edges, FORMAL, both_whole=complete, scope_conflict=conflict)
    strict_signed = estimate(strict_polarity, strict_result["value"])
    distinct = left["id"] != right["id"]
    if not distinct:
        raise ValueError("The pair estimator expects two distinct equation IDs")
    return dict(pairs=[left["id"], right["id"]], values=dict(lexical=lexical, native_structure=normalized, shape=shape,
        scoped_role=role, context=context, context_without_shared_spans=independent, strict_baseline_affinity=strict_result["value"],
        practical_affinity=result["value"], practical_two_families=anchored["value"], practical_ordinal_vote=votes["level"],
        baseline_transferred_signed_ordinal=strict_signed["ordinal"], signed_ordinal=signed["ordinal"], signed_experimental_continuous=signed["continuous"]),
        same_paper=left["paper"] == right["paper"], math_basis="complete_native_presentation" if use_native else "ordered_candidate_latex",
        strict_mask=strict_result["observed"], mask=result["observed"], available_weight=result["observed_weight"],
        channel_disagreement=result["spread"], calibrated_confidence=None, shared_prose_records=shared,
        variants=result_variants, polarity=polarity, estimated_signed=signed,
        certification=FORMAL, source_indicators=list(edges),
        identical_token_sequence=a["literal"] == b["literal"])
