"""Keep affinity, signed estimates, and proof results as separate outputs."""

from math import sqrt

from math_understanding.relationships.anchors import ANCHORS, INTERVALS

WEIGHTS = {
    "balanced": dict(structure=.45, scope=.25, context=.30),
    "structure_first": dict(structure=.65, scope=.20, context=.15),
    "context_first": dict(structure=.25, scope=.25, context=.50),
}
BINS = (.25, .50, .75)


def fuse(channels, weights, *, minimum_families=1, drop=None, ordinal=False):
    """Normalize by observed mass and persist the mask. No constant is put into holes."""
    values = {k: channels[k]["value"] for k in weights if k != drop and channels[k]["value"] is not None}
    mass = sum(weights[k] for k in values)
    observed = len(values)
    result = dict(value=None, observed=list(values), missing=[k for k in weights if k not in values],
                  observed_weight=round(mass, 10), minimum_families=minimum_families,
                  contributions={}, spread=None, level=None)
    if observed < minimum_families:
        return result
    mean = sum(weights[k] * value for k, value in values.items()) / mass
    result.update(value=mean, contributions={k: weights[k] * value / mass for k, value in values.items()},
                  spread=sqrt(sum(weights[k] * (value - mean) ** 2 for k, value in values.items()) / mass)
                  if observed > 1 else None)
    if ordinal:
        votes = {k: sum(val >= cut for cut in BINS) for k, val in values.items()}
        for level in range(len(BINS) + 1):
            if sum(weights[k] for k, vote in votes.items() if vote <= level) >= mass / 2 - 1e-12:
                result.update(value=None, level=level, votes=votes, contributions={})
                break
    return result


def signed_polarity(edges, formal, *, both_whole, scope_conflict=False):
    """Support sign using a bounded claim or a checked proof, never an overlap value."""
    state = formal["status"]
    certificate = formal.get("certificate") or {}
    positives = [e for e in edges if e["polarity_candidate"] == "positive"]
    negatives = [e for e in edges if e["polarity_candidate"] == "negative"]
    if scope_conflict or (positives and negatives):
        return dict(state="conflicting_evidence", sign=None, rubric_class=None,
                    reason="admitted evidence has a recorded scope or polarity conflict", evidence=[])
    if formal.get("exact_value") in (-1, 1):
        return dict(state="certified_in_separate_channel", sign=None, rubric_class=None,
                    reason="exact result carried by the formal channel", evidence=[])
    if formal.get("input_admitted") and state == "disjoint_only":
        patterns = {(cell["left"], cell["right"]) for cell in certificate.get("checked_cells", [])}
        if patterns == {(True, False), (False, True), (False, False)}:
            return dict(state="proof_supported_negative", sign=-1, rubric_class="incompatible",
                        reason="aligned total predicates are disjoint and have a neither-true cell",
                        evidence=[certificate["rule"]])
    if formal.get("input_admitted") and state in ("conditional", "left_implies_right", "right_implies_left"):
        cells = certificate.get("checked_cells")
        if not cells or (any(c["left"] for c in cells) and any(c["right"] for c in cells)):
            return dict(state="proof_supported_positive", sign=1, rubric_class="strong_related",
                        reason="bounded conditional or one-direction relation", evidence=[certificate["rule"]])
    if positives and both_whole:
        return dict(state="author_supported_positive", sign=1, rubric_class="weak_related",
                    reason="bound author-reported relation with complete observed layouts",
                    evidence=[e["evidence_id"] for e in positives])
    return dict(state="negative_claim_needs_comparability" if negatives else "polarity_unresolved",
                sign=None, rubric_class=None,
                reason="full matched conditions and exclusivity are missing" if negatives else
                       "no admitted directed scientific assertion or conditional proof",
                evidence=[e["evidence_id"] for e in negatives])


def estimate(polarity, affinity, *, allow_negative=False):
    """Combine observed relationship evidence while retaining unresolved direction and scope."""
    label = polarity["rubric_class"]
    if label is None:
        return dict(ordinal=None, continuous=None, range=None, state=polarity["state"])
    sign = polarity["sign"]
    if sign < 0 and not allow_negative:
        return dict(ordinal=None, continuous=None, range=None, state="negative_mapping_pending")
    low, high = INTERVALS[label]
    continuous = sign * (low + (high - low) * affinity) if affinity is not None else None
    return dict(ordinal=ANCHORS[label], continuous=continuous, range=[low, high] if sign > 0 else [-high, -low],
                state="interior_estimate" if continuous is not None else "ordinal_only_affinity_missing")


def compare(channels, edges, formal, *, both_whole, scope_conflict=False, allow_negative=False):
    # A surface-only fallback is an unsigned feature arm. Never substitute it for parsed structure in fusion.
    """Evaluate a pair across requested arms and validate its recorded evidence."""
    presets = {name: fuse(channels, weight) for name, weight in WEIGHTS.items()}
    plain = presets["balanced"]
    min_two = fuse(channels, WEIGHTS["balanced"], minimum_families=2)
    ordinal = fuse(channels, WEIGHTS["balanced"], ordinal=True)
    ablations = {name: fuse(channels, WEIGHTS["balanced"], drop=name) for name in WEIGHTS["balanced"]}
    polarity = signed_polarity(edges, formal, both_whole=both_whole, scope_conflict=scope_conflict)
    primary = estimate(polarity, plain["value"], allow_negative=allow_negative)
    sensitivity = {name: estimate(polarity, f["value"], allow_negative=allow_negative)["continuous"]
                   for name, f in {**presets, **{f"without_{k}": r for k, r in ablations.items()}}.items()}
    # A one-channel result cannot measure inter-channel agreement or leave-one-out stability.
    values = [f["value"] for f in [*presets.values(), *ablations.values()] if f["value"] is not None]
    uncertainty = dict(calibrated_confidence=None, evidence_families=len(plain["observed"]),
                       observed_weight=plain["observed_weight"], disagreement=plain["spread"],
                       sensitivity_range=[min(values), max(values)] if len(plain["observed"]) > 1 else None,
                       masked_polarity=polarity["sign"] is None, full_layout_pair=both_whole,
                       scope_conflict=scope_conflict)
    return dict(affinity=dict(presets=presets, two_families=min_two, ordinal_vote=ordinal, ablations=ablations),
                polarity=polarity, estimated=primary, signed_sensitivity=sensitivity,
                certificate=formal, uncertainty=uncertainty)
