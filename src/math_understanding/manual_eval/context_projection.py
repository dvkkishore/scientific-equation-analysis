"""Pack exact data selections and validate their source-to-context projections."""

from collections import defaultdict

import math_understanding.manual_eval.jsonio as jsonio
from math_understanding.manual_eval.dataset import EQUATION_FIELDS, require, safe, text
from math_understanding.manual_eval.jsonio import Invalid, parts, pointer, resolve
from math_understanding.manual_eval.retrieval import Config, Query, eligible


def _assemble(dataset, sources):
    """Group equation fields and senses, compacting only whole source array items."""
    context = {"equations": {}, "symbols": {}}
    projection, arrays = [], defaultdict(list)
    for source in sources:
        path = parts(source)
        target = context[path[0]].setdefault(path[1], {})
        value = dataset.project_value(source)
        if len(path) == 4:
            arrays[path[:3]].append((int(path[3]), value, path))
        else:
            target[path[2]] = value
            projection.append(_mapping(path, path))
    for prefix, rows in arrays.items():
        target = resolve(context, prefix[:2])
        require(prefix[2] not in target, "whole field and indexed passages overlap")
        target[prefix[2]] = []
        for index, (_, value, path) in enumerate(sorted(rows)):
            target[prefix[2]].append(value)
            projection.append(_mapping(path, (*prefix, str(index))))
    return context, projection


def _mapping(source, target):
    """Record both exact pointers and the unchanged source record identity."""
    return {"source_pointer": pointer(*source), "context_pointer": pointer(*target),
            "source_kind": "equation" if source[0] == "equations" else "symbol", "key": source[1]}


def _selection(dataset, selector):
    """Expand an equation unit to safe fields, or take an exact field or sense."""
    path = parts(selector)
    if path[:1] == ("equations",) and len(path) in (2, 3, 4):
        root = pointer(*path[:2])
        dataset.unit(root)
        row = dataset.value(root)
        formula = pointer(*path[:2], "equation")
        if len(path) == 2:
            return [pointer(*path[:2], field) for field in EQUATION_FIELDS if field in row]
        return [formula] if selector == formula else [formula, selector]
    dataset.unit(selector)
    return [selector]


def _budget(context, raw, config):
    """Report the first exceeded common context budget, if any."""
    if len(context.get("equations", {})) > config.max_equations:
        return "equation count budget exceeded"
    if sum(len(s["meanings"]) for s in context.get("symbols", {}).values()) > config.max_senses:
        return "scoped meaning count budget exceeded"
    if len(raw) > config.max_chars:
        return "character budget exceeded"
    if config.max_bytes is not None and len(raw.encode("utf-8")) > config.max_bytes:
        return "byte budget exceeded"
    return None


def pack(dataset, retrieval, *, required=(), optional=(), notes="Selected in declared order", config=Config()):
    """Pack exact dataset fields into a bounded prompt context.

    Parameters
    ----------
    dataset : Dataset
        Verified source dataset providing exact fields and scoped senses.
    retrieval : dict
        Frozen retrieval query, candidate ranks and integrity hashes.
    required, optional : sequence of str, optional
        Ordered JSON-pointer selections.
    notes : str, optional
        Selection rationale included in the projection receipt.
    config : Config, optional
        Packing budgets and retrieval configuration.

    Returns
    -------
    dict
        Context or blocked status, exact projection, omissions and budget coverage.

    Raises
    ------
    Invalid
        The retrieval binding, selection notes or selector uniqueness check fails.

    Notes
    -----
    Required fields are considered first. A failed trial leaves the previously
    packed context intact. A required omission blocks the context. Budget
    checks operate on complete selected values without shortening them.
    """
    require(retrieval["dataset_sha256"] == dataset.sha256 and retrieval["config_sha256"] == config.sha256,
            "retrieval manifest does not match the dataset or packing configuration")
    require(text(notes) and safe(notes), "selection notes are blank or require privacy review")
    query = Query(**retrieval["query"])
    sources, selected, omissions = {}, [], []
    hits = {hit["unit_ref"] for hit in retrieval["candidate_hits"]}
    requested = set()
    for is_required, selectors in ((True, required), (False, optional)):
        for selector in selectors:
            require(selector not in requested, "duplicate context selection")
            requested.add(selector)
            try:
                require(safe(selector), "selection requires privacy review")
                addition = _selection(dataset, selector)
                tokens = parts(selector)
                ref = pointer(*tokens[:2]) if tokens[0] == "equations" else selector
                require(eligible(dataset.unit(ref), query), "selection is outside the declared retrieval scope")
                # Whole info is redundant if an earlier selection already has it, and vice versa.
                proposed = dict.fromkeys([*sources, *addition])
                for source in tuple(proposed):
                    path = parts(source)
                    if len(path) == 4 and path[0] == "equations" and pointer(*path[:3]) in proposed:
                        del proposed[source]
                # Validate even a passage superseded by a whole-field selection.
                for source in addition:
                    dataset.project_value(source)
                context, _ = _assemble(dataset, proposed)
                reason = _budget(context, jsonio.dump(context), config)
                require(reason is None, reason)
            except Invalid as error:
                omissions.append({"selector": selector if safe(selector) else "[private selector]",
                                  "required": is_required, "reason": str(error)})
                continue
            # Commit a trial only after every field and the full context budget pass. A rejected
            # selection cannot remove evidence already accepted.
            sources = proposed
            selected.append({"selector": selector, "required": is_required, "retrieved_candidate": ref in hits,
                             "source_fields": addition})

    included = {item["selector"] for item in selected}
    selected_units = {pointer(*parts(s)[:2]) if parts(s)[0] == "equations" else s for s in included}
    context_json, projection = _assemble(dataset, sources)
    context_text = jsonio.dump(context_json)
    status = "blocked" if any(row["required"] for row in omissions) or not selected else (
        "partial" if omissions else "packed")
    context = None
    if status != "blocked":
        context = {"mode": "inline_json", "text": context_text, "sha256": jsonio.sha256(context_text.encode("utf-8")),
                   "char_count": len(context_text), "byte_count": len(context_text.encode("utf-8")),
                   "projection": projection, "equation_ids": list(context_json["equations"]),
                   "symbol_keys": list(context_json["symbols"]), "selection_notes": notes}
        check_context(dataset, context, config)
    return {"retrieval": retrieval, "status": status, "context": context, "selected": selected,
            "selection_notes": notes, "omissions": omissions,
            "excluded_candidate_units": [hit["unit_ref"] for hit in retrieval["candidate_hits"]
                if hit["unit_ref"] not in selected_units],
            "coverage": {"required_selections": len(required), "required_included": sum(s in included for s in required),
                         "equations": len(context_json["equations"]),
                         "scoped_meanings": sum(len(v["meanings"]) for v in context_json["symbols"].values()),
                         "copied_values": len(projection), "semantic_adequacy": "unreviewed"},
            "truncated_values": [], "packed_char_count": len(context_text) if sources else 0,
            "packed_byte_count": len(context_text.encode("utf-8")) if sources else 0}


def _shape_leaves(context):
    """Check context shape and return all allowed atomic field and item paths."""
    require(isinstance(context, dict) and set(context) <= {"equations", "symbols"}
            and all(isinstance(v, dict) for v in context.values()), "invalid context collections")
    leaves = set()
    for key, row in context.get("equations", {}).items():
        require(isinstance(row, dict) and "equation" in row and set(row) <= set(EQUATION_FIELDS),
                "context equation requires the complete formula and approved fields")
        for field in row:
            leaves.add(("equations", key, field))
    for key, row in context.get("symbols", {}).items():
        require(isinstance(row, dict) and set(row) == {"meanings"} and isinstance(row["meanings"], list)
                and row["meanings"], "invalid scoped symbol context")
        leaves.update(("symbols", key, "meanings", str(i)) for i in range(len(row["meanings"])))
    require(bool(leaves), "context has no dataset evidence")
    return leaves


def check_context(dataset, meta, config=Config()):
    """Verify that every context value is an exact, permitted dataset projection.

    Parameters
    ----------
    dataset : Dataset
        Verified source dataset.
    meta : dict
        Exact context text, record identities, budgets and source-to-context pointers.
    config : Config, optional
        Allowed equations, senses and context size limits.

    Raises
    ------
    Invalid
        An integrity, budget, identity, order or typed-value check fails.

    Notes
    -----
    Array entries may be compacted when only some passages or senses are
    selected. Source order and full value identity are still required. Each
    assembled context value must have exactly one source pointer.
    """
    raw = meta["text"]
    encoded = raw.encode("utf-8")
    require(meta["mode"] == "inline_json" and meta["sha256"] == jsonio.sha256(encoded), "context hash mismatch")
    require(meta["char_count"] == len(raw) and meta["byte_count"] == len(encoded), "context length mismatch")
    require(text(meta["selection_notes"]) and safe(meta["selection_notes"]), "invalid context selection notes")
    context = jsonio.load(raw)
    leaves = _shape_leaves(context)
    require(meta["equation_ids"] == list(context.get("equations", {}))
            and meta["symbol_keys"] == list(context.get("symbols", {})), "context IDs or record order mismatch")
    reason = _budget(context, raw, config)
    require(reason is None, reason)
    covered, used, compacted = set(), set(), defaultdict(dict)
    for row in meta["projection"]:
        source, target = parts(row["source_pointer"]), parts(row["context_pointer"])
        source_kind = "equation" if target[:1] == ("equations",) else "symbol"
        require(len(target) in (3, 4) and len(source) == len(target) and source[:3] == target[:3]
                and row["key"] == target[1] and row["source_kind"] == source_kind,
                "projection changes source kind, field or record identity")
        require(source not in used and target not in covered, "duplicate projection coverage")
        value = dataset.project_value(row["source_pointer"])
        require(jsonio.exact(value, resolve(context, target)), "projection value or JSON type differs from source")
        covered.add(target)
        used.add(source)
        if len(target) == 4:
            # Remember both indices so dropping unused entries cannot reorder the entries that
            # remain.
            compacted[target[:3]][int(target[3])] = int(source[3])
    for prefix, indices in compacted.items():
        target_indices = sorted(indices)
        require(target_indices == list(range(len(indices)))
                and [indices[i] for i in target_indices] == sorted(indices.values()),
                "compacted array order or coverage mismatch")
        if prefix in leaves:
            leaves.remove(prefix)
            leaves.update((*prefix, str(i)) for i in range(len(resolve(context, prefix))))
    # Matching every supplied pointer is insufficient if extra values were inserted. Require exact
    # coverage of the context leaves.
    require(leaves == covered, "projection must cover every context value exactly once")
