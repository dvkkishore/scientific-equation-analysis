"""Baseline equation-context and scoped-definition extraction."""

import re
from collections import defaultdict
from hashlib import sha256

from math_understanding.extraction.notation_tokens import inline_key
from math_understanding.extraction.source_spans import MARKER

M = r"⟦M:([a-zA-Z0-9_.:-]+)⟧"
NOUN = r"(?:the|an?|our|its|this|their)\s+"
PHRASE = r"(?:[^.!?;⟦]|\.(?=\d)){1,160}?"
STOP = r"(?=\.(?:\s|$)|[!?;]|$|,\s*(?:where|while|and (?=⟦M)|which|respectively)|,\s*(?:the|an?) [\w -]{1,35} (?:is|are)\b)"
DIRECT = re.compile(M + r"\s+(?:now\s+)?(?P<cue>is defined as|is called|denotes|represents|stands for|is|be)\s+"
                    r"(?P<meaning>" + PHRASE + ")" + STOP, re.I)
REVERSE = re.compile(r"(?P<meaning>\b" + NOUN + PHRASE + r")\s+(?:is|are)\s+(?:denoted|represented)\s+by\s+" + M, re.I)
APPOSITION = re.compile(r"(?:\b(?P<before>" + NOUN + PHRASE + r")\s*\(\s*" + M + r"\s*\)|"
                        + M + r",\s*(?P<after>" + NOUN + PHRASE + r")(?=,|\.(?:\s|$)|$))", re.I)
COORDINATE = re.compile(r"(?P<mentions>" + M + r"(?:\s*(?:,\s*(?:and\s+)?|and\s+)" + M +
                        r"){1,2})\s+(?:denote|represent|are)\s+(?P<phrases>[^.!?;⟦]{2,240}?),?\s+respectively\b", re.I)
NAMES = re.compile(r"\b(?P<cue>is (?:called|named|known as)|defines|called|named)\s+"
                   r"(?P<name>(?:(?:the|an?)\s+)?[\w][\w -]{1,80}?)"
                   r"(?=\.(?:\s|$)|[,;:]|\s+(?:where|with|for|under|when)\b|$)", re.I)
BELOW = re.compile(r"\b(?:the\s+)(?P<name>[\w -]{2,65}?)\s+(?:is given|is defined|is expressed)\s+(?:by|below)\s*:?\s*$", re.I)
NAME_TYPE = re.compile(r"\b(?:law|equation|formula|function|identity|theorem|inequality|principle|loss|residual|model|estimate|energy|error)\b", re.I)
QUALIFIER = re.compile(r"\b(?:assuming|assum(?:e|es|ption)|where|given that|provided|under|valid (?:only|for)|approximately|in the limit|when)\b", re.I)
PURPOSE = re.compile(r"\b(?:defines|denotes|represent(?:s|ed)?|describe[sd]?|measures|used to|derived from|evaluat(?:e|es|ed)|determines|models)\b", re.I)
NEGATIVE = re.compile(r"\b(?:is not|are not|do(?:es)? not|cannot|never|not defined|instead of|differs from)\b", re.I)
REPORTED = re.compile(r"\b(?:previous work|earlier work|other authors|the literature|prior work|some authors)\b", re.I)
SECTION = re.compile(r"\b(?:in this section|throughout this section|in this subsection)\b", re.I)
RESET = re.compile(r"\b(?:now|redefine[sd]?|henceforth|from now on|instead)\b", re.I)
NOUN_START = re.compile(r"^" + NOUN, re.I)
GAP = re.compile(r"\s*(?:,\s*(?:and\s+)?|\band\b)\s*")


def group_applies(target, unit, sizes):
    """Apply a group-level link to a unit only where the physical group is unambiguous."""
    return target == unit["unit_id"] or target == unit["group_id"] and sizes.get(target) == 1


def neighborhood(unit, projections, links, sizes):
    """Return separate sentence, structural and explicit-reference windows."""
    anchor = next((p for p in projections if any(m["kind"] == "D" and m["occurrence_id"] == unit["group_id"]
                                                 for m in p["mappings"])), None)
    if not anchor:
        return None, {arm: [] for arm in ("local1", "local3", "paragraph", "reference_union")}
    ix = anchor["reader_order"]
    eligible = [p for p in projections if p["section"] == anchor["section"]]
    same = {p["projection_id"] for p in eligible if p["node_ids"] == anchor["node_ids"]}
    adjacent = [p for p in eligible if abs(p["reader_order"]-ix) <= 1]
    if len(same) == 1:
        nodes = {tuple(p["node_ids"]) for p in adjacent}
        same.update(p["projection_id"] for p in eligible if tuple(p["node_ids"]) in nodes)
    direct = {r["projection_id"] for r in links if r["state"] == "resolved" and len(r["target_ids"]) == 1
              and group_applies(r["target_ids"][0], unit, sizes)}
    return anchor, {
        "local1": adjacent,
        "local3": [p for p in eligible if abs(p["reader_order"]-ix) <= 3],
        "paragraph": [p for p in eligible if p["projection_id"] in same],
        "reference_union": [p for p in projections if p["projection_id"] in (same | direct)],
    }


def name_info(unit, projections, links, sizes, evidence):
    """Compare local and extended candidate windows and extract explicit name/info cues."""
    anchor, pools = neighborhood(unit, projections, links, sizes)
    by_projection = defaultdict(list)
    for r in links:
        by_projection[r["projection_id"]].append(r)
    lex_names = defaultdict(dict)
    choices = {}
    for arm, pool in pools.items():
        candidates = []
        for p in pool:
            pid, text = p["projection_id"], p["projection_text"]
            if not MARKER.sub("", text).strip():
                continue
            eid = evidence.add(p)
            direct_refs = [r for r in by_projection[pid] if r["state"] == "resolved" and
                           r["link_type"] != "anaphoric" and r["target_ids"]]
            faithful_ref = bool(direct_refs) and all(
                len(r["target_ids"]) == 1 and group_applies(r["target_ids"][0], unit, sizes) for r in direct_refs)
            other_mentions = any(m[1] == "D" and m[2] != unit["group_id"] for m in MARKER.finditer(text))
            own_anchor = anchor and pid == anchor["projection_id"] and not other_mentions and sizes[unit["group_id"]] == 1
            distance = abs(p["reader_order"]-anchor["reader_order"]) if anchor else 999
            local_clause = bool(anchor and distance == 1 and sizes[unit["group_id"]] == 1 and
                                re.match(r"\s*(?:where|assuming|with|provided|under|when)\b", text, re.I))
            accepted = (faithful_ref or not direct_refs and (own_anchor or local_clause)) and not REPORTED.search(text)
            cue = bool(QUALIFIER.search(text) or PURPOSE.search(text) or NAMES.search(text))
            kind = "assumption" if QUALIFIER.search(text) else "scientific_interpretation" if cue else "adjacent_context"
            candidates.append(dict(evidence_id=eid, relation=kind,
                                   decision="proposed_explicit" if accepted and cue else "context_only",
                                   reason="resolved reference or bounded display-anchored cue" if accepted and cue
                                   else "retrieved context without enough attachment evidence"))
            if NEGATIVE.search(text) or REPORTED.search(text):
                continue
            for match in NAMES.finditer(text):
                if not accepted:
                    continue
                raw = match["name"]
                if match["cue"].casefold() == "defines" and not NAME_TYPE.search(raw):
                    continue
                key = raw.strip()
                name_id = evidence.add(p, *match.span("name"), kind="name")
                lex_names[arm].setdefault(key, []).append(name_id)
            if anchor and p["reader_order"] + 1 == anchor["reader_order"] and not direct_refs and sizes[unit["group_id"]] == 1:
                match = BELOW.search(text)
                if match and NAME_TYPE.search(match["name"]):
                    lex_names[arm].setdefault(match["name"], []).append(evidence.add(p, *match.span("name"), kind="name"))
        names = lex_names[arm]
        alternatives = [dict(value=key, evidence_ids=list(dict.fromkeys(v))) for key, v in names.items()]
        name = (dict(value=alternatives[0]["value"], kind="descriptive", state="supported_explicit",
                     evidence_ids=alternatives[0]["evidence_ids"], alternatives=alternatives) if len(alternatives) == 1 else
                dict(value=None, kind="ambiguous" if alternatives else "none",
                     state="ambiguous" if alternatives else "missing_not_found", evidence_ids=[], alternatives=alternatives))
        choices[arm] = dict(info_links=candidates, name=name)
    return choices, anchor


def table_rows(doc, projections):
    """Find explicit same-row notation table pairs with original cell paths."""
    nodes = {n["node_id"]: n for n in doc["nodes"]}
    rows = defaultdict(list)
    for p in projections:
        node = nodes[p["node_ids"][0]]
        if node["type"] != "table_cell":
            continue
        path = node["locators"][0].get("path", "")
        if not re.search(r"/t[dh](?:\[\d+\])?$", path):
            continue
        rows[path.rsplit("/", 1)[0]].append(p)
    groups = defaultdict(list)
    for row, ps in rows.items():
        table = re.split(r"/(?:thead|tbody|tfoot)(?:\[\d+\])?/tr|/tr", row)[0]
        groups[table].append(ps)
    return [row for table in groups.values() if any(
        re.search(r"\b(?:notation|symbol|identifier)\b", p["projection_text"], re.I) for row in table for p in row)
            for row in table]


def discover_definitions(doc, projections, reps, evidence):
    """Find literal linked-notation phrases with explicit cue and scope data."""
    units = {u["unit_id"]: u for u in doc["units"] if u["mode"] == "inline"}
    keys = {k: inline_key(doc, u, reps[k]) for k, u in units.items()}
    records = defaultdict(list)

    def add(p, mid, start, end, kind, cue="", override=None):
        """Attach a candidate meaning only to the scoped notation occurrence that supports it."""
        key = keys.get(mid)
        if key is None:
            return
        text = p["projection_text"]
        while start < end and text[start].isspace():
            start += 1
        while start < end and text[end-1].isspace():
            end -= 1
        value = text[start:end]
        if not value or MARKER.search(value):
            return
        forbidden = NEGATIVE.search(text) or REPORTED.search(text) or re.match(r"(?:not\b|[\d=<+])", value, re.I)
        if kind == "direct" and cue in ("is", "be") and not NOUN_START.match(value):
            forbidden = True
        if kind == "apposition" and re.match(r"the\s+(?:value|case|term|expression)\s+of\b", value, re.I):
            forbidden = True
        scope = override or ("section" if SECTION.search(text) else "where" if re.match(r"\s*where\b", text, re.I) else "document")
        eid = evidence.add(p, start, end, kind="definition_phrase")
        sentence = evidence.add(p, kind="definition_context")
        content = evidence.records[eid]["source_segments"]
        if not content or any(seg["exact_quote"] is None for seg in content):
            return
        record = dict(projection_id=p["projection_id"], order=p["reader_order"], mention=mid,
                      section=p["section"], surface_key=key, meaning="".join(seg["exact_quote"] for seg in content),
                      definition_type=kind, source_scope_hint=scope, evidence_ids=[eid, sentence],
                      rejected=bool(forbidden), redefinition=bool(RESET.search(text)), cue=cue)
        identities = {(r["projection_id"], r["evidence_ids"][0], r["definition_type"]) for r in records[key]}
        if (record["projection_id"], eid, kind) not in identities:
            records[key].append(record)

    for p in projections:
        text = p["projection_text"]
        for m in DIRECT.finditer(text):
            add(p, m[1], *m.span("meaning"), "direct", m["cue"].lower())
        for m in REVERSE.finditer(text):
            add(p, m[2], *m.span("meaning"), "reverse")
        for m in APPOSITION.finditer(text):
            add(p, m[2] or m[3], *m.span("before" if m["before"] else "after"), "apposition")
        for m in COORDINATE.finditer(text):
            mids = [mark[2] for mark in MARKER.finditer(m["mentions"]) if mark[1] == "M"]
            phrase = m["phrases"]
            breaks = list(GAP.finditer(phrase))
            boundaries = [0, *[b.end() for b in breaks]]
            stops = [*[b.start() for b in breaks], len(phrase)]
            if len(mids) == len(boundaries):
                for mid, start, end in zip(mids, boundaries, stops, strict=True):
                    add(p, mid, m.start("phrases")+start, m.start("phrases")+end, "coordination")
    for row in table_rows(doc, projections):
        if len(row) == 2:
            marker = MARKER.fullmatch(row[0]["projection_text"].strip())
            text = row[1]["projection_text"]
            if marker and marker[1] == "M" and not MARKER.search(text):
                add(row[1], marker[2], 0, len(text), "table", override="section")
    return records


def link_meanings(occurrences, unit_anchors, discoveries, links, group_sizes, doc):
    """Compare preceding definitions with equation- and section-scoped definitions.

    Parameters
    ----------
    occurrences : iterable of dict
        Notation occurrences with upstream eligibility decisions.
    unit_anchors : dict
        Source anchor indexed by display unit.
    discoveries : dict
        Candidate definition phrases indexed by normalized notation key.
    links : iterable of dict
        Resolved equation references and their source projections.
    group_sizes : dict
        Display-group sizes used to disambiguate references and where clauses.
    doc : dict
        Document units and pinned document identity.

    Returns
    -------
    list of dict
        Considered definition candidates with eligibility and reasons.
    list of dict
        Resolved, ambiguous or missing senses and occurrence references.

    Notes
    -----
    The preceding arm selects the nearest eligible earlier phrase. The scoped
    arm prefers explicit equation linkage or local specificity, then applies
    redefinitions within that scope. Competing meanings at the same priority
    remain ambiguous.
    """
    units = {u["unit_id"]: u for u in doc["units"]}
    reference_targets = defaultdict(set)
    for link in links:
        if link["state"] == "resolved" and len(link["target_ids"]) == 1:
            reference_targets[link["projection_id"]].add(link["target_ids"][0])
    candidates, senses = [], []
    keyed_senses = {}
    for occurrence in occurrences:
        if occurrence["decision"] == "excluded":
            continue
        unit = units[occurrence["unit_id"]]
        anchor = unit_anchors[unit["unit_id"]]
        options = discoveries[occurrence["surface_key"]]
        for mode in ("preceding", "scoped"):
            considered = []
            if occurrence["decision"] == "included" and anchor is not None:
                for row in options:
                    distance = anchor["reader_order"] - row["order"]
                    targets = reference_targets[row["projection_id"]]
                    target_match = bool(targets) and all(group_applies(t, unit, group_sizes) for t in targets)
                    same = row["section"] == anchor["section"]
                    where = row["source_scope_hint"] == "where"
                    eligible = (distance >= 0 and row["definition_type"] == "direct") if mode == "preceding" else (
                        target_match or not targets and (
                            same and where and -1 <= distance <= 0 and group_sizes[unit["group_id"]] == 1 or
                            not where and distance >= 0 and (same or row["source_scope_hint"] == "document")
                        ))
                    if mode == "preceding" and where and not (same and distance == 0):
                        eligible = False
                    specificity = (3 if target_match or where and eligible else 2 if same else 1)
                    affordable = eligible and not row["rejected"]
                    considered.append((row, distance, specificity, affordable, target_match))
            ok = [r for r in considered if r[3]]
            winners = []
            if mode == "preceding" and ok:
                winners = [min(ok, key=lambda x: (x[1], x[0]["evidence_ids"][0]))]
            if mode == "scoped" and ok:
                priority = max(r[2] for r in ok)
                group = [r for r in ok if r[2] == priority]
                # A redefinition only supersedes earlier definitions within the highest eligible
                # scope for this occurrence.
                resets = [r[0]["order"] for r in group if r[0]["redefinition"]]
                if resets:
                    group = [r for r in group if r[0]["order"] >= max(resets)]
                families = {}
                for r in sorted(group, key=lambda x: (abs(x[1]), x[0]["order"])):
                    families.setdefault(r[0]["meaning"], r)
                winners = list(families.values())
            outcome = ("upstream_unresolved" if occurrence["decision"] != "included" or anchor is None else
                       "ambiguous" if len(winners) > 1 else "supported_explicit" if winners and mode == "scoped" and
                       winners[0][2] >= 2 else "supported_contextual" if winners else "missing_not_found")
            win_ids, supporting = [], []
            for row, distance, specificity, affordable, target_match in considered:
                cid = f"d{len(candidates)+1}"
                yes = any(item[0] is row for item in winners)
                if yes:
                    win_ids.append(cid)
                    supporting.extend(row["evidence_ids"])
                candidates.append(dict(candidate_id=cid, occurrence_id=occurrence["occurrence_id"],
                                       evidence_ids=row["evidence_ids"], candidate_definiens_segments=[row["evidence_ids"][0]],
                                       definition_type=row["definition_type"], source_scope_hint=row["source_scope_hint"],
                                       features=dict(distance=distance, specificity=specificity, explicit_reference=target_match,
                                                     cue=row["cue"], redefinition=row["redefinition"], mention=row["mention"]),
                                       arm=mode, decision="ambiguous" if yes and len(winners) > 1 else "accepted" if yes else "rejected",
                                       reason="negated, reported or non-definitional cue" if row["rejected"] else
                                       "selected source phrase" if yes else "outside scope or lower priority",
                                       method_id="link_meanings"))
            # Multiple surviving meanings become explicit alternatives. Choosing one by proximity
            # would erase a real ambiguity.
            source = winners[0][0] if len(winners) == 1 else None
            scope = "equation_local" if source and (winners[0][4] or source["source_scope_hint"] == "where") else (
                source["source_scope_hint"] if source else "unknown")
            identity = (doc["doc_id"], doc["version"], mode, occurrence["surface_key"], outcome,
                        tuple(dict.fromkeys(supporting)), unit["unit_id"] if scope == "equation_local" or not source else None)
            if identity not in keyed_senses:
                sid = "sense-" + sha256(repr(identity).encode()).hexdigest()[:20]
                record = dict(sense_id=sid, doc_id=doc["doc_id"], version=doc["version"], arm=mode,
                              surface_key=occurrence["surface_key"], meaning=source["meaning"] if source else None,
                              resolution_state=outcome, evidence_ids=list(dict.fromkeys(supporting)),
                              scope_node_ids=[source["section"]] if source and source["section"] else [],
                              scope_type=scope, occurrence_ids=[], candidate_ids=[],
                              alternatives=[r[0]["meaning"] for r in winners] if len(winners)>1 else [],
                              qualifiers=dict(scope_recorded=scope != "unknown", candidates_searched=len(options)),
                              method_id="link_meanings")
                keyed_senses[identity] = record
                senses.append(record)
            record = keyed_senses[identity]
            record["occurrence_ids"].append(occurrence["occurrence_id"])
            record["candidate_ids"].extend(win_ids)
    return candidates, senses
