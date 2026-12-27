"""Mapped sentences, literal source evidence, and reference candidates."""

import re
from collections import defaultdict
from hashlib import sha256

MARKER = re.compile(r"⟦([MDR]):([a-zA-Z0-9_.:-]+)⟧")
BOUNDARY = re.compile(r"[.!?](?=\s+|$)")
ABBREVIATION = re.compile(r"(?:\b(?:Eqs?|Fig|Dr|Prof|Ref|Sec|al|vs|e\.g|i\.e|etc)|\b[A-Z])\.$", re.I)
LABEL = r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,40}"
REFERENCE = re.compile(r"\b(?:Eq(?:uation)?s?\.?)\s*\((" + LABEL + r")\)"
                       r"(?:(\s*(?:[-–—]|to|and|,)\s*)\((" + LABEL + r")\))?"
                       r"|\\eqref\{(" + LABEL + r")\}", re.I)
ANAPHOR = re.compile(r"\b(?:this|that|above|following|previous) (?:equation|inequality|expression)\b", re.I)


def section_of(node, nodes):
    """Find the nearest recorded section, preserving document-level scope."""
    while node is not None:
        found = nodes[node]
        if found["type"] in ("section", "article"):
            return node
        node = found["parent_id"]
    return None


def block_of(node, nodes):
    """Use recorded paragraph or table/caption structure where present."""
    original = node
    while node is not None:
        found = nodes[node]
        if found["type"] in ("paragraph", "table_cell", "caption", "footnote", "list_item", "article", "section"):
            return node
        node = found["parent_id"]
    return original


def segments(text):
    """Segment sentences without splitting decimal or common reference abbreviations."""
    origin = 0
    for stop in BOUNDARY.finditer(text):
        prefix = text[max(origin, stop.end() - 15):stop.end()]
        if stop[0] == "." and ABBREVIATION.search(prefix):
            continue
        if text[origin:stop.end()].strip():
            yield origin, stop.end()
        origin = stop.end()
    if text[origin:].strip():
        yield origin, len(text)


def project(doc):
    """Create ordered sentence projections with half-open code-point source maps."""
    nodes = {n["node_id"]: n for n in doc["nodes"]}
    refs = {r["from_span_id"]: r for r in doc["references"]}
    blocks, parts, previous = [], [], None
    for span in doc["spans"]:
        sid = span["span_id"]
        block = block_of(span["node_id"], nodes)
        if block != previous:
            parts = []
            blocks.append((block, parts))
            previous = block
        if span["kind"] == "inline_math":
            parts.append((sid, "M", span["occurrence_id"], f"⟦M:{span['occurrence_id']}⟧"))
        elif span["kind"] == "display_anchor":
            parts.append((sid, "D", span["occurrence_id"], f"⟦D:{span['occurrence_id']}⟧"))
        elif sid in refs:
            ref = refs[sid]["ref_id"]
            parts.append((sid, "R", ref, f"⟦R:{ref}⟧"))
        elif span["raw_text"]:
            parts.append((sid, "text", None, span["raw_text"]))
    records = []
    for block, parts in blocks:
        assembled, mapping = [], []
        cursor = 0
        for sid, kind, target, value in parts:
            if kind != "text" and assembled and not assembled[-1][-1].isspace():
                assembled.append(" ")
                mapping.append((cursor, cursor + 1, None, "inserted", None))
                cursor += 1
            assembled.append(value)
            mapping.append((cursor, cursor + len(value), sid, kind, target))
            cursor += len(value)
            if kind != "text":
                assembled.append(" ")
                mapping.append((cursor, cursor + 1, None, "inserted", None))
                cursor += 1
        text = "".join(assembled)
        for start, end in segments(text):
            maps = []
            for a, b, sid, kind, target in mapping:
                i, j = max(a, start), min(b, end)
                if i < j:
                    maps.append(dict(start_cp=i-start, end_cp=j-start, source_span_id=sid, kind=kind,
                                     occurrence_id=target, source_start_cp=i-a if kind == "text" else None,
                                     source_end_cp=j-a if kind == "text" else None))
            seq = len(records)
            records.append(dict(projection_id=f"p{seq+1}", doc_id=doc["doc_id"], node_ids=[block],
                                section=section_of(block, nodes), reader_order=seq,
                                projection_text=text[start:end], mappings=maps,
                                status="partial" if doc["artifacts"][0]["route"] == "pdf" else "mapped",
                                warnings=["PDF line boundaries are provisional."] if doc["artifacts"][0]["route"] == "pdf" else []))
    return records


class Evidence:
    """Store exact extractive segments and original locators for derived placeholders."""

    def __init__(self, doc):
        """Index the document spans and representations used to substantiate projected evidence."""
        self.doc = doc
        self.spans = {s["span_id"]: s for s in doc["spans"]}
        self.records = {}

    def add(self, projection, start=None, end=None, kind="context"):
        """Bind part of a projection without inventing text across source discontinuities."""
        start = 0 if start is None else start
        end = len(projection["projection_text"]) if end is None else end
        result = []
        for m in projection["mappings"]:
            i, j = max(start, m["start_cp"]), min(end, m["end_cp"])
            if i >= j or m["kind"] == "inserted":
                continue
            s = self.spans[m["source_span_id"]]
            row = dict(input_span_id=s["span_id"], locators=s["locators"], kind=m["kind"],
                       occurrence_id=m["occurrence_id"], start_cp=None, end_cp=None, exact_quote=None)
            if m["kind"] == "text":
                a = m["source_start_cp"] + i - m["start_cp"]
                b = a + j - i
                row.update(start_cp=a, end_cp=b, exact_quote=s["raw_text"][a:b])
            elif m["kind"] == "R" and s["raw_text"]:
                row.update(start_cp=0, end_cp=len(s["raw_text"]), exact_quote=s["raw_text"])
            result.append(row)
        ident = (projection["projection_id"], start, end, kind)
        eid = "e-" + sha256(repr(ident).encode()).hexdigest()[:20]
        self.records[eid] = dict(evidence_id=eid, doc_id=self.doc["doc_id"],
                                 projection_id=projection["projection_id"], start_cp=start, end_cp=end,
                                 source_segments=result, origin="geometry" if projection["status"] == "partial" else "raw_text",
                                 kind=kind, status="mapped")
        return eid


def indexes(doc):
    """Build separate native label and printed tag indexes across all cap positions."""
    groups = {g["group_id"]: g for g in doc["groups"]}
    units = {u["unit_id"]: u for u in doc["units"] if u["mode"] == "display"}
    labels, tags = defaultdict(set), defaultdict(set)
    for key, record in (*groups.items(), *units.items()):
        for label in record["labels"]:
            labels[label].add(key)
        for tag in record["tags"]:
            value = tag.strip().strip("()")
            if re.fullmatch(LABEL, value):
                tags[value].add(key)
    for key, candidates in tags.items():
        for uid in set(candidates) & units.keys():
            candidates.discard(units[uid]["group_id"])
    return labels, tags


def range_targets(left, right, tags, order):
    """Resolve a bounded printed-label range only with complete ordered anchors."""
    if not (left.isascii() and right.isascii() and left.isdecimal() and right.isdecimal()):
        return []
    start, stop = int(left), int(right)
    if not 0 <= stop-start < 25:
        return []
    choices = [tags.get(str(k), set()) for k in range(start, stop+1)]
    if any(len(x) != 1 for x in choices):
        return []
    targets = [next(iter(c)) for c in choices]
    ranks = [order[t] for t in targets]
    return targets if all(a < b for a, b in zip(ranks, ranks[1:])) else []


def visible_reference_text(projection, spans):
    """Expose visible link text to the text arm without using its native target."""
    pieces, mapping = [], []
    for m in projection["mappings"]:
        a, b = m["start_cp"], m["end_cp"]
        if m["kind"] == "R":
            raw = spans[m["source_span_id"]]["raw_text"]
            if raw:
                pieces.append(raw)
                mapping.extend([(a, b)] * len(raw))
                continue
        pieces.append(projection["projection_text"][a:b])
        mapping.extend((i, i+1) for i in range(a, b))
    return "".join(pieces), mapping


def references(doc, projections, evidence):
    """Compare native, text and union reference evidence without forced attribution."""
    labels, tags = indexes(doc)
    units = {u["unit_id"]: u for u in doc["units"]}
    order = {k: v["reader_order"] for k, v in units.items()}
    for g in doc["groups"]:
        order[g["group_id"]] = min((order[u] for u in g["unit_ids"]), default=-1)
    natives = {r["ref_id"]: r for r in doc["references"] if r["type"] == "equation"}
    links = []

    def add(p, interval, raw, targets, kind, state, rid=None, alternatives=()):
        """Record one source mention with all target IDs and alternatives."""
        links.append(dict(ref_link_id=f"ref-{len(links)+1}", doc_id=doc["doc_id"], raw_label=raw,
                          source_evidence_ids=[evidence.add(p, *interval, kind="reference")],
                          projection_id=p["projection_id"], idr_ref_id=rid, target_ids=list(targets),
                          link_type=kind, state=state, method_id="references", candidates=list(alternatives)))

    for p in projections:
        text = p["projection_text"]
        for match in MARKER.finditer(text):
            if match[1] == "R" and (native := natives.get(match[2])):
                add(p, match.span(), native["raw_label"], native["target_ids"], "explicit_native",
                    native["resolution"], native["ref_id"], native["target_ids"])
        lexical, mapping = visible_reference_text(p, evidence.spans)
        for match in REFERENCE.finditer(lexical):
            interval = (mapping[match.start()][0], mapping[match.end()-1][1])
            left, join, right, alias = match.groups()
            catalog = labels if alias else tags
            choices = sorted(catalog.get(alias or left, ()))
            if right:
                if join.strip().lower() in ("-", "–", "—", "to"):
                    targets = range_targets(left, right, tags, order)
                    add(p, interval, match[0], targets, "explicit_text", "resolved" if targets else "unresolved",
                        alternatives=sorted(set(choices) | tags.get(right, set())))
                    continue
                r = sorted(tags.get(right, ()))
                if len(choices) == len(r) == 1:
                    add(p, interval, match[0], list(dict.fromkeys(choices + r)), "explicit_text", "resolved",
                        alternatives=choices + r)
                    continue
                add(p, interval, match[0], [], "explicit_text", "unresolved",
                    alternatives=sorted(set(choices+r)))
                continue
            state = "resolved" if len(choices) == 1 else "ambiguous" if choices else "dangling"
            add(p, interval, match[0], choices if state != "dangling" else [], "explicit_text", state,
                alternatives=choices)
        for match in ANAPHOR.finditer(text):
            add(p, match.span(), match[0], [], "anaphoric", "unresolved")
    return links
