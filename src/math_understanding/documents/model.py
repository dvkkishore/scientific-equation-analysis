"""Use the IDR contract and enforce local cross-record integrity."""



import hashlib
import json
from collections import defaultdict
from pathlib import Path

from jsonschema import Draft202012Validator, validators

ROOT = Path(__file__).resolve().parent
SCHEMA = ROOT / "document.schema.json"
TIMESTAMP = "2026-12-18T00:00:00Z"
VERSION = "fixture-v1"
CAP_CONTRACT = "logical_display_first_25_proposed"


def digest(data):
    """Return a SHA-256 digest for bytes."""
    return hashlib.sha256(data).hexdigest()


def strict_json(data):
    """Reject duplicate object keys before interpreting JSON."""
    def object_pairs(pairs):
        """Reject duplicate record keys before constructing a JSON object."""
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return result
    return json.loads(data, object_pairs_hook=object_pairs)


def artifacts(files, folder, route):
    """Record immutable workspace-local fixture artifacts."""
    result = []
    for path in sorted(files):
        media = {"pdf": "application/pdf", "html": "text/html", "latex": "text/x-tex"}[route]
        result.append(dict(artifact_id=path.relative_to(folder).as_posix(), route=route,
                           media_type=media, sha256=digest(path.read_bytes()),
                           uri=path.relative_to(folder).as_posix(),
                           license="Original synthetic test material; no third-party input",
                           rights_status="synthetic", retrieved_at=TIMESTAMP, version=VERSION,
                           policy_evidence=["Local generated fixture; fixed timestamp marker; no acquisition."]))
    return result


def whole(aid):
    """Locate a whole local artifact without claiming an exact occurrence."""
    return {"artifact_id": aid, "kind": "artifact", "status": "exact", "note": "Whole artifact."}


def ranks(units, prefix, limit=25):
    """Project deterministic first-25 IDs without modifying their occurrences."""
    eligible = sorted((u for u in units if u["eligibility"] == "qualifying"),
                      key=lambda u: u["reader_order"])
    return {u["unit_id"]: f"{prefix}-{i}" for i, u in enumerate(eligible[:limit], 1)}


class Document:
    """Build a compact IDR with common identity, context and method audit rules."""

    def __init__(self, case, route, assets, method, version, policy, run_id):
        """Create a route run with source status and an article root when available."""
        self.method = method
        self.version = version
        self.policy = policy
        self.labels = {}
        self.unresolved = []
        self.pending = []
        self.data = dict(schema_version="0.1.0", doc_id=f"fixture:{case}", arxiv_base_id=None,
                         version=VERSION, document_kind="synthetic", title=case, artifacts=assets,
                         source_status=[], nodes=[], spans=[], groups=[], units=[], representations=[],
                         references=[], order_status="provisional", cap_policy=CAP_CONTRACT,
                         export_readiness="research_only", manifest_id=run_id, audit={})
        self.attempt(route, "available" if assets else "absent",
                     [asset["artifact_id"] for asset in assets], "Original local synthetic input.")
        self.root = self.node("article", None, whole(assets[0]["artifact_id"])) if assets else None

    def attempt(self, route, state, ids, detail):
        """Record one distinct route or attempt state."""
        self.data["source_status"].append(dict(route=route, state=state, artifact_ids=ids, detail=detail))

    def node(self, kind, parent, locator, status="ok"):
        """Add a child in the adapter's inferred document order."""
        order = len(self.data["nodes"])
        node = dict(node_id=f"n{order + 1}", type=kind, parent_id=parent and parent["node_id"],
                    child_ids=[], span_ids=[], reader_order=order, source_order=order,
                    locators=[locator], status=status)
        self.data["nodes"].append(node)
        if parent:
            parent["child_ids"].append(node["node_id"])
        return node

    def span(self, node, kind, raw_text, locator, occurrence=None, status="ok"):
        """Append a mixed-content span with optional occurrence anchor."""
        order = len(self.data["spans"])
        span = dict(span_id=f"s{order + 1}", node_id=node["node_id"], kind=kind, order=order,
                    raw_text=raw_text, occurrence_id=occurrence, locators=[locator], status=status)
        self.data["spans"].append(span)
        node["span_ids"].append(span["span_id"])
        return span

    def unit(self, node, locators, *, group=None, labels=(), tags=(), fragments=(),
             status="ok", warning=None, source_order=None):
        """Add an occurrence whose internal ID is independent of capped IDs."""
        ordinal = len(self.data["units"])
        key = f"u{ordinal + 1}"
        anchor = group["anchor_span_id"] if group else self.span(
            node, "inline_math", None, locators[0], key)["span_id"]
        unit = dict(unit_id=key, mode="display" if group else "inline",
                    group_id=group and group["group_id"], anchor_span_id=anchor,
                    reader_order=ordinal, source_order=ordinal if source_order is None else source_order,
                    eligibility="qualifying" if group else "excluded_inline", status=status,
                    labels=list(labels), tags=list(tags), fragment_ids=list(fragments),
                    representation_ids=[], context_span_ids=[], locators=locators, export_id=None,
                    warnings=[warning] if warning else [])
        self.data["units"].append(unit)
        if group:
            group["unit_ids"].append(key)
        for label in labels:
            self.bind(label, key)
        return unit

    def bind(self, label, identifier):
        """Associate a literal label with an occurrence without discarding duplicates."""
        if label:
            self.labels.setdefault(label, set()).add(identifier)

    def group(self, node, locator, environment, role, fragments, alternatives, status="ok"):
        """Create a displayed group and its ordered physical fragment evidence."""
        key = f"g{len(self.data['groups']) + 1}"
        anchor = self.span(node, "display_anchor", None, locator, key, status)
        group = dict(group_id=key, node_id=node["node_id"], anchor_span_id=anchor["span_id"],
                     display=True, environment=environment, role=role, fragments=[
                         dict(fragment_id=f"{key}:f{i + 1}", order=i, role=kind, locators=[loc])
                         for i, (kind, loc) in enumerate(fragments)
                     ], unit_ids=[], labels=[], tags=[], alternate_unit_counts=sorted(set(alternatives)),
                     status=status, locators=[locator])
        self.data["groups"].append(group)
        return group

    def representation(self, unit, kind, value, origin, *, status="ok", parent=None,
                       locators=None, tokens=None, nodes=None, edges=None, warning=None, method=None):
        """Save preserved or derived mathematical evidence with provenance."""
        key = f"r{len(self.data['representations']) + 1}"
        method_id, version = method or (self.method, self.version)
        rep = dict(rep_id=key, unit_id=unit["unit_id"], kind=kind, value=value,
                   origin=origin, parent_rep_id=parent and parent["rep_id"], method_id=method_id,
                   method_version=version, status=status, locators=locators or unit["locators"],
                   tokens=tokens or [], tree_nodes=nodes or [], tree_edges=edges or [],
                   assumptions=[], warnings=[warning] if warning else [])
        self.data["representations"].append(rep)
        unit["representation_ids"].append(key)
        return rep

    def reference(self, node, text, label, locator, kind="equation"):
        """Preserve a literal reference; resolve after the full document is read."""
        span = self.span(node, "ref", text, locator)
        self.pending.append((span, label, kind))

    def event(self, method, version, status, detail, inputs=(), outputs=(), warnings=()):
        """Append a named method execution or explicit non-execution event."""
        events = self.data["audit"].setdefault(method, [])
        events.append(dict(event_id=f"{method}:{len(events) + 1}", version=version,
                           config_id=self.policy, status=status, detail=detail, input_ids=list(inputs),
                           output_ids=list(outputs), warnings=list(warnings)))

    def finish(self, status="ok", detail="Parsed local synthetic fixture."):
        """Resolve reference edges and add outcome and companion method events."""
        for span, label, kind in self.pending:
            targets = sorted(self.labels.get(label, ()))
            resolution = {0: "dangling", 1: "resolved"}.get(len(targets), "ambiguous")
            self.data["references"].append(dict(
                ref_id=f"ref{len(self.data['references']) + 1}", from_span_id=span["span_id"],
                raw_label=label, type=kind, target_ids=targets, resolution=resolution,
                locators=span["locators"]))
        reference_spans = defaultdict(list)
        for ref in self.data["references"]:
            for target in ref["target_ids"]:
                reference_spans[target].append(ref["from_span_id"])
        spans = self.data["spans"]
        for unit in self.data["units"]:
            index = int(unit["anchor_span_id"][1:]) - 1
            anchor = spans[index]
            local = [s for s in spans[max(0, index - 2):index + 3] if abs(s["order"] - anchor["order"]) <= 2
                     and s["span_id"] != anchor["span_id"] and s["kind"] != "display_anchor"]
            referenced = reference_spans[unit["unit_id"]] + reference_spans[unit["group_id"]]
            unit["context_span_ids"] = sorted({s["span_id"] for s in local} | set(referenced),
                                              key=lambda identifier: int(identifier[1:]))
        if self.unresolved or status in ("failed", "unsupported", "not_attempted"):
            self.data["export_readiness"] = "blocked"
        if self.unresolved:
            self.data["order_status"] = "ambiguous"
            status = "partial" if status == "ok" else status
        if status == "failed":
            self.data["source_status"][-1]["state"] = "parse_failure"
            self.data["source_status"][-1]["detail"] = detail
        keys = {"nodes": "node_id", "spans": "span_id", "groups": "group_id", "units": "unit_id",
                "representations": "rep_id", "references": "ref_id"}
        self.event(self.method, self.version, status, detail,
                   [a["artifact_id"] for a in self.data["artifacts"]],
                   [record[key] for name, key in keys.items() for record in self.data[name]],
                   self.unresolved)
        return self.data


def indexed(records, key):
    """Index an entity list and reject duplicate identifiers."""
    index = {item[key]: item for item in records}
    require(len(index) == len(records), "Repeated " + key)
    return index


def require(condition, reason):
    """Raise a meaningful integrity error independent of optimized mode."""
    if not condition:
        raise ValueError(reason)


VALIDATOR = Draft202012Validator(strict_json(SCHEMA.read_bytes()), format_checker=Draft202012Validator.FORMAT_CHECKER)


def discriminate_locator(validator, alternatives, instance, schema):
    """Skip disjoint locator branches whose required kind has a different const."""
    if isinstance(instance, dict) and len(alternatives) == 4:
        kinds = [a.get("properties", {}).get("kind", {}).get("const")
                 if "kind" in a.get("required", ()) else None for a in alternatives]
        if set(kinds) == {"dom", "tex", "pdf", "artifact"} and instance.get("kind") in kinds:
            i = kinds.index(instance["kind"])
            yield from validator.descend(instance, alternatives[i], schema_path=i)
            return
    yield from Draft202012Validator.VALIDATORS["oneOf"](validator, alternatives, instance, schema)


REAL_VALIDATOR = validators.extend(Draft202012Validator, {"oneOf": discriminate_locator})(
    VALIDATOR.schema, format_checker=Draft202012Validator.FORMAT_CHECKER)


def validate(doc, resolve):
    """Verify that a document record remains bound to its original artifacts.

    Parameters
    ----------
    doc : dict
        Structured document with units, groups, representations and audit events.
    resolve : object
        Resolver that reads the bound artifact bytes and checks each source locator.

    Raises
    ------
    jsonschema.ValidationError
        The document fails the applicable structured record schema.
    ValueError
        A digest, version, locator, identifier, graph link or ordering invariant fails.

    Notes
    -----
    Validation checks source bytes and their version before following locators through
    nested records. Reader order is checked separately from source order because routes
    can preserve different physical layouts.
    """
    (REAL_VALIDATOR if doc.get("document_kind") == "arxiv" else VALIDATOR).validate(doc)
    ai = indexed(doc["artifacts"], "artifact_id")
    ni = indexed(doc["nodes"], "node_id")
    si = indexed(doc["spans"], "span_id")
    gi = indexed(doc["groups"], "group_id")
    ui = indexed(doc["units"], "unit_id")
    ri = indexed(doc["representations"], "rep_id")
    xi = indexed(doc["references"], "ref_id")
    fi = indexed([f for group in gi.values() for f in group["fragments"]], "fragment_id")
    ei = indexed([e for events in doc["audit"].values() for e in events], "event_id")
    entities = [ai, ni, si, gi, ui, ri, xi, fi, ei]
    all_ids = set().union(*entities)
    require(len(all_ids) == sum(map(len, entities)), "Cross-type ID collision")
    digests = {key: resolve.artifact(asset) for key, asset in ai.items()}
    for key, asset in ai.items():
        require(digest(digests[key]) == asset["sha256"], "Artifact hash mismatch: " + key)
        if doc["document_kind"] == "arxiv" and not any(
                asset["artifact_id"] in a["artifact_ids"] and a["state"] == "version_mismatch"
                for a in doc["source_status"]):
            require(asset["version"] == doc["version"], "Artifact version mismatch")
    attempted = set()
    for attempt in doc["source_status"]:
        ids = attempt["artifact_ids"]
        require(len(set(ids)) == len(ids) and all(key in ai and ai[key]["route"] == attempt["route"] for key in ids),
                "Invalid attempt/artifact link")
        require(attempt["state"] != "available" or ids, "Available route lacks artifacts")
        attempted.update(ids)
    require(attempted == set(ai), "Untracked artifacts")

    # Check nested locators too. A valid top-level display can still contain an unbound
    # representation or source fragment.
    def walk_locations(value):
        """Visit every locator including nested fragments and representations."""
        if isinstance(value, dict):
            for loc in value.get("locators", []):
                require(loc["artifact_id"] in ai, "Dangling locator")
                resolve.locator(loc, digests[loc["artifact_id"]], doc)
            for child in value.values():
                walk_locations(child)
        elif isinstance(value, list):
            for child in value:
                walk_locations(child)
    walk_locations(doc)

    for records, fields in ((ni, ("reader_order", "source_order")), (si, ("order",)),
                            (ui, ("reader_order", "source_order"))):
        for field in fields:
            require(len({record[field] for record in records.values()}) == len(records),
                    "Duplicate " + field)
    # These are internal ordered sequences. Source order is checked for uniqueness above and can
    # contain gaps.
    for records, field in ((ni, "reader_order"), (si, "order"), (ui, "reader_order")):
        require([record[field] for record in records.values()] == list(range(len(records))),
                "Noncontiguous " + field)
    roots = [n for n in ni.values() if n["parent_id"] is None]
    require(len(roots) == min(1, len(ni)) and all(n["type"] == "article" for n in roots), "Invalid node root")
    children_by_parent = defaultdict(list)
    spans_by_node = defaultdict(list)
    units_by_group = defaultdict(list)
    reps_by_unit = defaultdict(list)
    for k, n in ni.items():
        children_by_parent[n["parent_id"]].append(k)
    for k, s in si.items():
        spans_by_node[s["node_id"]].append(k)
    for k, u in ui.items():
        units_by_group[u["group_id"]].append(k)
    for k, r in ri.items():
        reps_by_unit[r["unit_id"]].append(k)
    span_ids = set(si)
    reference_targets = set(ni) | set(gi) | set(ui)
    for key, node in ni.items():
        parent = node["parent_id"]
        if parent is not None:
            require(parent in ni and key in ni[parent]["child_ids"] and
                    ni[parent]["reader_order"] < node["reader_order"], "Node parent mismatch or cycle")
        require(node["child_ids"] == children_by_parent[key], "Node child mismatch")
        require(node["span_ids"] == spans_by_node[key], "Node span mismatch")
    for span in si.values():
        require(span["node_id"] in ni, "Dangling span node")
        kind, occ = span["kind"], span["occurrence_id"]
        if kind == "display_anchor":
            require(occ in gi and gi[occ]["anchor_span_id"] == span["span_id"], "Bad display anchor")
        elif kind == "inline_math":
            require(occ in ui and ui[occ]["anchor_span_id"] == span["span_id"] and
                    ui[occ]["mode"] == "inline", "Bad inline anchor")
        else:
            require(occ is None, "Unexpected occurrence anchor")
    for key, group in gi.items():
        anchor = si.get(group["anchor_span_id"])
        require(anchor and anchor["node_id"] == group["node_id"] and anchor["occurrence_id"] == key,
                "Group anchor mismatch")
        require(group["unit_ids"] == units_by_group[key],
                "Group unit mismatch")
        require([f["order"] for f in group["fragments"]] == list(range(len(group["fragments"]))),
                "Fragment order")
    for key, unit in ui.items():
        group = gi.get(unit["group_id"])
        require(unit["anchor_span_id"] in si, "Missing occurrence anchor")
        if unit["mode"] == "display":
            require(group and group["display"] and unit["anchor_span_id"] == group["anchor_span_id"] and
                    unit["eligibility"] != "excluded_inline", "Display group/eligibility mismatch")
            require(unit["fragment_ids"] and set(unit["fragment_ids"]) <=
                    {f["fragment_id"] for f in group["fragments"]}, "Unowned display fragments")
        else:
            require(unit["eligibility"] == "excluded_inline" and unit["group_id"] is None and
                    not unit["fragment_ids"], "Inline eligibility mismatch")
        require(unit["representation_ids"] == reps_by_unit[key],
                "Unowned representation")
        require(set(unit["context_span_ids"]) <= span_ids and
                unit["anchor_span_id"] not in unit["context_span_ids"], "Invalid context link")
    validate_representations(ri, ui, doc["audit"])
    for ref in xi.values():
        targets = ref["target_ids"]
        require(ref["from_span_id"] in si and si[ref["from_span_id"]]["kind"] == "ref", "Bad reference span")
        require(len(set(targets)) == len(targets) and set(targets) <= reference_targets,
                "Bad reference target")
        size = len(targets)
        require((ref["resolution"] == "resolved" and size == 1) or
                (ref["resolution"] == "ambiguous" and size > 1) or
                (ref["resolution"] in ("dangling", "unresolved") and size == 0), "Reference state mismatch")
    for event in ei.values():
        require(set(event["input_ids"] + event["output_ids"]) <= all_ids, "Audit links unresolved")
    emitted = {key for e in ei.values() for key in e["output_ids"]}
    require(set(ui) <= emitted and set(ri) <= emitted, "Missing method evidence for outputs")
    eligible = sorted((u for u in ui.values() if u["eligibility"] == "qualifying"),
                      key=lambda unit: unit["reader_order"])
    expected = {}
    if doc["document_kind"] == "arxiv" and doc["export_readiness"] == "validated":
        require(doc["order_status"] == "verified", "Unverified export order")
        boundary = eligible[min(25, len(eligible)) - 1]["reader_order"] if eligible else len(ui)
        require(not any(u["eligibility"] == "ambiguous" and u["reader_order"] <= boundary
                        for u in ui.values()), "Ambiguity within capped sequence")
        require(all(u["status"] not in ("failed", "unsupported", "ambiguous") for u in eligible[:25]),
                "Unresolved qualifying unit before the cap")
        expected = ranks(ui.values(), doc["arxiv_base_id"])
    require({k: u["export_id"] for k, u in ui.items() if u["export_id"] is not None} == expected,
            "Illegal export IDs or cap")


def validate_representations(reps, units, audit):
    """Check provenance, token offsets, owner-local parents and tree integrity."""
    seen = set()
    indexed([t for rep in reps.values() for t in rep["tokens"]], "token_id")
    method_outputs = {(method, event["version"], key) for method, events in audit.items()
                      for event in events for key in event["output_ids"]}
    for key, rep in reps.items():
        parent = rep["parent_rep_id"]
        require(rep["unit_id"] in units and (rep["method_id"], rep["method_version"], key) in method_outputs,
                "Unowned representation or missing named audit")
        if parent:
            require(parent in seen and reps[parent]["unit_id"] == rep["unit_id"], "Bad parent or cycle")
        if rep["kind"] == "raw_tex":
            require(rep["origin"] == "author_source" and not parent, "Raw TeX provenance")
        require(rep["status"] != "ok" or rep["value"] is not None, "Successful representation lacks value")
        local = indexed(rep["tokens"], "token_id")
        allowed = {t["token_id"] for t in reps[parent]["tokens"]} if parent else set()
        previous = 0
        for token in local.values():
            a, b = token["start_cp"], token["end_cp"]
            require(rep["value"] is not None and previous <= a < b <= len(rep["value"]) and
                    rep["value"][a:b] == token["value"], "Token range/content mismatch")
            require(set(token["source_token_ids"]) <= allowed, "Unowned source token")
            if token["mapping_status"] == "mapped":
                require(token["source_token_ids"], "Missing token mapping")
            previous = b
        nodes = indexed(rep["tree_nodes"], "tree_node_id")
        edges = rep["tree_edges"]
        children = {edge["to_id"] for edge in edges}
        require(len(children) == len(edges), "Multiple parents or duplicate tree edge")
        require(len({(e["from_id"], e["argument_index"]) for e in edges}) == len(edges),
                "Duplicate tree argument position")
        require(all(edge["from_id"] in nodes and edge["to_id"] in nodes for edge in edges), "Dangling tree edge")
        require(all(set(node["token_ids"]) <= (set(local) | allowed) for node in nodes.values()), "Dangling tree token")
        if nodes:
            roots = set(nodes) - children
            reached = set(roots)
            while True:
                extended = reached | {edge["to_id"] for edge in edges if edge["from_id"] in reached}
                if extended == reached:
                    break
                reached = extended
            require(len(roots) == 1 and reached == set(nodes), "Cyclic or disconnected tree")
        seen.add(key)


class LocalResolver:
    """Resolve local fixture paths without authorizing reading outside the suite."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        """Cache parsed DOM and PDF metadata by artifact digest during one run."""
        self.dom = {}
        self.pdf = {}
        self.byte_hashes = {}
        self.dom_checks = set()

    def cached_digest(self, data):
        """Hash immutable artifact bytes once while retaining their identity."""
        key = id(data)
        if key not in self.byte_hashes:
            self.byte_hashes[key] = (data, digest(data))
        return self.byte_hashes[key][1]

    def artifact(self, record):
        """Read a synthetic workspace artifact or embedded exemplar."""
        if "fixture_content_utf8" in record:
            return record["fixture_content_utf8"].encode()
        path = (self.folder / record["uri"]).resolve()
        require(path.is_relative_to(self.folder), "Fixture URI outside local fixture root")
        return path.read_bytes()

    def locator(self, locator, data, doc):
        """Verify offsets, DOM resolution, PDF frame and include chain."""
        kind = locator["kind"]
        if kind == "tex":
            start, end = locator["byte_range"]
            require(0 <= start < end <= len(data), "TeX byte range out of bounds")
            data[start:end].decode("utf-8")
            require(locator["archive_path"] == locator["artifact_id"] and
                    locator["include_chain"] and locator["include_chain"][-1] == locator["archive_path"] and
                    len(set(locator["include_chain"])) == len(locator["include_chain"]) and
                    set(locator["include_chain"]) <= {a["artifact_id"] for a in doc["artifacts"]}, "Invalid include chain")
        elif kind == "dom":
            from lxml import etree, html
            key = self.cached_digest(data)
            if key not in self.dom:
                embedded = any(a["artifact_id"] == locator["artifact_id"] and "fixture_content_utf8" in a
                               for a in doc["artifacts"])
                if embedded:
                    self.dom[key] = etree.fromstring(data, etree.XMLParser(
                        no_network=True, load_dtd=False, resolve_entities=False))
                else:
                    self.dom[key] = html.fromstring(data, parser=etree.HTMLParser(no_network=True, encoding="utf-8"))
            signature = (key, locator["path"], locator.get("anchor"),
                         tuple(locator.get("text_codepoint_range") or ()))
            if signature in self.dom_checks:
                return
            matches = self.dom[key].xpath(locator["path"])
            require(len(matches) == 1, "DOM locator is not unique")
            if locator.get("anchor"):
                require(matches[0].get("id") == locator["anchor"], "DOM anchor mismatch")
            if locator.get("text_codepoint_range"):
                start, end = locator["text_codepoint_range"]
                require(0 <= start < end <= len("".join(matches[0].itertext())), "DOM range invalid")
            self.dom_checks.add(signature)
        elif kind == "pdf":
            import pymupdf
            key = self.cached_digest(data)
            if key not in self.pdf:
                with pymupdf.open(stream=data, filetype="pdf") as handle:
                    self.pdf[key] = [page.rotation for page in handle]
            index = locator["page"] - 1
            x0, y0, x1, y1 = locator["bbox"]
            require(0 <= index < len(self.pdf[key]) and self.pdf[key][index] == locator["rotation_deg"] and
                    x0 < x1 and y0 < y1, "Invalid PDF frame/page/box")
