"""Assemble and verify the semantic sidecar without changing any IDR record."""

import json
import re
from collections import defaultdict
from pathlib import Path

from math_understanding.documents.model import digest, require
from math_understanding.documents.mathml import xml_parse

from math_understanding.extraction.notation_tokens import by_unit, display_sources, identifiers
from math_understanding.extraction.source_spans import Evidence, project, references
from math_understanding.extraction.lexical_semantics import discover_definitions, link_meanings, name_info

VERSION = "semantic-v0.1"


def strict_read(data):
    """Reject duplicate keys and nonfinite JSON constants."""
    def pairs(items):
        """Reject duplicate JSON object keys rather than silently taking the last value."""
        found = dict(items)
        require(len(found) == len(items), "Duplicate JSON key")
        return found

    def constant(value):
        """Reject the nonfinite number extensions accepted by the default JSON parser."""
        raise ValueError(f"Nonfinite JSON constant: {value}")

    return json.loads(data, object_pairs_hook=pairs, parse_constant=constant)


def write(path: Path, value, *, compact=False):
    """Write strict deterministic UTF-8 output atomically inside the authorized workdir."""
    path.parent.mkdir(parents=True, exist_ok=True)
    options = dict(separators=(",", ":")) if compact else dict(indent=2)
    encoded = (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, **options) + "\n").encode()
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(encoded)
    temp.replace(path)
    return digest(encoded)


def immutable_hash(data):
    """Check that the parsed in-memory IDR is unchanged across extraction."""
    return digest(json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode())


def document_manifest(doc, idr_hash):
    """Bind the sidecar to the exact original IDR and acquisition artifacts."""
    event = next(iter(doc["audit"].values()))[-1]
    return dict(doc_id=doc["doc_id"], arxiv_base_id=doc["arxiv_base_id"], version=doc["version"],
                idr_hash=idr_hash, artifact_hashes={r["artifact_id"]: r["sha256"] for r in doc["artifacts"]},
                ingestion_run_id=doc["manifest_id"], cap_policy=doc["cap_policy"], group_policy=event["config_id"],
                ingestion_methods={k: v[-1]["version"] for k, v in doc["audit"].items()},
                source_status=doc["source_status"], status="verified_structure",
                warnings=["ingestion order and scientific fidelity remain provisional."]
                if doc["document_kind"] == "arxiv" else [])


def surfaces(doc, occurrences, senses):
    """Index scoped structured occurrences and all associated paper/equation references."""
    groups = defaultdict(list)
    by_occurrence = defaultdict(list)
    for sense in senses:
        if sense["arm"] == "scoped":
            for oid in sense["occurrence_ids"]:
                by_occurrence[oid].append(sense)
    for o in occurrences:
        if o["arm"] == "structured" and o["decision"] == "included":
            groups[o["surface_key"]].append(o)
    index = []
    for key, rows in groups.items():
        variants = defaultdict(list)
        for occurrence in rows:
            variants[occurrence["raw_notation"]].append(occurrence["occurrence_id"])
        ids = [row["occurrence_id"] for row in rows]
        index.append(dict(surface_key=key, raw_variants=dict(variants), included_occurrence_ids=ids,
                          sense_ids=sorted({s["sense_id"] for oid in ids for s in by_occurrence[oid]}),
                          unresolved_occurrence_ids=[oid for oid in ids if not any(
                              s["meaning"] is not None for s in by_occurrence[oid])],
                          paper_refs=[doc["arxiv_base_id"]] if doc["arxiv_base_id"] else [],
                          fixture_refs=[doc["doc_id"]] if not doc["arxiv_base_id"] else [],
                          unit_refs=list(dict.fromkeys(r["unit_id"] for r in rows)),
                          equation_refs=sorted({r["export_id"] for r in rows if r["export_id"]}),
                          method_id="surfaces"))
    return index


def extract(doc, idr_hash, targets, run_id):
    """Execute the fixed semantic arms for the explicitly selected display targets."""
    before = immutable_hash(doc)
    manifest = document_manifest(doc, idr_hash)
    evidence = Evidence(doc)
    projections = project(doc)
    refs = references(doc, projections, evidence)
    reps = by_unit(doc)
    units = {u["unit_id"]: u for u in doc["units"]}
    groups = {g["group_id"]: g for g in doc["groups"]}
    group_sizes = {k: len(v["unit_ids"]) for k, v in groups.items()}
    discoveries = discover_definitions(doc, projections, reps, evidence)
    equations, all_occurrences, anchors = [], [], {}
    for key in targets:
        u = units[key]
        require(u["mode"] == "display" and u["eligibility"] == "qualifying", "Invalid diagnostic target")
        sources = display_sources(doc, u, reps[key], groups[u["group_id"]])
        options, anchors[key] = name_info(u, projections, refs, group_sizes, evidence)
        for mode in ("raw", "structured"):
            all_occurrences.extend(identifiers(doc, u, sources, mode))
        lexical = next((r for r in sources[0] if r["kind"] in ("raw_tex", "converter_tex", "reconstructed_tex")), None) if len(sources) == 1 else None
        faithful = lexical if lexical and lexical["kind"] == "raw_tex" and lexical["status"] == "ok" and (
            doc["document_kind"] == "synthetic" or u["export_id"]) else None
        output = options["reference_union"]
        refs_to = [r["ref_link_id"] for r in refs if key in r["target_ids"] or u["group_id"] in r["target_ids"]]
        equations.append(dict(doc_id=doc["doc_id"], unit_id=key, export_id=u["export_id"], group_id=u["group_id"],
                              faithful_rep_id=faithful["rep_id"] if faithful else None,
                              equation_latex=faithful["value"] if faithful else None,
                              observed_single_fragment_rep_id=lexical["rep_id"] if lexical else None,
                              name=output["name"], info_links=output["info_links"], comparison_arms=options,
                              ref_link_ids=refs_to, anchor_projection_id=anchors[key]["projection_id"] if anchors[key] else None,
                              representation_status="exact_fixture_source" if faithful else "unverified_single_fragment"
                              if lexical else "fragment_only" if len(sources) > 1 else "upstream_unresolved",
                              scope_status="diagnostic" if anchors[key] else "upstream_unresolved",
                              warnings=[] if faithful else ["Complete faithful author LaTeX is unverified."],
                              audit=["semantic.semantics.name_info", "semantic.notation.identifiers"]))
    candidates, senses = link_meanings([o for o in all_occurrences if o["arm"] == "structured"],
                                      anchors, discoveries, refs, group_sizes, doc)
    # Keep occurrence comparison independent from scope arms.
    surface_index = surfaces(doc, all_occurrences, senses)
    metrics = {
        "semantic.projection.project": (len(doc["spans"]), len(projections)),
        "semantic.projection.references": (len(doc["references"]), len(refs)),
        "semantic.semantics.name_info": (len(targets), len(equations)),
        "semantic.notation.identifiers": (len(targets), len(all_occurrences)),
        "semantic.semantics.discover_definitions": (len(projections), sum(map(len, discoveries.values()))),
        "semantic.semantics.link_meanings": (sum(o["arm"] == "structured" for o in all_occurrences), len(candidates)),
        "semantic.sidecar.surfaces": (len(all_occurrences), len(surface_index)),
    }
    audit = {method: dict(version="1", run_id=run_id, config="fixed-baselines",
                          doc_id=doc["doc_id"], inputs=ins, outputs=outs, state="executed")
             for method, (ins, outs) in metrics.items()}
    result = dict(schema_version=VERSION, run_id=run_id, input_manifests=[manifest],
                  sentence_spans=projections, identifier_occurrences=all_occurrences,
                  evidence_spans=list(evidence.records.values()), reference_links=refs, equation_records=equations,
                  definition_candidates=candidates, senses=senses, surface_index=surface_index, run_audit=audit,
                  quality_status=dict(state="partial", export_ready=False, input_state="processed",
                                      unresolved_meanings=sum(s["meaning"] is None for s in senses),
                                      warnings=["Scientific accuracy and export readiness require independent verification."]))
    validate(result, doc, idr_hash)
    require(before == immutable_hash(doc), "Semantic extraction modified the input IDR")
    return result


def indexed(rows, key):
    """Build an identifier lookup and reject duplicate records."""
    values = {row[key]: row for row in rows}
    require(len(values) == len(rows), f"Duplicate {key}")
    return values


def validate(sidecar, doc, idr_hash):
    """Enforce quote, locator, target, occurrence, sense and export invariants."""
    require(re.fullmatch(r"[a-f0-9]{64}", idr_hash) and sidecar["schema_version"] == VERSION and
            sidecar["input_manifests"] == [document_manifest(doc, idr_hash)],
            "Semantic sidecar input digest, version, or manifest differs")
    projs = indexed(sidecar["sentence_spans"], "projection_id")
    spans = indexed(doc["spans"], "span_id")
    units = indexed(doc["units"], "unit_id")
    reps = indexed(doc["representations"], "rep_id")
    groups = indexed(doc["groups"], "group_id")
    refs = indexed(doc["references"], "ref_id")
    targets = set(units) | set(groups) | {n["node_id"] for n in doc["nodes"]}
    for projection in projs.values():
        text = projection["projection_text"]
        cursor = 0
        for m in projection["mappings"]:
            require(cursor == m["start_cp"] < m["end_cp"] <= len(text), "Broken projection mapping")
            value = text[m["start_cp"]:m["end_cp"]]
            cursor = m["end_cp"]
            kind = m["kind"]
            if kind == "text":
                raw = spans[m["source_span_id"]]["raw_text"]
                a, b = m["source_start_cp"], m["source_end_cp"]
                require(0 <= a < b <= len(raw) and value == raw[a:b], "Projection quote mismatch")
            elif kind in ("M", "D", "R"):
                oid = m["occurrence_id"]
                source = spans[m["source_span_id"]]
                belongs = (oid in units and source["occurrence_id"] == oid if kind == "M" else
                           oid in groups and source["occurrence_id"] == oid if kind == "D" else
                           oid in refs and refs[oid]["from_span_id"] == source["span_id"])
                require(belongs and value == f"⟦{kind}:{oid}⟧", "Placeholder identity mismatch")
            else:
                require(kind == "inserted" and value.isspace() and m["source_span_id"] is None,
                        "Unexpected derived projection characters")
        require(cursor == len(text), "Projection mapping lacks suffix")
    evidence = indexed(sidecar["evidence_spans"], "evidence_id")
    expected_evidence = Evidence(doc)
    for e in evidence.values():
        p = projs[e["projection_id"]]
        require(0 <= e["start_cp"] <= e["end_cp"] <= len(p["projection_text"]), "Invalid evidence range")
        key = expected_evidence.add(p, e["start_cp"], e["end_cp"], kind=e["kind"])
        require(e == expected_evidence.records.pop(key), "Evidence is displaced from its projection range")
        for row in e["source_segments"]:
            source = spans[row["input_span_id"]]
            require(row["locators"] == source["locators"], "Changed source locator")
            if row["exact_quote"] is not None:
                a, b = row["start_cp"], row["end_cp"]
                require(0 <= a < b <= len(source["raw_text"]) and row["exact_quote"] == source["raw_text"][a:b],
                        "Evidence quote mismatch")
    links = indexed(sidecar["reference_links"], "ref_link_id")
    for link in links.values():
        require(set(link["target_ids"] + link["candidates"]) <= targets and
                all(evidence[x]["projection_id"] == link["projection_id"] for x in link["source_evidence_ids"]) and
                (link["state"] != "resolved" or bool(link["target_ids"])), "Dangling reference or evidence")
        if link["idr_ref_id"]:
            require(link["target_ids"] == refs[link["idr_ref_id"]]["target_ids"], "Native reference changed")
    equations = indexed(sidecar["equation_records"], "unit_id")
    for key, equation in equations.items():
        require(equation["export_id"] == units[key]["export_id"] and
                equation["group_id"] == units[key]["group_id"] and set(equation["ref_link_ids"]) <= links.keys(),
                "Equation target or export identity changed")
        if equation["faithful_rep_id"]:
            rep = reps[equation["faithful_rep_id"]]
            require(rep["unit_id"] == key and rep["value"] == equation["equation_latex"], "Math representation changed")
        else:
            require(equation["equation_latex"] is None, "Unverified formula stored as faithful")
        for arm in equation["comparison_arms"].values():
            require(all(x["evidence_id"] in evidence and evidence[x["evidence_id"]]["source_segments"]
                        for x in arm["info_links"]), "Dangling information passage")
            name_field = arm["name"]
            require(name_field["value"] is None or any(
                name["value"] == name_field["value"] and name["evidence_ids"] == name_field["evidence_ids"]
                for name in name_field["alternatives"]), "Selected name lacks a linked alternative")
            for name in arm["name"]["alternatives"]:
                for eid in name["evidence_ids"]:
                    require(quoted(evidence[eid]).strip() == name["value"], "Name lacks exact evidence")
    occurrences = indexed(sidecar["identifier_occurrences"], "occurrence_id")
    xml_roots = {}
    for o in occurrences.values():
        r = reps[o["rep_id"]]
        require(o["unit_id"] in equations and r["unit_id"] == o["unit_id"] and o["locators"] == r["locators"],
                "Identifier representation ownership differs")
        require(set(o["token_ids"]) <= {t["token_id"] for t in r["tokens"]}, "Identifier token ownership differs")
        if o["rep_cp"]:
            a, b = o["rep_cp"]
            require(0 <= a < b <= len(r["value"]) and r["value"][a:b] == o["raw_notation"], "Lexical notation changed")
        if o["structural_xpath"]:
            if r["rep_id"] not in xml_roots:
                xml_roots[r["rep_id"]] = xml_parse(r["value"].encode())
            require(len(xml_roots[r["rep_id"]].xpath(o["structural_xpath"])) == 1, "Unresolved notation XPath")
    candidates = indexed(sidecar["definition_candidates"], "candidate_id")
    for d in candidates.values():
        require(d["occurrence_id"] in occurrences and set(d["evidence_ids"]) <= evidence.keys() and
                set(d["candidate_definiens_segments"]) <= set(d["evidence_ids"]),
                "Unlinked definition evidence")
    senses = indexed(sidecar["senses"], "sense_id")
    for sense in senses.values():
        require(sense["doc_id"] == doc["doc_id"] and sense["version"] == doc["version"] and
                all(occurrences[o]["surface_key"] == sense["surface_key"] for o in sense["occurrence_ids"]) and
                all(candidates[c]["occurrence_id"] in sense["occurrence_ids"] for c in sense["candidate_ids"]),
                "Cross-document or cross-surface sense association")
        if sense["meaning"] is not None:
            require(any(quoted(evidence[e]) == sense["meaning"] for e in sense["evidence_ids"]) and
                    any(candidates[c]["decision"] == "accepted" for c in sense["candidate_ids"]),
                    "Meaning without exact support")
    require(sidecar["surface_index"] == surfaces(doc, list(occurrences.values()), list(senses.values())),
            "Surface reference union differs")
    require(not sidecar["quality_status"]["export_ready"], "Diagnostic sidecar cannot authorize final export")


def quoted(evidence):
    """Return exact adjacent source chunks for a literal phrase field."""
    return "".join(row["exact_quote"] or "" for row in evidence["source_segments"])


def synthetic_export(sidecars):
    """Demonstrate the two-key dataset shape only on verified synthetic source snippets."""
    equations, symbols = {}, {}
    for doc in sidecars:
        manifest = doc["input_manifests"][0]
        paper = manifest["doc_id"].replace("fixture:", "fixture-")
        require(manifest["arxiv_base_id"] is None, "Real dataset export is out of scope")
        evidence = indexed(doc["evidence_spans"], "evidence_id")
        senses = indexed(doc["senses"], "sense_id")
        keys = {}
        for i, record in enumerate(doc["equation_records"], 1):
            if record["equation_latex"] is None:
                continue
            key = f"{paper}-{i}"
            keys[record["unit_id"]] = key
            info = [quoted(evidence[row["evidence_id"]]) for row in record["info_links"]
                    if row["decision"] == "proposed_explicit" and all(c["exact_quote"] is not None
                    for c in evidence[row["evidence_id"]]["source_segments"])]
            equations[key] = {"equation": record["equation_latex"], "name": record["name"]["value"],
                              "info": list(dict.fromkeys(x for x in info if x)),
                              "audit-trail": {method: doc["run_audit"][method] for method in record["audit"]}}
        occurrences = indexed(doc["identifier_occurrences"], "occurrence_id")
        for surface in doc["surface_index"]:
            rows = {oid: keys[occurrences[oid]["unit_id"]] for oid in surface["included_occurrence_ids"]
                    if occurrences[oid]["unit_id"] in keys}
            if not rows:
                continue
            symbol = symbols.setdefault(surface["surface_key"], {"meanings": [], "paper_refs": [],
                                        "equation_refs": [], "audit-trail": {"semantic.sidecar.surfaces": []}})
            symbol["paper_refs"] = sorted(set(symbol["paper_refs"]) | {paper})
            symbol["equation_refs"] = sorted(set(symbol["equation_refs"]) | set(rows.values()))
            symbol["audit-trail"]["semantic.sidecar.surfaces"].append(doc["run_audit"]["semantic.sidecar.surfaces"])
            for sid in surface["sense_ids"]:
                sense = senses[sid]
                subset = {rows[o] for o in sense["occurrence_ids"] if o in rows}
                if subset:
                    symbol["meanings"].append(dict(sense_id=sid, meaning=sense["meaning"],
                                                   status=sense["resolution_state"], paper_refs=[paper],
                                                   equation_refs=sorted(subset), scope=sense["scope_type"]))
    return dict(equations=equations, symbols=symbols)
