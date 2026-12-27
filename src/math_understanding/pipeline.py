"""Local adapters for trusted synthetic sources."""
import json
from collections import Counter
from pathlib import Path

from math_understanding.documents import display_grouping, html_adapter, model, pdf_adapter, tex_adapter
from math_understanding.documents.mathml import values
from math_understanding.extraction.semantic_records import extract, immutable_hash, synthetic_export
from math_understanding.manual_eval.context_projection import check_context, pack
from math_understanding.manual_eval.dataset import Dataset
from math_understanding.manual_eval.retrieval import METHODS, Index, Query
from math_understanding.relationships.features import ordered_latex
from math_understanding.relationships.presentation_similarity import fit, pair


def ingest(path, case="A", arm="pymupdf"):
    if not case or not case.isascii() or not case.isalpha() or not case.isupper():
        raise ValueError("Use an uppercase ASCII case key")
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular local synthetic file")
    route = {".tex": "latex", ".html": "html", ".pdf": "pdf"}[path.suffix]
    if route == "pdf" and arm not in {"pymupdf", "pypdf"}:
        raise ValueError("Unsupported local PDF adapter")
    files = [path]
    if route == "latex":
        files = sorted(path.parent.glob("*.tex"))
        if any(f.is_symlink() or not f.is_file() for f in files):
            raise ValueError("Only ordinary local TeX files are supported")
    assets = model.artifacts(files, path.parent, route)
    doc = model.Document(case, route, assets, route, "1.0", "local", "demo")
    if route == "latex":
        if path.name != "main.tex":
            raise ValueError("The TeX entry point must be main.tex")
        tex_adapter.render_free_source(doc, path.parent, True)
    elif route == "html":
        html_adapter.parse(doc, path, True, groups=display_grouping)
    else:
        pdf_adapter.parse(doc, path, arm)
    result = doc.finish()
    model.validate(result, model.LocalResolver(path.parent))
    return result


def analyze(doc):
    targets = [u["unit_id"] for u in doc["units"]
               if u["mode"] == "display" and u["eligibility"] == "qualifying"]
    return extract(doc, immutable_hash(doc), targets, "synthetic")


def build_dataset(sidecars):
    """Use only the original exporter's source-backed synthetic equations."""
    sidecars = list(sidecars)
    ids = [row["input_manifests"][0]["doc_id"] for row in sidecars]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate document identifier")
    records = synthetic_export(sidecars)
    return Dataset(json.dumps(records, ensure_ascii=False).encode(),
                   file_name="synthetic.json", fixture=True)


def compare(dataset, keys):
    """Use the original lexical fallback without manufacturing native features."""
    endpoints = {}
    for key in keys:
        row = dataset.value("/equations/" + key)
        formula = row["equation"]
        endpoints[key] = dict(
            archive=dict(id=key, paper=key.rsplit("-", 1)[0], whole_presentation=False,
                         masked_scope_symbols=0),
            lexical=ordered_latex(formula), literal=tuple(values(formula)),
            structure=Counter(), shape=Counter(), roles=Counter(),
            context=dict(entries=[(text, text) for text in row["info"]]),
            force_lexical=True)
    vectors, idf, _ = fit(endpoints)
    if len(endpoints) != 2:
        raise ValueError("Select two distinct equations")
    left, right = endpoints.values()
    return pair(left, right, vectors, idf)


def evaluate(dataset, cases):
    """Evaluate one expected source pointer per query without calling a model."""
    index = Index(dataset)
    rows = []
    for case in cases:
        query = Query(case["question"], math_terms=tuple(case["terms"]),
                      equation_ids=tuple(case["ids"]))
        dataset.unit(case["expected"])
        for method in METHODS:
            result = index.search(method, query)
            refs = [hit["unit_ref"] for hit in result["candidate_hits"]]
            rank = refs.index(case["expected"]) + 1 if case["expected"] in refs else None
            if refs:
                projection = pack(dataset, result, required=[refs[0]])
                if projection["status"] != "packed":
                    raise ValueError("Top result could not be packed")
                check_context(dataset, projection["context"])
            rows.append(dict(question=query.query, method=method, rank=rank, candidates=refs))
    return rows
