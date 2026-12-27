"""Run the offline demonstration from any working directory."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from math_understanding.documents import display_grouping, html_adapter
from math_understanding.extraction.mathml_recovery import render
from math_understanding.extraction.math_normalization import syntax
from math_understanding.extraction.passage_retrieval import SparseIndex, words
from math_understanding.manual_eval.records import check_answers
from math_understanding.pipeline import analyze, build_dataset, compare, evaluate, ingest

HERE = Path(__file__).resolve().parent


def create_pdf(path):
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((230, 260), "z=x+y", fontsize=16)
        pdf.save(path)


def run():
    tex = analyze(ingest(HERE / "main.tex"))
    html = ingest(HERE / "group.html", "B")
    branches = display_grouping.math_in(html_adapter.read_html(HERE / "group.html"))
    formulas = [render(branch) for branch in branches]
    for formula in formulas:
        syntax(formula)
    passages = SparseIndex(tex["sentence_spans"], {})
    _, bm25 = passages.query(Counter(words("elapsed time")))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "generated.pdf"
        create_pdf(path)
        pdf = ingest(path, "C")
        recovered = [r["value"] for r in pdf["representations"] if r["kind"] == "reconstructed_tex"]

    dataset = build_dataset([tex])
    cases = json.loads((HERE / "queries.json").read_text(encoding="utf-8"))
    scores = compare(dataset, ["fixture-A-1", "fixture-A-2"])
    records = json.loads((HERE / "answers.json").read_text(encoding="utf-8"))
    return {
        "checked_synthetic_answers": check_answers(records),
        "mathml_candidates": formulas,
        "elapsed_time_passages": sorted(bm25, key=bm25.get, reverse=True),
        "html_groups": [len(group["unit_ids"]) for group in html["groups"]],
        "pdf_candidates": recovered,
        "equations": [row["equation_latex"].strip() for row in tex["equation_records"]],
        "scoped_candidates": {sense["surface_key"]: sense["meaning"]
                              for sense in tex["senses"] if sense["arm"] == "scoped"},
        "similarity": scores["values"],
        "retrieval": evaluate(dataset, cases),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
