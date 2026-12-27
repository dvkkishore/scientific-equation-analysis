"""Regression checks against synthetic sources only."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.demo import HERE, create_pdf, run
from math_understanding.documents.archive_guards import safe_relative
from math_understanding.documents.mathml import xml_parse
from math_understanding.extraction.mathml_recovery import render
from math_understanding.manual_eval.context_projection import check_context, pack
from math_understanding.manual_eval.jsonio import Invalid
from math_understanding.manual_eval.records import check_answers
from math_understanding.manual_eval.retrieval import Index, Query
from math_understanding.pipeline import analyze, build_dataset, compare, evaluate, ingest


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = ingest(HERE / "main.tex")
        cls.sidecar = analyze(cls.doc)
        cls.dataset = build_dataset([cls.sidecar])

    def test_scoped_evidence(self):
        scoped = {s["surface_key"]: s["meaning"] for s in self.sidecar["senses"]
                  if s["arm"] == "scoped"}
        self.assertEqual(scoped, {"v": "velocity", "t": "elapsed time", "s": None})

    def test_groups(self):
        doc = ingest(HERE / "group.html", "B")
        self.assertEqual(2, len(doc["groups"][0]["fragments"]))
        self.assertEqual(1, len(doc["groups"][0]["unit_ids"]))
        self.assertEqual(1, len(analyze(doc)["equation_records"]))

    def test_fraction(self):
        node = xml_parse(b"<math><mfrac><mi>p</mi><mi>q</mi></mfrac></math>")
        self.assertEqual(r"\frac{p}{q}", render(node))

    def test_pdf_recovery(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "generated.pdf"
            create_pdf(path)
            doc = ingest(path, "C")
            self.assertEqual(1, len(doc["units"]))
            self.assertEqual("z=x+y", doc["representations"][-1]["value"])
            self.assertIsNone(analyze(doc)["equation_records"][0]["equation_latex"])

    def test_text_only_adapter(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "generated.pdf"
            create_pdf(path)
            doc = ingest(path, "C", arm="pypdf")
            self.assertEqual("z=x+y", doc["representations"][0]["value"])
            self.assertIsNone(doc["representations"][-1]["value"])

    def test_distinct_papers(self):
        other = analyze(ingest(HERE / "main.tex", "B"))
        both = build_dataset([self.sidecar, other])
        self.assertEqual(["fixture-A", "fixture-B"], both.value("/symbols/t")["paper_refs"])

    def test_equation_refs(self):
        symbol = self.dataset.value("/symbols/t")
        self.assertEqual(["fixture-A-1", "fixture-A-2"], symbol["equation_refs"])

    def test_missing_native_evidence(self):
        scores = compare(self.dataset, ["fixture-A-1", "fixture-A-2"])["values"]
        self.assertAlmostEqual(1 / 3, scores["lexical"])
        self.assertIsNone(scores["native_structure"])
        self.assertIsNone(scores["signed_ordinal"])

    def test_offline_ranks(self):
        cases = json.loads((HERE / "queries.json").read_text())
        rows = evaluate(self.dataset, cases)
        self.assertEqual([1, 3, 3, 1, 3, 3], [r["rank"] for r in rows])

    def test_tampered_context(self):
        result = Index(self.dataset).search("exact", Query("distance", equation_ids=("fixture-A-1",)))
        context = pack(self.dataset, result, required=["/equations/fixture-A-1"])["context"]
        check_context(self.dataset, context)
        context["text"] += " "
        with self.assertRaises(Invalid):
            check_context(self.dataset, context)

    def test_answer_integrity(self):
        record = dict(question="What is t?", answer="elapsed time",
                      sha256=hashlib.sha256(b"elapsed time").hexdigest())
        self.assertEqual(1, check_answers([record]))
        with self.assertRaises(Invalid):
            check_answers([record, record])
        with self.assertRaises(Invalid):
            check_answers([dict(record, answer="time")])

    def test_archive_escape(self):
        with self.assertRaises(ValueError):
            safe_relative("../other.tex")

    def test_demo(self):
        report = run()
        self.assertEqual(["y = x + 2", "x = y - 2"], report["mathml_candidates"])
        self.assertEqual(["z=x+y"], report["pdf_candidates"])
        self.assertTrue(report["elapsed_time_passages"])
