import unittest

from math_understanding.extraction.notation_tokens import presentation_atoms, tex_atoms
from math_understanding.relationships.features import ordered_latex
from math_understanding.relationships.presentation_similarity import overlap


class ExtractionTests(unittest.TestCase):
    def test_offsets(self):
        source = r"\alpha + y"
        atoms = tex_atoms(source, True)
        self.assertEqual([r"\alpha", "+", "y"], [atom.raw for atom in atoms])
        for atom in atoms:
            self.assertEqual(atom.raw, source[atom.start:atom.end])

    def test_mathml(self):
        atoms = presentation_atoms("<math><mi>x</mi><mo>+</mo><mi>y</mi></math>")
        self.assertEqual(["x", "+", "y"], [atom.raw for atom in atoms])

    def test_doctype(self):
        self.assertEqual("uncertain", presentation_atoms("<!DOCTYPE math><math/>")[0].decision)

    def test_order(self):
        self.assertAlmostEqual(3 / 7, overlap(ordered_latex("a+b"), ordered_latex("b+a")))

    def test_missing(self):
        self.assertIsNone(overlap({}, ordered_latex("x")))
