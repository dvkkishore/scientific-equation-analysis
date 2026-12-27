import unittest
from collections import Counter
from math_understanding.relationships.features import ordered_latex
from math_understanding.relationships.presentation_similarity import fit, pair

def endpoint(key, text, *, native=True, force_lexical=False, paper="p"):
    """Build a minimal presentation endpoint with explicit fixture-only evidence."""
    return dict(archive=dict(id=key, paper=paper, whole_presentation=native, masked_scope_symbols=0),
                lexical=ordered_latex("a+b"), literal=("a", "+", "b"),
                structure=Counter({"structure": 1}) if native else Counter(),
                shape=Counter({"shape": 1}) if native else Counter(), roles=Counter(),
                context=dict(entries=text), force_lexical=force_lexical)


class PairTests(unittest.TestCase):
    def compare(self, a, b, edges=()):
        """Compare two constructed endpoints under the presentation baseline."""
        vectors, idf, _ = fit({a["archive"]["id"]: a, b["archive"]["id"]: b})
        return pair(a, b, vectors, idf, edges)

    def test_surface_and_scope_are_not_polarity_or_certificate(self):
        """Verify surface and scope are not polarity or certificate."""
        a, b = endpoint("a", []), endpoint("b", [])
        row = self.compare(a, b)
        self.assertEqual(row, self.compare(b, a))
        self.assertEqual(1., row["values"]["native_structure"])
        self.assertIsNone(row["values"]["signed_ordinal"])
        self.assertIsNone(row["certification"]["exact_value"])

    def test_removing_shared_prose_preserves_missingness(self):
        """Verify removing shared prose preserves missingness."""
        a, b = endpoint("a", [("shared", "specific quantity")]), endpoint("b", [("shared", "specific quantity")])
        row = self.compare(a, b)
        self.assertAlmostEqual(1., row["values"]["context"])
        self.assertIsNone(row["values"]["context_without_shared_spans"])
        self.assertIsNone(row["values"]["practical_two_families"])

    def test_fallback_routes_stay_auditable_and_unsigned(self):
        """Verify fallback routes stay auditable and unsigned."""
        a = endpoint("a", [], native=False)
        b = endpoint("b", [])
        row = self.compare(a, b)
        self.assertEqual("ordered_candidate_latex", row["math_basis"])
        self.assertIsNone(row["values"]["strict_baseline_affinity"])
        self.assertEqual(1., row["values"]["practical_affinity"])
        self.assertIsNone(row["values"]["signed_ordinal"])
