"""Trace spelling differences across three synthetic expressions."""
from math_understanding.extraction.notation_tokens import tex_atoms, presentation_atoms
from math_understanding.relationships.features import ordered_latex
from math_understanding.relationships.presentation_similarity import overlap

for formula in ("a+b", "b+a", "x=y"):
    print(formula, [atom.raw for atom in tex_atoms(formula, True)],
          overlap(ordered_latex("a+b"), ordered_latex(formula)))

markup = "<math><mi>v</mi><mo>=</mo><mi>u</mi></math>"
print([atom.raw for atom in presentation_atoms(markup)])
