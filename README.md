# Scientific Equation Extraction and Analysis

Two papers can use the same symbol for different quantities. Even within a single paper, two equations may look similar because they share a passage. This Python package extracts notation with source locations and compares equations while keeping the evidence for each score visible.

## Architecture

```mermaid
flowchart LR
  T[TeX] --> A[Atoms with offsets]
  M[Presentation MathML] --> B[Atoms with XML paths]
  T --> C[Ordered token features]
  C --> D[Feature overlap]
  E[Supplied structure and scope] --> F[Pair scoring]
  G[Context with source IDs] --> H[TF-IDF and shared span removal]
  H --> F
  D --> F
  F --> I[Scores and missing evidence]
```

- **documents** parses bounded XML with DTDs disabled and prepares comparison copies of TeX.
- **extraction** groups styled symbols and scripts and records candidate roles and uncertainty. Offsets refer to the supplied string.
- **relationships** counts tokens and adjacent pairs. Weighted Jaccard overlap divides shared counts by union counts. Pair scoring can also use supplied structural features, scoped roles and context. It recomputes context similarity after removing shared source spans. A missing channel can return `None`.

## Install and run

Use Python 3.11 or newer in a virtual environment. The installation was tested on Windows with Python 3.14.5. Dependency versions for lxml and latex2mathml are in pyproject.toml.

```sh
python -m pip install .
python examples/compare.py
python -m unittest discover -s tests
```

The example compares three synthetic expressions against `a+b`. Reversing the operands preserves three tokens but changes both adjacent pairs. The overlap falls from 1 to 3/7. This score measures spelling and order. It cannot certify mathematical equivalence.

## Experimental results

The original pipeline produced **550 equation records**, **868 symbol keys** and **100 scored pairs**. The chart groups the recorded relationship metrics into intervals of width 0.25. The median was 0.0803.

```mermaid
xychart-beta
    title "Recorded relationship scores across 100 pairs"
    x-axis "Lower bound of score interval" ["0.00", "0.25", "0.50", "0.75"]
    y-axis "Pairs" 0 --> 90
    bar [85, 13, 2, 0]
```

Eighty-five scores fell below 0.25. These counts describe the selected pairs. Estimating accuracy would require independently annotated judgments. Synthetic regressions check implementation behavior only.

## Scope and reproducibility

This release contains standalone components from the final implementation. Start with individual formulas. Document acquisition, PDF recovery, corpus-specific review, final export and model evaluation require additional resources outside this package. The public example exercises lexical comparison. The pair tests show how to supply structured evidence.

The aggregate results come from the original dataset and relationship exports. The source papers, passages and derived datasets are omitted because redistribution rights were unverified. All examples here are synthetic.
