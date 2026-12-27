# Scientific Equation Extraction and Analysis

What does a symbol mean in this equation, and which passage supports that interpretation? This offline Python pipeline keeps formulas, source locations and candidate definitions together so that you can inspect the evidence behind a match.

## Run the synthetic study

From the repository root, create a virtual environment and activate it. Python 3.11+ is required. The tests ran on Windows with Python 3.14.5.

```sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux or macOS
# source .venv/bin/activate

python -m pip install .
python -m pip check
python examples/demo.py
python -m unittest discover -s tests
```

Installation pulls the dependencies declared in `pyproject.toml`. Once installed, the demo runs locally with no credentials, model downloads or external inference. It prints JSON and creates a temporary one-page PDF. Use trusted synthetic inputs in a dedicated folder. The parser reads local TeX includes without running a TeX engine.

## Architecture

```mermaid
flowchart TD
    T[TeX source] --> W[Source offsets and display rows]
    H[HTML and MathML] --> G[Wrapper and fragment grouping]
    P[PDF pages] --> B[Glyph geometry and line ordering]
    W --> I[Validated document with locators]
    G --> I
    B --> I
    G --> M[Presentation MathML recovery]
    B --> F[Provisional PDF formula]
    I --> S[Sentence maps and equation references]
    I --> N[Notation candidates and offsets]
    S --> L[Definition linking by scope]
    N --> L
    S --> A[Local passage search]
    L --> D[Source-backed synthetic TeX dataset]
    D --> R[Equation comparison]
    D --> Q[Exact lookup, TF-IDF and BM25]
    Q --> C[Context packing and projection checks]
    C --> E[Offline ranking evaluation]
    U[Supplied answer records] --> V[Integrity and duplicate checks]
```

### How the pipeline handles evidence

1. **Ingest and group.** The document adapters keep reading order, source hashes and locators. TeX retains original strings. HTML uses wrapper and row topology to separate physical fragments from logical units. The PDF geometry route groups glyph boxes into lines and checks whether a short centered expression looks like a display. The optional `arm="pypdf"` route supplies text runs with approximate placement.
2. **Recover formulas.** The MathML renderer handles supported presentation branches, including fractions and scripts. PDF reconstruction is provisional. The demo keeps these branches separate from the source-backed TeX export. Errors or ambiguous layouts can leave an expression unresolved.
3. **Map context and symbols.** The extractor builds sentence projections, resolves references and records evidence intervals. It compares a preceding definition with candidates linked by equation or section. A scoped meaning can be absent even when the symbol was recognized.
4. **Build the dataset.** The synthetic exporter accepts faithful source equations, links symbol meanings to paper and equation IDs, and retains audit records. The dataset reader checks references and consecutive identifiers. Use distinct uppercase case keys for multiple papers.
5. **Compare equations.** The original scorer combines available evidence and tracks missing channels. The demo uses the lexical fallback with ordered token and neighbor counts. The weighted Jaccard score divides intersecting counts by union counts. Structure, role and context require corresponding evidence. No score certifies equivalence.
6. **Retrieve and evaluate.** A sparse index searches sentences. The dataset index ranks equation and symbol records with exact lookup, TF-IDF and BM25. The offline evaluator records the rank of the supplied target, packs the first result and checks its JSON pointers, byte counts and hash. A missing target has a null rank. The separate answer checker verifies existing UTF-8 answer hashes and rejects duplicate questions or draft markers. Answer correctness still needs human review.

### Use the installed package

```python
from math_understanding.pipeline import ingest, analyze, build_dataset, compare

document = ingest("examples/main.tex", case="A")
evidence = analyze(document)
dataset = build_dataset([evidence])
print(dataset.value("/symbols/t"))
print(compare(dataset, ["fixture-A-1", "fixture-A-2"])["values"])
```

## Public demonstration

The supplied sources and questions were written for this repository. The TeX example yields two equations, three symbols and two supported candidate meanings. The rules link `v` to velocity and `t` to elapsed time. They leave `s` unresolved. Reordering the two equations' tokens gives a lexical overlap of 1/3. The grouped HTML example preserves two fragments in one logical unit. The generated PDF yields the candidate `z=x+y`.

| Retrieval method | Distance equation rank | Velocity equation rank |
| --- | ---: | ---: |
| Exact lookup with supplied IDs | 1 | 1 |
| TF-IDF | 3 | 3 |
| BM25 | 3 | 3 |

Both queries supply target identifiers as well as math terms. Exact lookup uses this information directly. The sparse rankers can put symbol meanings ahead of equation records. These two examples exercise the implementation and provide no estimate of generalization. The answer file contains one authored synthetic response for integrity checking.

## Original experiment

The original pipeline produced **550 equation records**, **868 symbol keys** and **100 scored pairs**. The chart groups the recorded relationship metrics into intervals of width 0.25. The median was 0.0803.

```mermaid
xychart-beta
    title "Recorded relationship scores across 100 pairs"
    x-axis "Lower bound of score interval" ["0.00", "0.25", "0.50", "0.75"]
    y-axis "Pairs" 0 --> 90
    bar [85, 13, 2, 0]
```

Eighty-five scores fell below 0.25. These counts describe the selected pairs. Estimating accuracy would require independently annotated judgments. Synthetic regressions check implementation behavior only.

## Publication scope

The parsing, grouping, notation, scoped linking, ranking and scoring routines come from the final implementation. The public integration adapts paths, evidence labels, schema packaging and synthetic document IDs. The dataset profile accepts variable corpus sizes. The pipeline and query-rank report are public integration code. The comparison helper deliberately selects the original lexical fallback. Full native feature acquisition and independent proof review require additional inputs.

Source papers, page crops, derived passages, original exports and conversation logs are excluded because redistribution or privacy clearance was unavailable. The public package also omits authenticated acquisition, manual adjudication receipts, corpus-specific corrections, the original private prompt framing and campaign execution. No external model is invoked. The two synthetic queries cannot reproduce the historical corpus scores.

## Repository map

| Path | Contents |
| --- | --- |
| `src/math_understanding/pipeline.py` | Validated ingestion, extraction, dataset assembly, comparison and evaluation |
| `documents/` within the package | File adapters, display grouping, source locators, document schema |
| `extraction/` and `recovery/` | Formula recovery, evidence mapping, sparse passage search and symbol resolution |
| `relationships/` | Feature counts, evidence fusion and pair diagnostics |
| `manual_eval/` | Dataset validation, ranking, bounded contexts and answer integrity |
| `examples/` | Synthetic article, grouped HTML, queries, sample answer and demo |
| `tests/` | Extraction, scoring, parser, provenance and retrieval regressions |
