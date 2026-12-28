# Scientific Equation Extraction and Analysis

I developed a Python pipeline to recover equations from scientific papers and trace them back to the text that defines their symbols. The academic project processed 50 actual scientific research papers from arXiv. Its outputs included a source-linked equation and symbol dataset, relationship estimates, and a manual model evaluation using context from that dataset.

The public repository contains reusable offline components and a synthetic demonstration. I introduced synthetic inputs for distribution because redistribution rights for the original documents and derived content had not been fully verified. The historical results below come from the research papers. The demo has its own inputs and results.

## Project highlights

The original academic experiment produced these results on scientific research papers.

- Recovered 550 equation records from 50 arXiv papers, with explanatory passages for 188 equations.
- Recorded 868 symbol keys and 3,264 scoped entries. Of those entries, 99 had a supported meaning.
- Estimated relationships for 150,975 unordered pairs and selected 100 for export. The scores measure observed affinity.
- Manually ran eight dataset-grounded OTHAWKI cases, which received 88 of 96 points on the selected rubric.

## Related Work and Methodological Investigation

**Representation and formula search.** Davila and Zanibbi compare formula retrieval using symbol layout and operator trees [1]. A layout tree preserves relationships such as a script above a base or a numerator above a denominator. An operator tree represents the operations and their operands. I needed the layout evidence to recover what the document shows, and operation features to compare equations without relying on variable spelling alone. The project keeps those signals separate. Tree-edit distance was tested as a bounded structural diagnostic. I kept ordered presentation paths as the default comparator. A local feasibility check of SymPy's LaTeX parsing could not run either backend with the available dependencies, so it supplied no parse-accuracy result.

**Document evidence.** W3C MathML distinguishes Presentation MathML from Content MathML [2]. Presentation markup makes fractions, rows and scripts accessible. It can also carry converter annotations, but the markup cannot establish what a symbol denotes in a paper. A Pandoc probe expanded a simple macro and changed an alignment environment, which showed why converted output and original layout needed separate records. I favored source-linked HTML/MathML for the corpus and used PDF geometry when structured HTML was unavailable or insufficient. Text-only PDF adapters supplied review leads. Learned math OCR was investigated as an option and was outside the final automated corpus pipeline.

**Symbol interpretation.** Schubotz et al. use natural-language descriptions to enrich mathematical identifiers [3]. MathAlign demonstrates rule-based linking from formula identifiers to text descriptions given a PDF and formula location [4]. These approaches motivated locating definitions around a particular display before assigning meanings. In this project I also used native HTML references and kept definitions tied to equation, section or paper scope. Nearby prose alone could attach the wrong definition or describe a different equation.

**Retrieval and generation.** Classical term weighting and BM25 provided inspectable sparse retrieval baselines [5, 6]. I could compare them using the same indexable units, query terms and context budget. They can still miss a record when the question shares no indexed terms with it. Lewis et al. provide the research precedent for supplying retrieved evidence to a language model [7]. My pipeline produced a bounded context from selected dataset fields, then I supplied it manually through OTHAWKI. The project did not train or reproduce the neural RAG architecture from that paper.

## Technical Methodology

### Corpus selection and acquisition

For the academic experiment I cleaned the supplied list of identifiers, ran a seeded Fisher–Yates shuffle, took the first 50 entries and retained the remaining order as a reserve. In the shuffle each position is swapped with a uniformly drawn position in the remaining prefix. The seed fixes the sequence for the same input and implementation.

Replacements followed the reserve order. Eight papers were replaced after an all-page review found no qualifying displays. One additional paper was retired after both allowed full-text routes returned terminal HTTP 404 responses. Its equation presence remained unknown. I pinned versions and recorded response hashes for offline replay. The collection used the permitted abstract, HTML and PDF routes and a project-defined pause between requests. The identifier and crawler guidance were separate inputs to that policy [8, 9].

### Document representation and formula recovery

The shared document representation retained physical containers, ordered fragments, candidate logical displays, notation and source locators. A native HTML reference keeps its target. A PDF candidate keeps its page and glyph-region evidence. Source hashes tie both routes to the captured inputs.

```mermaid
flowchart TD
    A["Version-pinned scientific papers"] --> H["Structured HTML and MathML"]
    A --> P["PDF glyph geometry fallback"]
    H --> I["Source-linked document representation"]
    P --> I
    I --> E["Logical display grouping and reconstruction"]
    E --> S["References, passages and scoped symbol meanings"]
    E --> B["Academic equation and symbol dataset"]
    S --> B
    B --> F["Pairwise relationship estimation and audit"]
    B --> R["Exact lookup, TF-IDF and BM25"]
    R --> V["Bounded context with source pointers"]
    V --> L["Manual OTHAWKI evaluation"]
```

Counting every alignment row can split a system of equations. Counting the whole container can merge separate equations. The grouping rules use native tags, equation numbers, relation cells and continuation boundaries. If an early display boundary remains unresolved, later ordinal IDs may be unreliable. The academic dataset uses consecutive display-order IDs with up to 25 accepted equations per paper.

Recovery prefers a complete LaTeX annotation bound to the same original display. Supported Presentation MathML and ordered cells provide layout-based alternatives. PDF recovery uses glyph positions, fonts and numbering, which can retain superscript and line information lost in flat text. Unsupported syntax or ambiguous grouping stays unresolved. A reconstruction that passes a syntax or layout check remains a candidate for source review.

### Context extraction and symbol disambiguation

Sentence projections keep mappings back to the document. Explicit references, introductory phrases and local explanatory clauses determine which passages can be attached. Bounded LaTeX and MathML tokenization preserve case and supported indexed symbols while leaving elementary operators out of the symbol index. Patterns such as “where” and “denotes” supply candidates for definitions.

The same spelling can have different meanings in two papers or even two sections of one paper. The dataset records the symbol occurrence, its scope and the supporting passage. As an illustration, if one section defines `v` as velocity, that definition is evidence for nearby uses in the same scope. A `v` in an unrelated section stays unresolved without its own supporting evidence.

### Mathematical and scientific relationship estimation

The historical scorer compares ordered presentation features where both endpoints have them. It falls back to ordered candidate LaTeX and token-class overlap where native structure is unavailable. Mathematical affinity `M` is a weighted mean over observed features. For observed channels `A` with likeness values `m_i` in `[0,1]`, the calculation is

$$
M=\frac{\sum_{i\in A}w_i m_i}{\sum_{i\in A}w_i},\qquad
w=(0.55,\ 0.23,\ 0.17,\ 0.05).
$$

The weights apply to order or structure, shape, operations and length likeness respectively. Length likeness is the smaller token count divided by the larger. If both expressions have observed mathematical similarity, the positive interior estimate starts with `B=0.40M` and then adds independent context similarity `C` and supported scoped-role similarity `S`.

$$
r_+=B+(1-B)\,0.75\bigl(0.70 C+0.30 S\bigr).
$$

A missing scientific channel contributes nothing and does not increase the weight of the other channel. A math-only pair therefore starts at `0.40M`, which can be positive even for unrelated equations. The weights are design choices. The estimate is not a probability. A separate neutrality rule requires supported contrast between distinct targets and low observed similarity, with a continuous taper near its thresholds. Reviewed neutral decisions and proof-gated outcomes are handled separately. Missing evidence alone does not justify zero, opposition or equivalence.

### Retrieval and context construction

Exact lookup uses equation IDs and scoped symbol keys. Sparse ranking builds an inverted index over equation and symbol-sense records. It separates prose terms from mathematical notation and scores only records with an overlapping term. In TF-IDF, the weight of term `t` in record `d` is its count `f(t,d)` multiplied by the smoothed inverse document frequency. Ranking uses cosine similarity between the query and record vectors.

$$
w_{t,d}=f(t,d)\left[1+\log\!\left(\frac{N+1}{n_t+1}\right)\right].
$$

Here `N` is the number of indexed records and `n_t` counts the records containing the term. The BM25 alternative uses length normalization and saturating term frequency. With record length `L_d`, mean length `\bar L` and query count `f(t,q)`, the contribution per matching term is

$$
\min(f(t,q),3)\log\!\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right)
\frac{(k_1+1)f(t,d)}{f(t,d)+k_1(1-b+bL_d/\bar L)},\quad k_1=1.2,\ b=0.75.
$$

The packer selects dataset fields under equation, sense and length budgets. It records source and destination JSON Pointers [10]. Projection checks compare the packed values against the permitted dataset fields, including their types. That helps answer whether the supplied context matches the selected evidence. It does not evaluate whether an answer drew the right conclusion.

### Dataset-grounded model evaluation and reproducibility

I manually ran all eight OTHAWKI tests with dataset-only context and the same recorded model setting. Seven used exact lookup and one was a discovery query comparing TF-IDF and BM25 at the same budget. The six rubric dimensions were correctness, relevance, grounding, provenance, hallucination control and uncertainty. I reviewed the AI-assisted judgments and rubric assessments. The processing pipeline ran locally using deterministic code.

The academic workflow checked schema conformance, source and symbol references, identifier order and replay stability. Formula recovery used linked source review alongside automated checks. Replays compared frozen artifacts, and the clean archived academic package passed 148 offline tests. Those checks establish repeatable processing and contract conformance under the tested conditions. They do not measure scientific accuracy.

## Experimental Evaluation

### Development comparisons

| Investigation | Observed result | Decision |
| --- | --- | --- |
| HTML versus HTML plus PDF geometry | Candidate queues expanded from 4 of 8 to 6 of 8 held-out papers. Text-only routes provided inspection leads on the other two. | Prefer structured HTML and keep PDF geometry as a fallback. |
| Fragment-level versus grouped reconstruction | Candidates increased from 15 to 50 on the same 56 multi-fragment cases. | Reconstruct logical displays and keep the original fragments attached. |
| Initial proximity rules versus expanded local evidence rules | On 416 unchanged equations, context coverage rose from 83 to 141 and supported equation-to-symbol links from 74 to 97. | Include explicit references and preserve scope. |
| Strict signed scoring | All 72 real diagnostic pairs abstained. | Retain strict decisions as evidence checks. |
| Expanded conservative scoring and continuous estimation | On the same provisional 480-equation census, expanded evidence rules increased numeric estimates from 12 to 39 of 114,960 pairs. On an unchanged 100-pair rehearsal, the continuous estimator increased numeric coverage from 9 to 100. | Record the estimate and its evidence separately. |

The first three rows describe recovery and attachment coverage. The scoring rows count whether a value was issued. A larger count in either setting does not establish a more accurate method.

### Final academic study

| Measure | Recorded result |
| --- | --- |
| Corpus and accepted displays | 550 equations in 50 papers, including 534 HTML and 16 PDF recoveries |
| Attached explanation and name coverage | 188 of 550 with explanatory passages, 15 of 550 named |
| Symbol disambiguation | 868 symbol keys and 3,264 scoped entries. Of these entries, 99 had a supported meaning. |
| Full relationship run | 150,975 unordered pairs, with 150,881 positive estimates and 94 estimated zeros. No real pair received a negative or exact score. |
| Selected relationship export | 100 positive estimates. Range 0.00750 to 0.54877, median 0.0803. Sixty-six used mathematical features only. |
| Manual model evaluation | 88 out of 96 rubric points across eight cases |

The export combines 40 uniform and 60 diagnostic or reserve selections. It cannot characterize the frequency of scientific relationships in the full corpus. In nine AI-assisted ordinal judgments reviewed during development, related cases ranked above unrelated cases in 19 of 20 cross-group comparisons. The mean absolute difference from the ordinal references was 0.225. Several endpoints were partial, and related cases were within-paper while unrelated cases were cross-paper. This small panel tests ordering under those conditions. It does not establish calibration.

Both rankers returned the intended record first on the single discovery query. The manual responses also exposed gaps. One treated an inference as explicit, one missed incompatible matrix dimensions, and two missed records tied to printed equation numbers. The rubric describes this selected campaign. There was no comparison without retrieved context or independent second rater, and some timing and settings-check evidence was unavailable.

## Public Implementation and Demonstration

The public adapters accept trusted local scientific documents in TeX, HTML with MathML, and text-bearing PDF. The demo supplies synthetic files. The adapters record candidate displays, source locations and links so the extracted evidence can be inspected. Recovery depends on supported markup and visible glyphs. Raster-only pages, ambiguous columns, unsupported TeX or MathML and incomplete labels can yield partial or no candidates. The public dataset builder and retrieval demo use the fixture profile. Automated TeX source collection was outside the historical acquisition route. The public `compare` helper uses the lexical fallback. It does not run the historical corpus-wide affinity estimator.

```mermaid
flowchart LR
    T["Local synthetic TeX"] --> D["Two source-backed demo equations"]
    H["Synthetic HTML and MathML"] --> C["Grouped reconstruction candidate"]
    P["Generated one-page PDF"] --> G["Geometry recovery candidate"]
    D --> R["Exact lookup, TF-IDF and BM25"]
    D --> L["Lexical comparison"]
    R --> V["Context and ranking checks"]
```

The example resolves `v` as velocity and `t` as elapsed time and leaves `s` unresolved. The HTML example groups two MathML fragments into one logical display. The geometry route proposes `z=x+y` from the generated PDF. The comparison helper reports lexical overlap of **1/3** for the two TeX expressions using token and adjacent-token counts. It issues no equivalence certificate.

| Demo retrieval method | Distance record rank | Velocity record rank |
| --- | ---: | ---: |
| Exact lookup with supplied ID | 1 | 1 |
| TF-IDF | 3 | 3 |
| BM25 | 3 | 3 |

The sparse rankers can place symbol meanings ahead of equation records. Exact lookup receives the IDs, so the ranks are not a fair comparison of discovery methods. The demo also checks the integrity of one synthetic answer record and makes no model calls.

The research papers, crops, derived passages, original exports, reviewer records and manual conversation logs remain outside the public release. The public components and synthetic data therefore cannot reproduce the historical corpus figures.

## Installation and usage

Use Python 3.11 or newer. From the repository root, create a virtual environment and activate it.

```sh
python -m venv .venv
```

- In PowerShell, run `.venv\Scripts\Activate.ps1`.
- On Linux or macOS, run `source .venv/bin/activate`.

```sh
python -m pip install .
python -m pip check
python examples/demo.py
python -m unittest discover -s tests
```

The demo prints JSON and generates a temporary one-page PDF. After installation it needs no network, credentials or model downloads. Use trusted local inputs in a dedicated directory. A TeX entry point must be named `main.tex`. The parser reads local includes without running an external TeX engine.

### Local document example

Pass the path to a local document. For a PDF, use a text-bearing file of at most 10 pages with the default PyMuPDF adapter. The HTML adapter expects a .html file of at most 1,000,000 bytes and recognizes supported display markup. For TeX, point to main.tex in a directory of local source files.

```python
from math_understanding.pipeline import ingest

doc = ingest("papers/paper.pdf", case="A")
for representation in doc["representations"]:
    if representation["kind"] == "reconstructed_tex" and representation["value"]:
        print(representation["value"])
```

Replace the path with a file you can read locally. For HTML with MathML, pass "papers/paper.html" to the same entry point and inspect the display records and their representations. The PDF example prints provisional formula candidates. Check the source locators against the document before relying on them.

### Synthetic dataset and comparison

```python
from math_understanding.pipeline import analyze, build_dataset, compare, ingest

document = ingest("examples/main.tex", case="A")
evidence = analyze(document)
dataset = build_dataset([evidence])
print(dataset.value("/symbols/t"))
print(compare(dataset, ["fixture-A-1", "fixture-A-2"])["values"])
```

| API | Input and output |
| --- | --- |
| `ingest(path, case="A", arm="pymupdf")` | Read a local TeX, HTML or PDF file into a validated document record. Use distinct uppercase ASCII case keys for different documents. The PDF text-run option is `arm="pypdf"`. |
| `analyze(doc)` | Build an evidence sidecar for qualifying display units, with scoped candidates and source links. |
| `build_dataset(sidecars)` | Assemble a validated synthetic dataset from source-backed equations. The demo exports TeX equations and shows HTML and PDF candidates separately. |
| `compare(dataset, keys)` | Compare two distinct equation IDs using the lexical fallback. The output exposes the observed channels and unresolved scores. |
| `evaluate(dataset, cases)` | Rank an expected source pointer using each retrieval method. Check the context projection for the first hit. A missing target has a null rank. |

## Limitations and Future Work

- **Display boundaries and identifiers.** Improve recovery on unsupported notation and ambiguous rows. Retain a crosswalk between printed labels and dataset IDs so a query can find the intended display.
- **Sparse definitions.** Improve scope-aware linking and review candidate attachments against independent source annotations.
- **Relationship calibration.** Collect independent judgments with paper-grouped splits. Test whether weak positives persist for unrelated equations and report performance by evidence type.
- **Retrieval and model evaluation.** Use more discovery queries, compare matched context budgets, add a no-context control and apply explicit dimension checks for derivations.

## Repository map

| Path | Contents |
| --- | --- |
| [pipeline.py](src/math_understanding/pipeline.py) | Public entry points for ingestion, analysis, comparison and evaluation |
| [documents](src/math_understanding/documents) | Adapters, grouping, schema and source locators |
| [extraction](src/math_understanding/extraction) and [recovery](src/math_understanding/recovery) | Formula recovery, passage search and symbol resolution |
| [relationships](src/math_understanding/relationships) | Feature comparison, evidence fusion and pair diagnostics |
| [manual_eval](src/math_understanding/manual_eval) | Dataset validation, sparse ranking, bounded contexts and answer integrity |
| [examples](examples) and [tests](tests) | Synthetic inputs, demo and regression tests |

## References

1. Davila, K., and Zanibbi, R. (2017). [Layout and Semantics: Combining Representations for Mathematical Formula Search](https://www.cs.rit.edu/~dprl/files/SIGIR_2017_revised.pdf). SIGIR, pp. 1165–1168. DOI 10.1145/3077136.3080748.
2. Carlisle, D., Ion, P., and Miner, R., eds. (2014). [Mathematical Markup Language (MathML) Version 3.0, second edition](https://www.w3.org/TR/2014/REC-MathML3-20140410/). W3C Recommendation.
3. Schubotz, M., et al. (2016). [Semantification of Identifiers in Mathematics for Better Math Information Retrieval](https://www.nist.gov/publications/semantification-identifiers-mathematics-better-math-information-retrieval). SIGIR, pp. 135–144. DOI 10.1145/2911451.2911503. DOI 10.1145/2911451.2911503.
4. Alexeeva, M., et al. (2020). [MathAlign: Linking Formula Identifiers to their Contextual Natural Language Descriptions](https://aclanthology.org/2020.lrec-1.269/). LREC, pp. 2204–2212.
5. Salton, G., and Buckley, C. (1988). [Term-weighting approaches in automatic text retrieval](https://www.cs.colostate.edu/~howe/cs640/papers/salton_termWeighting.pdf). Information Processing & Management, 24(5), pp. 513–523. DOI 10.1016/0306-4573(88)90021-0.
6. Robertson, S., and Zaragoza, H. (2009). [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.khoury.northeastern.edu/home/vip/teach/IRcourse/IR_surveys/robertson_foundations.pdf). Foundations and Trends in Information Retrieval, 3(4), pp. 333–389. DOI 10.1561/1500000019.
7. Lewis, P., et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://papers.nips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html). Advances in Neural Information Processing Systems, 33.
8. arXiv. [arXiv Identifier](https://info.arxiv.org/help/arxiv_identifier.html).
9. arXiv. [Robots Beware](https://info.arxiv.org/help/robots.html).
10. Bryan, P., Zyp, K., and Nottingham, M., eds. (2013). [JavaScript Object Notation (JSON) Pointer](https://www.rfc-editor.org/rfc/rfc6901.html). RFC 6901.
