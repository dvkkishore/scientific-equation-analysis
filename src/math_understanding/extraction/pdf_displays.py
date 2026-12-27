import re

import unicodedata

from collections import defaultdict

import pymupdf

from pylatexenc.latexwalker import LatexWalker

from math_understanding.extraction.pdf_geometry import MATH_FONTS, clip, glyph_tex, tagged_lines

from math_understanding.extraction.latex_syntax import check

from math_understanding.documents.model import require

def math_font(name):
    """Keep the original declared math fonts across embedded-name spacing variants."""
    normalized = name.replace(" ", "").casefold()
    return any(s.replace(" ", "") in normalized for s in MATH_FONTS)

def checked(value):
    """Verify local syntax without executing original formula bytes."""
    check(value)
    LatexWalker(value, tolerant_parsing=False).get_latex_nodes()
    return value

def individual_glyphs(page, tag, lines):
    """Collect a single-column isolated label band while keeping prose baselines out."""
    mark = pymupdf.Rect(tag["bbox"])
    y = tag["baseline"]
    before, after = y - 16, y + 9
    for line in lines:
        prose = [s for s in line["spans"] if re.search(r"[A-Za-z]{2}", s["text"]) and not math_font(s["font"])]
        if prose and line["bbox"][0] < mark.x0:
            baseline = prose[0]["origin"][1]
            if before <= baseline < y - 3:
                before = baseline + 2.5
            if y + 3 < baseline <= after:
                after = baseline - 1
    result = []
    for block in page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if not math_font(span["font"]):
                    continue
                result.extend(dict(c=c["c"], bbox=list(c["bbox"]), origin=list(c["origin"]), size=span["size"], font=span["font"])
                              for c in span["chars"] if c["c"].strip() and c["origin"][0] + 8 < mark.x0
                              and c["origin"][0] > page.rect.width*.13 and before <= c["origin"][1] <= after)
    return result

def styled_glyph(c):
    """Preserve mathematical alphabet distinctions for nested-script recovery."""
    name = unicodedata.name(c, "")
    if name.startswith("MATHEMATICAL BOLD ") and not name.startswith("MATHEMATICAL BOLD ITALIC "):
        mapped = glyph_tex(unicodedata.normalize("NFKC", c))
        return r"\boldsymbol{" + mapped + "}"
    if c == "T":
        return r"\mathrm{T}"
    if name.startswith("MATHEMATICAL ITALIC "):
        if name.endswith(" PHI SYMBOL"):
            return r"\varphi"
        return glyph_tex(unicodedata.normalize("NFKC", c))
    return glyph_tex(c)

def glyph_tree(rows, scale=None):
    """Recursively assign size tiers to unique adjacent bases and preserve each original index."""
    scale = max(r["size"] for r in rows) if scale is None else scale
    base = sorted((r for r in rows if r["size"] >= scale*.92), key=lambda x: x["origin"][0])
    require(bool(base), "No dominant baseline")
    require(max(r["origin"][1] for r in base) - min(r["origin"][1] for r in base) <= scale*.18,
            "Competing baselines")
    scripts = defaultdict(list)
    for minor in rows:
        if minor in base:
            continue
        x, y = minor["origin"]
        parents = [r for i, r in enumerate(base) if r["c"].isalnum() or r["c"] in ")]}"
                   if r["bbox"][2] - 1.15 <= x < (base[i+1]["origin"][0] - .15 if i+1 < len(base) else r["bbox"][2]+scale)
                   and abs(y-r["origin"][1]) > scale*.11]
        require(len(parents) == 1, "Script ownership is ambiguous")
        owner = parents[0]
        scripts[(owner["index"], "_" if y > owner["origin"][1] else "^")].append(minor)
    latex, ownership = [], []
    for b in base:
        value = styled_glyph(b["c"])
        current = [b["index"]]
        for mark in "_^":
            side = scripts.get((b["index"], mark))
            if side:
                literal, used = glyph_tree(side)
                value += mark + "{" + literal + "}"
                current.extend(used)
        latex.append(value)
        ownership.extend(current)
    return " ".join(latex), ownership

def labeled_tuple(page, tag, lines, folder, version):
    """Promote a narrowly proved tagged tuple relation with nested scripts."""
    rows = [dict(r, index=i) for i, r in enumerate(individual_glyphs(page, tag, lines))]
    try:
        require(bool(rows), "No embedded glyphs in the label band")
        maximum = max(r["size"] for r in rows)
        base = "".join(r["c"] for r in sorted(rows, key=lambda x: x["origin"][0]) if r["size"] >= maximum*.92)
        require(re.fullmatch(r"[^\W\d_]=\([^()=]+\)", base) and "…" in base and base.count(",") >= 2,
                "The relation is outside the bounded tuple grammar")
        latex, accounted = glyph_tree(rows)
        require(sorted(accounted) == list(range(len(rows))), "A printed glyph was lost or assigned more than once")
        checked(latex)
    except (ValueError, KeyError) as exc:
        return dict(state="unresolved", reason=str(exc), label=tag, glyphs=rows)
    bounds = pymupdf.Rect(rows[0]["bbox"])
    for r in rows[1:]:
        bounds |= pymupdf.Rect(r["bbox"])
    path = folder / "crops" / f"{version}-p{page.number+1}-tag{tag['display_number']}.png"
    return dict(state="checked", page=page.number+1, label=tag, latex=latex, glyphs=rows, accounted=accounted,
                crop=path.relative_to(folder).as_posix(), crop_sha256=clip(page, tag["bbox"], bounds, path))

def presence_pdf(document):
    """Log page-wise PDF evidence for a presence judgment without asserting a negative."""
    output = []
    for page in document:
        marks, lines = tagged_lines(page)
        spans = [s for l in lines for s in l["spans"]]
        output.append(dict(page=page.number+1, printed_labels=[r["tag"] for r in marks],
                           isolated_relation_lines=sum(bool(re.fullmatch(r"\s*[^\s=]{1,14}\s*[=<>≤≥]\s*\S.{0,75}",
                                                          "".join(s["text"] for s in l["spans"]))) for l in lines),
                           math_font_spans=sum(math_font(s["font"]) for s in spans),
                           relations_in_text=sum(s["text"].count("=") for s in spans),
                           raster_placements=len(page.get_image_info())))
    return output
