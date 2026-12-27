"""Compare PDF geometry and text baselines on original PDF controls."""

import re
from dataclasses import dataclass
from pathlib import Path

from math_understanding.documents.model import digest

DPI = 144


@dataclass(frozen=True)
class Glyph:
    """A PDF text object in unrotated crop-box points, top-left origin."""

    text: str
    box: tuple
    baseline: float
    size: float


def fitz_glyphs(page):
    """Extract individual character boxes and baselines from MuPDF."""
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                for char in span["chars"]:
                    yield Glyph(char["c"], tuple(char["bbox"]), char["origin"][1], span["size"])


def pypdf_runs(page):
    """Expose pypdf's flattened text runs with approximate placement."""
    runs = []
    height = float(page.cropbox.height)

    def collect(text, cm, tm, _font, size):
        """Approximate one emitted run without recovering glyph geometry."""
        value = text.strip()
        if value:
            x = tm[4] + cm[4]
            y = height - (tm[5] + cm[5])
            runs.append(Glyph(value, (x, y - size * .82, x + max(size * .49 * len(value), 1),
                                      y + size * .18), y, size))
    page.extract_text(visitor_text=collect)
    return runs


def box_of(glyphs):
    """Return the union of measured glyph or run bounds."""
    return (min(g.box[0] for g in glyphs), min(g.box[1] for g in glyphs),
            max(g.box[2] for g in glyphs), max(g.box[3] for g in glyphs))


def grouped(glyphs, geometry):
    """Collect compatible baselines, keeping separated physical columns apart."""
    lines = []
    frames = []
    for i, glyph in enumerate(glyphs):
        if not geometry:
            lines.append([i, [glyph]])
            continue
        for j, (main, box) in enumerate(frames):
            if (abs(glyph.baseline - main.baseline) <= max(main.size * .52, glyph.size * .52) and
                    box[0] - 13 <= glyph.box[0] <= box[2] + 13):
                lines[j][1].append(glyph)
                x0, y0, x1, y1 = glyph.box
                frames[j] = (glyph if glyph.size > main.size else main,
                             (min(x0, box[0]), min(y0, box[1]), max(x1, box[2]), max(y1, box[3])))
                break
        else:
            lines.append([i, [glyph]])
            frames.append((glyph, glyph.box))
    return lines


def lexical(glyphs, geometry):
    """Recover a very small ASCII layout subset and report unsafe reconstruction."""
    main = max(glyphs, key=lambda g: g.size)
    result = []
    issues = []
    preceding = None
    for g in sorted(glyphs, key=lambda ch: ch.box[0]):
        value = g.text
        raised = geometry and g.size <= main.size * .8 and g.baseline < main.baseline - 2
        if raised:
            if (preceding and re.fullmatch(r"[A-Za-z0-9]", preceding.text) and
                    re.fullmatch(r"[A-Za-z0-9]", value) and abs(g.box[0] - preceding.box[2]) <= 3):
                result.append("^{" + value + "}")
            else:
                issues.append("A raised glyph has no supported, adjacent ASCII base.")
                result.append(value)
        else:
            result.append(value)
            if value.strip():
                preceding = g
    text = "".join(result).strip()
    if not re.fullmatch(r"[a-zA-Z0-9=+<>^{}()\s.-]+", text) or text.startswith("="):
        issues.append("Incomplete or outside bounded PDF lexical grammar.")
    if not geometry:
        issues.append("Flattened text has no reliable script or omitted-glyph recovery.")
    return text, issues


def ordered(lines, width, geometry):
    """Infer region order only when separate columns and a spanning band are visible."""
    if not geometry:
        return lines

    def x(line):
        """Return the left-edge coordinate used by the geometry heuristic."""
        return box_of(line[1])[0]

    def y(line):
        """Return the main baseline."""
        return max(line[1], key=lambda glyph: glyph.size).baseline

    left = [line for line in lines if x(line) < width * .37]
    right = [line for line in lines if x(line) > width * .56]
    paired = any(abs(y(a) - y(b)) < 18 for a in left for b in right)
    if not paired:
        return sorted(lines, key=lambda line: (y(line), x(line)))
    center = sorted((line for line in lines if width * .37 <= x(line) <= width * .56), key=y)
    out = []
    lower = float("-inf")
    for spanning in [*center, None]:
        upper = y(spanning) if spanning else float("inf")
        for column in (left, right):
            out.extend(sorted((line for line in column if lower <= y(line) < upper), key=y))
        if spanning:
            out.append(spanning)
        lower = upper
    return out


def pdf_loc(aid, page, bounds, width, height, rotation, approximate=False):
    """Normalize points to the contract's top-left crop-box coordinates."""
    box = [round(min(1, max(0, v / scale)), 6) for v, scale in zip(bounds, (width, height) * 2)]
    return dict(artifact_id=aid, status="approximate" if approximate else "derived", kind="pdf",
                page=page, bbox=box, rotation_deg=rotation,
                coordinate_frame="unrotated_cropbox_top_left_normalized")


def parse(doc, path, arm, *, maximum_pages=10):
    """Parse bounded local PDF pages with a selected library and a common heuristic."""
    import pymupdf
    from pypdf import PdfReader

    with pymupdf.open(path) as visual:
        if not 1 <= len(visual) <= maximum_pages:
            raise ValueError(f"PDF page count is outside the configured range 1–{maximum_pages}")
        if arm == "pypdf":
            reader = PdfReader(path, strict=True)
            pages = [pypdf_runs(page) for page in reader.pages]
        else:
            pages = [list(fitz_glyphs(page)) for page in visual]
        if len(pages) != len(visual):
            raise ValueError("Unexpected PDF page count")
        geometry = arm != "pypdf"
        ordinal = 0
        for page, glyphs in zip(visual, pages):
            if page.rotation:
                raise ValueError("Rotated PDF is outside the tested adapter geometry")
            width, height = page.cropbox.width, page.cropbox.height
            physical_lines = grouped(glyphs, geometry)
            for source, line in ordered(physical_lines, width, geometry):
                bounds = box_of(line)
                loc = pdf_loc(path.name, page.number + 1, bounds, width, height, page.rotation, not geometry)
                value, issues = lexical(line, geometry)
                if not value:
                    continue
                node = doc.node("paragraph", doc.root, loc, status="partial")
                center = bounds[0] / width
                display = "=" in value and len(value) < 20 and .17 < center < .86 and len(value.split()) <= 5
                if not display:
                    doc.span(node, "text", value, loc, status="partial")
                    continue
                group = doc.group(node, loc, "PDF text region", "unknown", [("whole", loc)], [1], "partial")
                unit = doc.unit(node, [loc], group=group, fragments=[group["fragments"][0]["fragment_id"]],
                                source_order=ordinal + source, status="partial",
                                warning="Geometric display classification; reading order and syntax provisional.")
                doc.representation(unit, "pdf_glyphs", "".join(g.text for g in line), "pdf_geometry",
                                   status="partial")
                expr = re.sub(r"\s+", "", value)
                recovered = "unsupported" if issues else "partial"
                doc.representation(unit, "reconstructed_tex", expr if geometry and not issues else None,
                                   "reconstruction", status=recovered,
                                   warning=" ".join(issues) or "Only offsets and relative glyph sizes were checked.")
            ordinal += len(glyphs) + 1
        if not doc.data["units"]:
            doc.event(doc.method, doc.version, "partial",
                      "No display regions found by this heuristic; zero needs independent fixture evidence.", [path.name])


def crop_probe(path, page_number, normalized_bbox):
    """Render a fixed crop and report local PDF glyph reconstruction, not image OCR."""
    import pymupdf
    with pymupdf.open(path) as handle:
        page = handle[page_number - 1]
        width, height = page.cropbox.width, page.cropbox.height
        rect = pymupdf.Rect([v * scale for v, scale in zip(normalized_bbox, (width, height) * 2)])
        image = page.get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY, clip=rect, alpha=False)
        glyphs = []
        for glyph in fitz_glyphs(page):
            box = pymupdf.Rect(glyph.box)
            intersection = rect & box
            if box.get_area() and intersection.get_area() / box.get_area() >= 0.30:
                glyphs.append(glyph)
        if glyphs:
            value, issues = lexical(glyphs, True)
        else:
            value, issues = "", ["No mapped PDF glyphs in the crop."]
        return dict(page=page_number, bbox=normalized_bbox, dpi=DPI, pixel_sha256=digest(image.samples),
                    pixels=[image.width, image.height], lexically_recovered=value, warnings=issues)
