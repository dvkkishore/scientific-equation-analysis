import re

import unicodedata

import pymupdf

from math_understanding.extraction.mathml_recovery import atom

from math_understanding.documents.model import digest

LABEL = re.compile(r"\s*\(([1-9]\d{0,2}(?:\.\d+)?)\)\.?\s*")

MATH_FONTS = ("cambria math", "stix math", "latinmodernmath", "xitsmath")

def tagged_lines(page):
    """Keep isolated original printed labels with original normalized PDF positions."""
    blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]
    lines = [line for block in blocks for line in block.get("lines", []) if tuple(line["dir"]) == (1., 0.)]
    found = []
    for line in lines:
        value = "".join(span["text"] for span in line["spans"])
        result = LABEL.fullmatch(unicodedata.normalize("NFKC", value))
        if result:
            found.append(dict(tag=f"({result[1]})", display_number=result[1], bbox=list(line["bbox"]),
                              baseline=line["spans"][0]["origin"][1], printed_text=value))
    return found, lines

def clip(page, mark, box, output):
    """Save the original displayed region together with its printed tag for visual review."""
    rect = (pymupdf.Rect(box) | pymupdf.Rect(mark)) + (-8, -8, 8, 8)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0), clip=rect & page.rect, alpha=False, annots=False)
    data = pix.tobytes("png")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    return digest(data)

def glyph_tex(text):
    """Serialize identifiable glyphs while preserving visible accents and unknowns."""
    atoms = []
    accents = {"\u0302": "hat", "\u0304": "bar", "\u0307": "dot", "\u0308": "ddot"}
    for character in text:
        if character.isspace():
            continue
        glyph = unicodedata.normalize("NFD", character)
        if character in accents and atoms:
            atoms[-1] = "\\" + accents[character] + "{" + atoms[-1] + "}"
        elif len(glyph) == 2 and glyph[1] in accents:
            atoms.append("\\" + accents[glyph[1]] + "{" + atom(glyph[0]) + "}")
        elif character == "\u2212":
            atoms.append("-")
        elif character == "\u2026":
            atoms.append(r"\ldots")
        elif character == "\u2219":
            atoms.append(r"\cdot")
        else:
            try:
                atoms.append(atom(character))
            except ValueError:
                normalized = unicodedata.normalize("NFKC", character)
                if len(normalized) == 1 and normalized.isascii() and normalized.isalnum():
                    atoms.append(normalized)
                else:
                    raise
    return " ".join(atoms)
