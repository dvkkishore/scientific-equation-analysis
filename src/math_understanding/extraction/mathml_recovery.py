import re

import unicodedata

from math_understanding.extraction.mathml_reconstruction import ACCENT, STYLES, TEXT_ESCAPE

from math_understanding.extraction.latex_selection import glyph

from math_understanding.documents.mathml import local_name

OPERATORS = dict(zip("\u2218\u22c5\u2229\u2250\u22a4\u22a5\u27c2\u27fc\u2016\u27e8\u27e9\u2209\u2032\u2217", (
    r"\circ", r"\cdot", r"\cap", r"\doteq", r"\top", r"\bot", r"\perp", r"\longmapsto",
    r"\Vert", r"\langle", r"\rangle", r"\notin", r"\prime", r"\ast"), strict=True))

FONTS = {"DOUBLE-STRUCK": "mathbb", "SCRIPT": "mathcal", "FRAKTUR": "mathfrak", "SANS-SERIF": "mathsf",
         "MONOSPACE": "mathtt"}

FORMATS = {"left": "l", "center": "c", "right": "r"}

WIDTH = re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)(?:em|ex|pt|mu)")

ABSENT = {"", "0", "0.0", "0pt", "0em", "0ex", "0.0pt", "0.0em", "0.0ex"}

def atom(character):
    """Use explicit source-glyph mappings and the accepted passage and notation comparison glyph inventory."""
    if character in {"\u200b", "\u2061"}:
        return ""
    if character in OPERATORS:
        return OPERATORS[character]
    name = unicodedata.name(character, "")
    normalized = unicodedata.normalize("NFKC", character)
    if len(normalized) == 1 and normalized.isascii() and normalized.isalnum():
        for marker, command in FONTS.items():
            if name.startswith((f"MATHEMATICAL {marker} ", f"{marker} CAPITAL ", f"{marker} SMALL ")):
                return "\\" + command + "{" + normalized + "}"
    return glyph(character)

def token(node):
    """Retain token styling, applying a combining macron only to its observed base."""
    parts = []
    for character in (node.text or "").strip():
        if character == "\u0304" and parts:
            parts[-1] = r"\bar{" + parts[-1] + "}"
        elif value := atom(character):
            parts.append(value)
    result = " ".join(parts) if any(p.startswith("\\") for p in parts) else "".join(parts)
    return styled(node, result)

def styled(node, value):
    """Carry observed MathML variant and display style explicitly."""
    if variant := node.get("mathvariant"):
        if variant not in STYLES:
            raise ValueError(f"Unsupported math variant {variant}")
        value = "\\" + STYLES[variant] + "{" + value + "}"
    if style := node.get("displaystyle"):
        if style not in {"true", "false"}:
            raise ValueError("Unrecognized displaystyle")
        value = "{" + (r"\displaystyle " if style == "true" else r"\textstyle ") + value + "}"
    return value

def text(node):
    """Retain exact visible text of simple native text and link wrappers."""
    if any(local_name(child) not in {"a", "span", "b", "i", "em", "strong"} for child in node.iterdescendants()):
        raise ValueError("Unsupported nested source text markup")
    value = "".join(node.itertext()).replace("\u00a0", " ")
    return r"\text{" + "".join(TEXT_ESCAPE.get(c, c) for c in value) + "}"

def grid(node):
    """Serialize complete rectangular presentation tables with column alignment preserved."""
    rows = list(node)
    if not rows or len(rows) > 40 or any(local_name(row) != "mtr" for row in rows):
        raise ValueError("Unsupported table row structure")
    columns = len(rows[0])
    table_align = node.get("columnalign", "").split()
    if not 1 <= columns <= 24 or any(len(row) != columns for row in rows):
        raise ValueError("Table is not a nonempty rectangular grid")
    align = []
    for i in range(columns):
        marked = {row[i].get("columnalign") for row in rows} - {None}
        if len(marked) > 1:
            raise ValueError("Conflicting cell alignment in one column")
        value = next(iter(marked), table_align[min(i, len(table_align) - 1)] if table_align else "center")
        if value not in FORMATS:
            raise ValueError("Unknown column alignment")
        align.append(FORMATS[value])
    value_rows = []
    for row in rows:
        cells = []
        for cell in row:
            if local_name(cell) != "mtd" or any(cell.get(key, "1") != "1" for key in ("rowspan", "columnspan")):
                raise ValueError("Source table has a spanning or unsupported cell")
            cells.append(render(cell))
        value_rows.append(" & ".join(cells))
    return r"\begin{array}{" + "".join(align) + "}" + r" \\ ".join(value_rows) + r"\end{array}"

def multiscripts(node):
    """Preserve one postscript pair and one explicit prescript pair."""
    children = list(node)
    marker = [i for i, n in enumerate(children) if local_name(n) == "mprescripts"]
    if len(marker) > 1 or len(children) < 3:
        raise ValueError("Unsupported multiscript grouping")
    end = marker[0] if marker else len(children)
    pre, post = children[end + 1:] if marker else [], children[1:end]
    if len(pre) not in {0, 2} or len(post) not in {0, 2} or not (pre or post):
        raise ValueError("Unsupported multiscript count")

    def scripts(pair):
        """Carry each nonempty script in its source slot."""
        return "".join(op + "{" + render(part) + "}" for op, part in zip("_^", pair) if local_name(part) != "none")

    return ("{}" + scripts(pre) if pre else "") + "{" + render(children[0]) + "}" + scripts(post)

def render(node):
    """Render accounted branches or abstain on an unsupported presentation construct."""
    tag = local_name(node)
    children = list(node)
    if tag in {"mi", "mn", "mo"} and not children:
        return token(node)
    if tag == "mtext":
        return text(node)
    if tag in {"math", "mrow", "mstyle", "mtd"}:
        return styled(node, " ".join(render(child) for child in children))
    if tag == "mpadded":
        if any(node.get(key, "") not in ABSENT for key in ("width", "height", "depth", "lspace", "voffset")):
            raise ValueError("Dimension-changing MathML padding requires review")
        if node.get("width"):
            raise ValueError("Absolute MathML padding width requires review")
        return " ".join(render(child) for child in children)
    if tag == "mtable":
        return grid(node)
    if tag == "mmultiscripts":
        return multiscripts(node)
    if tag == "mphantom" and not children and not (node.text or "").strip():
        if any(node.get(key, "") not in ABSENT for key in ("width", "height", "depth")):
            raise ValueError("An empty phantom has a nonzero dimension")
        return r"\phantom{}"
    if tag == "mspace":
        width = node.get("width", "0")
        if any(node.get(key, "") not in ABSENT for key in ("height", "depth")):
            raise ValueError("Unsupported vertical space")
        if width in ABSENT:
            return ""
        if WIDTH.fullmatch(width):
            return (r"\mkern" if width.endswith("mu") else r"\kern") + width + "{}"
        raise ValueError("Unsupported spacing unit")
    if tag in {"mover", "munder"} and len(children) == 2:
        edge = "".join(children[1].itertext()).strip()
        if tag == "munder" and edge == "\u23df":
            return r"\underbrace{" + render(children[0]) + "}"
        if tag == "mover" and edge == "\u23de":
            return r"\overbrace{" + render(children[0]) + "}"
        if tag == "mover" and edge in ACCENT and node.get("accent") != "false":
            return "\\" + ACCENT[edge] + "{" + render(children[0]) + "}"
        if node.get("accent") == "true" or node.get("accentunder") == "true":
            raise ValueError("Unmapped accent")
        command = r"\overset" if tag == "mover" else r"\underset"
        return command + "{" + render(children[1]) + "}{" + render(children[0]) + "}"
    parts = ["{" + render(child) + "}" for child in children]
    if tag in {"msub", "msup"} and len(parts) == 2:
        return parts[0] + ("_" if tag == "msub" else "^") + parts[1]
    if tag == "msubsup" and len(parts) == 3:
        return parts[0] + "_" + parts[1] + "^" + parts[2]
    if tag == "munderover" and len(parts) == 3 and not {"accent", "accentunder"} & set(node.attrib):
        return r"\overset" + parts[2] + "{" + r"\underset" + parts[1] + parts[0] + "}"
    if tag == "mfrac" and len(parts) == 2 and node.get("linethickness") in (None, "1") and node.get("bevelled") != "true":
        return r"\frac" + "".join(parts)
    if tag in {"msqrt", "mphantom"} and parts:
        return (r"\sqrt" if tag == "msqrt" else r"\phantom") + "{" + "".join(parts) + "}"
    if tag == "mroot" and len(parts) == 2:
        return r"\sqrt[" + parts[1] + "]" + parts[0]
    raise ValueError(f"Unsupported MathML node {tag}")
