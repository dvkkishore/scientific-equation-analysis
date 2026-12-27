import re

import unicodedata

from math_understanding.extraction.notation_tokens import GREEK

OPERATOR = {"−": "-", "×": r"\times", "·": r"\cdot", "≤": r"\leq", "≥": r"\geq",
            "≠": r"\neq", "≈": r"\approx", "∑": r"\sum", "∏": r"\prod", "∫": r"\int",
            "∂": r"\partial", "∞": r"\infty", "±": r"\pm", "∇": r"\nabla",
            "∈": r"\in", "→": r"\to", "′": r"\prime", "‖": r"\Vert",
            "⟨": r"\langle", "⟩": r"\rangle", " ": r"\,", "⁣": ",", "⁢": r"\,", "⁡": r"\,",
            "{": r"\{", "}": r"\}", "∗": r"\ast", "\u200b": r"\mkern0mu{}"}

GREEK_TEX = {v: "\\" + k for k, v in GREEK.items() if not (k[0].isupper() and v in "ΑΒΕΖΗΙΚΜΝΟΡΤΧ")}

STYLES = {"normal": "mathrm", "italic": "mathit", "bold": "mathbf", "double-struck": "mathbb",
          "script": "mathcal", "sans-serif": "mathsf", "monospace": "mathtt", "fraktur": "mathfrak"}

TEXT_ESCAPE = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "%": r"\%",
               "&": r"\&", "#": r"\#", "_": r"\_", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}

ACCENT = {"^": "hat", "ˆ": "hat", "¯": "bar", "‾": "overline", "˙": "dot", "¨": "ddot",
          "→": "vec", "˜": "tilde", "~": "tilde"}

STYLED_GLYPH = {"SCRIPT": "mathcal", "DOUBLE-STRUCK": "mathbb", "FRAKTUR": "mathfrak", "MONOSPACE": "mathtt",
                "BOLD": "mathbf", "ITALIC": "mathit", "SANS-SERIF": "mathsf"}

def fail(message):
    """Flag unsupported presentation without dropping a subtree."""
    raise ValueError(message)

def chars(value):
    """Serialize a limited set of presentation characters into literal LaTeX."""
    output = []
    for ch in value:
        if ch in OPERATOR:
            output.append(OPERATOR[ch])
        elif ch in GREEK_TEX:
            output.append(GREEK_TEX[ch])
        elif ch.isascii() and (ch.isalnum() or ch in "+-=()[]<>/|!,:.;' "):
            output.append(ch)
        else:
            name = unicodedata.name(ch, "").removeprefix("MATHEMATICAL ")
            label = re.match(r"^(.+) (?:CAPITAL|SMALL|DIGIT) ", name)
            normalized = unicodedata.normalize("NFKC", ch)
            if not label or label[1] not in STYLED_GLYPH or not (
                    len(normalized) == 1 and normalized.isascii() and normalized.isalnum()):
                fail(f"unsupported presentation character U+{ord(ch):04X}")
            output.append("\\" + STYLED_GLYPH[label[1]] + "{" + normalized + "}")
    return " ".join(output) if any(x.startswith("\\") for x in output) else "".join(output)
