import re

from math_understanding.extraction.mathml_reconstruction import GREEK_TEX, OPERATOR, STYLES, TEXT_ESCAPE

from math_understanding.extraction.latex_selection import GLYPHS

from math_understanding.documents.mathml_layout import OPERATORS

LEX = re.compile(r"\\(?:[A-Za-z]+|.)|[{}]|.", re.S)

ENV = {"aligned", "matrix", "array"}

SAFE_CHAR = re.compile(r"[A-Za-z0-9 \t\r\n.,:;'+\-*/=<>!|()\[\]_^\&]")

MACRO = re.compile(r"\\[A-Za-z]+|\\[^A-Za-z]")

FIXED = (r"\frac \sqrt \overset \underset \boxed \phantom \mathrel \text \multicolumn "
         r"\mkern \kern \boldsymbol \hat \bar \overline \dot \ddot \vec \tilde \begin \end"
         " " + r"\\ \! \: \; \,")

SAFE_MACROS = set(MACRO.findall(" ".join([FIXED, *GREEK_TEX.values(), *OPERATOR.values(), *GLYPHS.values(),
                                        *OPERATORS.values(), *TEXT_ESCAPE.values(), *("\\" + x for x in STYLES.values())])))

def syntax(value):
    """Bound and reject commands, character tricks, improper scope and unsafe environments."""
    if not value or len(value) > 16000 or not value.isascii() or "^^" in value:
        raise ValueError("Empty, oversized, non-ASCII or active character notation")
    brace, env, pos = 0, [], 0
    while m := LEX.match(value, pos):
        tok = m[0]
        pos = m.end()
        if tok in (r"\begin", r"\end"):
            group = re.match(r"\{([a-z]+)\}", value[pos:])
            if group is None or group[1] not in ENV:
                raise ValueError("Environment outside the generated-formula allowlist")
            pos += group.end()
            if tok == r"\begin":
                env.append((group[1], brace))
            elif not env or env.pop() != (group[1], brace):
                raise ValueError("Mismatched or displaced TeX environment")
        elif tok.startswith("\\"):
            if tok not in SAFE_MACROS:
                raise ValueError(f"Macro outside the generated-formula allowlist: {tok}")
            if tok == r"\\" and not env:
                raise ValueError("Row break outside a math environment")
        elif tok in "{}":
            brace += 1 if tok == "{" else -1
        elif not SAFE_CHAR.fullmatch(tok) or tok == "&" and not env:
            raise ValueError(f"Disallowed unescaped TeX token: {tok!r}")
        if not 0 <= brace <= 100 or len(env) > 25:
            raise ValueError("Unbalanced or excessive TeX nesting")
    if brace or env or pos != len(value):
        raise ValueError("Unclosed grouping or environment")
