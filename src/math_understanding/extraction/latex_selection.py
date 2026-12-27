import re

import unicodedata

from math_understanding.extraction.mathml_reconstruction import GREEK_TEX, chars

GLYPHS = {"…": r"\ldots", "⋯": r"\cdots", "⋮": r"\vdots", "⋱": r"\ddots",
          "∃": r"\exists", "∀": r"\forall", "∄": r"\nexists", "∅": r"\varnothing",
          "≡": r"\equiv", "≃": r"\simeq", "∼": r"\sim", "≪": r"\ll", "≫": r"\gg",
          "∮": r"\oint", "∬": r"\iint", "∭": r"\iiint", "∝": r"\propto", "†": r"\dagger",
          "‡": r"\ddagger", "∧": r"\wedge", "∨": r"\vee", "≔": r"\mathrel{:=}",
          "⊂": r"\subset", "⊆": r"\subseteq", "⊗": r"\otimes", "⊕": r"\oplus",
          "ℏ": r"\hbar", "ℓ": r"\ell", "∖": r"\setminus", "⇒": r"\Rightarrow", "↦": r"\mapsto",
          "±": r"\pm", "∓": r"\mp", "←": r"\leftarrow", "↔": r"\leftrightarrow"}

UNICODE_STYLES = {"BOLD": (r"\boldsymbol",), "ITALIC": (r"\mathit",),
                  "BOLD ITALIC": (r"\boldsymbol", r"\mathit"),
                  "SANS-SERIF BOLD": (r"\boldsymbol", r"\mathsf"),
                  "SANS-SERIF BOLD ITALIC": (r"\boldsymbol", r"\mathsf", r"\mathit"),
                  "BOLD SCRIPT": (r"\boldsymbol", r"\mathcal"), "BOLD FRAKTUR": (r"\boldsymbol", r"\mathfrak")}

def glyph(character):
    """Convert only documented Unicode operator and typographic distinctions."""
    if character in GLYPHS:
        return GLYPHS[character]
    name = unicodedata.name(character, "")
    match = re.match(r"^MATHEMATICAL (.+) (?:CAPITAL|SMALL|DIGIT) ", name)
    if match and (styles := UNICODE_STYLES.get(match[1])):
        base = unicodedata.normalize("NFKC", character)
        if len(base) == 1 and (base in GREEK_TEX or base.isascii() and base.isalnum()):
            output = GREEK_TEX.get(base, base)
            for style in reversed(styles):
                output = f"{style}{{{output}}}"
            return output
    return chars(character)
