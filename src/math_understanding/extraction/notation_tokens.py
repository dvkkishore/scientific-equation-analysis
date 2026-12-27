"""Bounded token and structural notation candidates."""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256

from lxml import etree
from math_understanding.documents.mathml import TOKENS, local_name, xml_parse

GREEK = dict(zip("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega".split(),
                 "αβγδεζηθικλμνξοπρστυφχψω", strict=True))
GREEK.update({name.capitalize(): glyph.upper() for name, glyph in list(GREEK.items())})
GREEK.update(varepsilon="ϵ", vartheta="ϑ", varphi="ϕ", varpi="ϖ", varrho="ϱ", varsigma="ς")
ELEMENTARY = set("sum prod int iint oint nabla partial lim log ln exp sin cos tan cot arcsin arccos arctan max min sqrt frac dfrac tfrac cdot times pm mp infty".split())
ELEMENTARY |= set("∑ ∏ ∫ ∇ ∂ √ sin cos tan log lim exp max min + - − ± = × · < > ≤ ≥ ≠ ≈ →".split())
STYLES = {"mathbf", "mathit", "mathrm", "mathsf", "mathtt", "mathbb", "mathcal", "mathfrak", "boldsymbol",
          "hat", "widehat", "bar", "overline", "dot", "ddot", "vec", "tilde", "widetilde"}
FORMATTING = {"left", "right", "big", "Big", "quad", "qquad", "displaystyle", "textstyle", "limits", "nolimits",
              "begin", "end", "label", "tag", "text", "notag", "nonumber"}
DISPLAY_REPS = ("raw_tex", "converter_tex", "reconstructed_tex", "pdf_glyphs")
MATH_REPS = DISPLAY_REPS + ("pmml",)


@dataclass(frozen=True)
class Atom:
    """Keep lexical or structural evidence for one notation candidate."""

    raw: str
    role: str
    decision: str
    start: int | None = None
    end: int | None = None
    xpath: str | None = None
    components: tuple = ()
    warning: str | None = None


def surface(value):
    """Normalize documented notation aliases while retaining raw source separately."""
    value = unicodedata.normalize("NFC", value.strip())
    value = re.sub(r"\\([A-Za-z]+)", lambda m: GREEK.get(m[1], m[0]), value)
    return re.sub(r"([_^])\{([^{}\W])\}", r"\1\2", value)


def loc_matches(source, fragment):
    """Check that the representation locator sits at or within the source fragment."""
    if source["kind"] != fragment["kind"] or source["artifact_id"] != fragment["artifact_id"]:
        return False
    if source["kind"] == "dom":
        return source["path"] == fragment["path"] or source["path"].startswith(fragment["path"] + "/")
    if source["kind"] == "tex":
        a, b = source["byte_range"]
        c, d = fragment["byte_range"]
        return source["archive_path"] == fragment["archive_path"] and c <= a < b <= d
    return source == fragment


def by_unit(doc):
    """Index the original representation records without mutating them."""
    result = defaultdict(list)
    for r in doc["representations"]:
        result[r["unit_id"]].append(r)
    return result


def display_sources(doc, unit, representations, group=None):
    """Choose one observable lexical fragment per physical slot and retain pMML fallback."""
    reps = [r for r in representations if r["kind"] in MATH_REPS and r["value"] and
            r["status"] not in ("failed", "not_attempted")]
    order = {k: i for i, k in enumerate(MATH_REPS)}
    if len(unit["fragment_ids"]) < 2:
        return [sorted(reps, key=lambda r: (order[r["kind"]], r["origin"] == "derived"))] if reps else []
    if group is None:
        group = next(g for g in doc["groups"] if g["group_id"] == unit["group_id"])
    owned = set(unit["fragment_ids"])
    result = []
    for fragment in group["fragments"]:
        if fragment["fragment_id"] not in owned:
            continue
        matching = [r for r in reps if r["origin"] != "derived" and len(r["locators"]) == 1 and
                    loc_matches(r["locators"][0], fragment["locators"][0])]
        result.append(sorted(matching, key=lambda r: order[r["kind"]]))
    return result


def group_end(tokens, start):
    """Return the exclusive end of one token or one balanced TeX group."""
    if start >= len(tokens):
        return start
    if tokens[start][0] != "{":
        return start + 1
    depth = 1
    for i in range(start+1, len(tokens)):
        if tokens[i][0] in ("{", "}"):
            depth += 1 if tokens[i][0] == "{" else -1
            if depth == 0:
                return i + 1
    return start


def role_for(value):
    """Classify notation without asserting its scientific meaning."""
    command = value.lstrip("\\")
    if command in ELEMENTARY or value in ELEMENTARY:
        return "elementary_operator", "excluded"
    if command in GREEK or re.fullmatch(r"[^\W\d_]", value):
        return "quantity", "included"
    if value[0].isdigit():
        return "number", "excluded"
    if value.startswith("\\"):
        return "unknown", "uncertain"
    if "\ufffd" in value or "\x00" in value:
        return "unknown", "uncertain"
    return "delimiter", "excluded"


def tex_atoms(value, structured):
    """Segment bounded TeX or glyph text while retaining exact representation offsets."""
    if len(value) > 6000:
        return [Atom(value[:250], "unknown", "uncertain", warning="Expression exceeds lexical budget.")]
    tokens = [(m[0], m.start(), m.end()) for m in TOKENS.finditer(value)]
    integral = any(t[0] in (r"\int", r"\iint", r"\oint", "∫") for t in tokens)
    result, i = [], 0
    while i < len(tokens):
        v, start, end = tokens[i]
        command = v.lstrip("\\")
        role, decision = role_for(v)
        j = i + 1
        components = ()
        if structured and command in STYLES | {"operatorname"} and j < len(tokens) and tokens[j][0] == "{":
            stop = group_end(tokens, j)
            if stop > j+2:
                end = tokens[stop-1][2]
                argument = value[tokens[j][2]:tokens[stop-1][1]]
                components = (argument,)
                role = "named_operator" if command == "operatorname" else "compound"
                decision = "included" if command == "operatorname" or re.fullmatch(r"\s*(?:[^\W\d_]|\\[A-Za-z]+)\s*", argument) else "uncertain"
                if argument in ELEMENTARY or integral and command == "mathrm" and argument == "d":
                    role, decision = "elementary_operator", "excluded"
                j = stop
        elif structured and command in {"text", "begin", "end", "tag", "label"} and j < len(tokens):
            stop = group_end(tokens, j)
            if stop > j:
                end, j = tokens[stop-1][2], stop
            role, decision = "formatting", "excluded"
        elif command in FORMATTING or command in STYLES:
            role, decision = "formatting", "excluded"
        elif structured and v == "d" and integral and j < len(tokens) and role_for(tokens[j][0])[1] == "included":
            role, decision = "elementary_operator", "excluded"
        if structured and decision == "included" and j < len(tokens) and tokens[j][0] in ("_", "'", "^"):
            base = value[start:end]
            alt, a, b = tokens[j]
            stop = j+1 if alt == "'" else group_end(tokens, j+1)
            if stop > j + (alt != "'"):
                script = "" if alt == "'" else value[tokens[j+1][1]:tokens[stop-1][2]].strip("{}")
                if alt != "^" or not re.fullmatch(r"[-+]?\d+", script):
                    end, j = tokens[stop-1][2], stop
                    components = components + (base,) + ((script,) if script else ())
                    role, decision = "compound", "uncertain" if alt == "^" else decision
        result.append(Atom(value[start:end], role, decision, start, end, components=components))
        i = j
    return result


def presentation_atoms(value):
    """Walk a bounded pMML representation when converter notation is absent."""
    try:
        tree = xml_parse(value.encode())
    except (ValueError, etree.XMLSyntaxError):
        return [Atom("", "unknown", "uncertain", warning="Unparseable presentation representation.")]
    result = []

    def walk(el):
        """Walk native notation in document order while retaining token roles and attachment structure."""
        tag = local_name(el)
        body = "".join(el.itertext()).strip()
        path = el.getroottree().getpath(el)
        if tag in {"annotation", "annotation-xml", "mtext"}:
            return
        if tag in ("msub", "msup", "msubsup") and len(el) >= 2 and local_name(el[0]) == "mi":
            base = "".join(el[0].itertext())
            script = "".join(el[1].itertext())
            variable_style = el[0].get("mathvariant")
            if variable_style:
                base = styled(base, variable_style)
            if tag == "msup" and script.isdecimal():
                for child in el:
                    walk(child)
            else:
                value = base + ("_" if tag != "msup" else "^") + "{" + script + "}"
                if len(el) == 3:
                    value += "^{" + "".join(el[2].itertext()) + "}"
                result.append(Atom(value, "compound", "uncertain" if tag != "msub" else "included",
                                   xpath=path, components=(base, script)))
            return
        if tag in ("mi", "mn", "mo", "merror") and body:
            raw = styled(body, el.get("mathvariant"))
            if tag == "mi" and body not in ELEMENTARY:
                role, decision = ("quantity", "included") if "\ufffd" not in body else ("unknown", "uncertain")
            else:
                role, decision = role_for(body) if tag != "merror" else ("unknown", "uncertain")
            result.append(Atom(raw, role, decision, xpath=path))
            return
        for child in el:
            walk(child)
    walk(tree)
    return result


def styled(body, variant):
    """Retain a controlled style spelling for presentation MathML."""
    style = {"bold": "mathbf", "italic": "mathit", "normal": "mathrm", "double-struck": "mathbb",
             "script": "mathcal", "sans-serif": "mathsf", "monospace": "mathtt"}.get(variant)
    return f"\\{style}{{{body}}}" if style else f"{variant}({body})" if variant else body


def identifiers(doc, unit, sources, mode):
    """Preserve originals, offsets, compound components and provisional identity."""
    outcomes = []
    for choices in sources:
        suitable = [r for r in choices if r["kind"] != "pmml" or mode == "structured"]
        if not suitable:
            continue
        rep = suitable[0]
        if mode == "structured" and rep["status"] == "unsupported":
            rep = next((r for r in suitable if r["kind"] == "pmml" and r["status"] == "ok"), rep)
        atoms = presentation_atoms(rep["value"]) if rep["kind"] == "pmml" else tex_atoms(rep["value"], mode == "structured")
        for atom in atoms:
            raw, decision = atom.raw, atom.decision
            if rep["origin"] in ("pdf_geometry", "reconstruction") and decision == "included":
                decision = "uncertain"
            ident = (unit["unit_id"], rep["rep_id"], atom.start, atom.end, atom.xpath, mode, raw)
            oid = "o-" + sha256(repr(ident).encode()).hexdigest()[:20]
            offsets = [atom.start, atom.end] if atom.start is not None else None
            token_ids = [t["token_id"] for t in rep["tokens"] if offsets and
                         atom.start <= t["start_cp"] < t["end_cp"] <= atom.end]
            outcomes.append(dict(occurrence_id=oid, doc_id=doc["doc_id"], unit_id=unit["unit_id"],
                                 export_id=unit["export_id"], rep_id=rep["rep_id"], token_ids=token_ids,
                                 rep_cp=offsets, structural_xpath=atom.xpath, raw_notation=raw, surface_key=surface(raw),
                                 role=atom.role, components=list(atom.components), decision=decision,
                                 identity_status="provisional" if decision != "excluded" else "classified",
                                 scope_hint=unit["group_id"], method_id="identifiers", arm=mode,
                                 locators=rep["locators"], warnings=[atom.warning] if atom.warning else []))
    return outcomes


def inline_key(doc, unit, reps):
    """Identify a single marked inline quantity for exact same-paper cue matching."""
    best = next((r for r in reps if r["kind"] in ("raw_tex", "converter_tex") and r["value"]), None)
    if best:
        atoms = tex_atoms(best["value"], True)
    else:
        pmml = next((r for r in reps if r["kind"] == "pmml" and r["value"]), None)
        atoms = presentation_atoms(pmml["value"]) if pmml else []
    meaningful = [a for a in atoms if a.decision in ("included", "uncertain")]
    if len(meaningful) == 1 and meaningful[0].decision == "included":
        if not any(a.role in ("number", "elementary_operator") for a in atoms):
            return surface(meaningful[0].raw)
    return None
