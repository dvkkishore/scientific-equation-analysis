"""Preserve LaTeXML display topology and per-cell mathematical evidence."""

import re
from dataclasses import dataclass
from urllib.parse import unquote

from lxml import etree

from math_understanding.documents.html_adapter import add_math, classes, locator, role_for
from math_understanding.documents.mathml import add_layout, local_name

GROUP = {"ltx_equationgroup", "ltx_equation"}
ROWS = {"ltx_eqn_row", "ltx_equation"}
NUMBERS = {"ltx_tag", "ltx_eqn_eqno", "ltx_tag_equation"}
MATH_NS = "http://www.w3.org/1998/Math/MathML"
RELATIONS = {"=", "≠", "≈", "≡", "≤", "≥", "<", ">", "∼", "↦", "⇒", "∝"}
ADDITIVE = {"+", "-", "−", "±", "∓", "×", "·"}


@dataclass(frozen=True)
class Cell:
    """A physical display cell carrying every MathML sibling in DOM order."""

    dom: object
    math: tuple
    parts: tuple
    slot: int

    @property
    def direct_text(self):
        """Return the raw text cells and tails with their DOM evidence."""
        return tuple((node, value) for kind, node, value in self.parts if kind == "text")


@dataclass(frozen=True)
class Row:
    """One physical row with its cells, presentation operators and local labels."""

    dom: object
    cells: tuple
    labels: tuple
    tags: tuple
    marked_span: bool


def clone_xml(node):
    """Copy MathML structure while preserving lexical text and meaningful attributes."""
    tag = local_name(node)
    out = etree.Element(tag, nsmap={None: MATH_NS} if tag == "math" else None)
    for key, value in node.attrib.items():
        if key == "xml:lang":
            out.set("{http://www.w3.org/XML/1998/namespace}lang", value)
        elif not key.startswith("xmlns") and re.fullmatch(r"[a-zA-Z_][\w.-]*", key):
            out.set(key, value)
    out.text, out.tail = node.text, node.tail
    for child in node:
        if local_name(child):
            out.append(clone_xml(child))
    return out


def xml_snapshot(node):
    """Serialize a standalone XML copy of a mixed HTML/MathML DOM subtree."""
    return etree.tostring(clone_xml(node), encoding="unicode", with_tail=False)


def skip(element):
    """Ignore nonrendered alternatives without treating aria-hidden as visibility."""
    return (local_name(element) in {"script", "template", "style", "noscript"} or
            "hidden" in element.attrib or bool({"math-alt", "ltx_math_alt"} & classes(element)))


def handles(element):
    """Recognize official-style equation wrappers and independent displayed MathML."""
    return bool(GROUP & classes(element)) or (local_name(element) == "math" and element.get("display") == "block")


def reference_type(element, label):
    """Classify local links by their DOM target or explicit printed reference cue."""
    roots = element.getroottree().xpath("//*[@id = $label]", label=unquote(label))
    for target in roots:
        if any(GROUP & classes(n) or ROWS & classes(n) or NUMBERS & classes(n)
               for n in [target, *target.iterancestors()]):
            return "equation"
        by_tag = {"section": "section", "figure": "figure"}
        if local_name(target) in by_tag:
            return by_tag[local_name(target)]
    return "equation" if re.search(r"\bEq(?:uation)?s?\b", "".join(element.itertext()), re.I) else "other"


def inside(element, stop):
    """Yield the element and its ancestors below a known physical boundary."""
    while element is not None and element is not stop:
        yield element
        element = element.getparent()


def math_in(cell):
    """Keep distinct physical MathML, suppressing colocated explicit alternate copies."""
    result = []
    seen = set()
    for node in cell.iter():
        if local_name(node) != "math":
            continue
        ancestors = list(inside(node, cell))
        if any(skip(a) for a in ancestors) or any(local_name(a) == "math" for a in ancestors[1:]):
            continue
        key = signature(node)
        if any(a.get("aria-hidden") == "true" for a in ancestors) and key in seen:
            continue
        result.append(node)
        seen.add(key)
    visible_keys = {signature(m) for m in result
                    if not any(a.get("aria-hidden") == "true" for a in inside(m, cell))}
    return tuple(m for m in result if signature(m) not in visible_keys or
                 not any(a.get("aria-hidden") == "true" for a in inside(m, cell)))


def signature(math):
    """Compare rendered token trees for alternate suppression within one cell."""
    return tuple((local_name(n), (n.text or "").strip(), n.get("mathvariant")) for n in math.iter()
                 if local_name(n) and not any(local_name(a) in ("annotation", "annotation-xml") for a in inside(n, math)))


def mixed_parts(element, selected, excluded_rows):
    """Keep prose, punctuation and math in physical within-cell order."""
    def visit(node):
        """Walk direct text and tails while treating selected math as opaque."""
        name = local_name(node)
        if (not name or node in excluded_rows or skip(node) or name in {"annotation", "annotation-xml"}
                or NUMBERS & classes(node)):
            return
        if name == "math":
            if node in selected:
                yield "math", node, None
            return
        if node.text and node.text.strip():
            yield "text", node, node.text
        for child in node:
            yield from visit(child)
            if child.tail and child.tail.strip():
                yield "text", node, child.tail
    return tuple(visit(element))


def number_metadata(row, root):
    """Collect original row and number aliases while keeping group labels separate."""
    relevant = [n for n in row.iter() if not any(local_name(a) == "tr" for a in inside(n.getparent(), row))
                or n is row]
    markers = [n for n in relevant if NUMBERS & classes(n)]
    aliases = [n for n in relevant if "ltx_equation" in classes(n) and not local_name(n) == "tr"]
    labels = [n.get("id") for n in [row, *markers, *aliases] if n is not root and n.get("id")]
    tags = ["".join(n.itertext()).strip() for n in markers if
            not any(NUMBERS & classes(a) for a in inside(n.getparent(), row))]
    return tuple(dict.fromkeys(labels)), tuple(tag for tag in dict.fromkeys(tags) if tag)


def rows_of(element):
    """Read table-cell and converter row topology without a marker for continuation."""
    candidates = [r for r in element.iterdescendants() if not any(local_name(a) == "math" or skip(a)
                  for a in inside(r, element)) and (local_name(r) == "tr" or (
                  ROWS & classes(r) and not any(local_name(a) == "tr" for a in inside(r.getparent(), element))))]
    candidate_set = set(candidates)
    wrappers = {r for child in candidates for r in inside(child.getparent(), element)
                if r in candidate_set and local_name(r) != "tr"}
    row_nodes = candidate_set - wrappers
    owners = {m: next((a for a in inside(m.getparent(), element) if a in row_nodes), element)
              for m in element.iter() if local_name(m) == "math"}
    roots = [element] if not row_nodes or element in owners.values() else []
    rows = roots + [r for r in candidates if r in row_nodes]
    span_remaining = 0
    found = []
    for row in rows:
        is_number = lambda n: bool(NUMBERS & classes(n))
        columns = [e for e in row if local_name(e) in ("td", "th")] or [row]
        cells = []
        for slot, column in enumerate(columns):
            if not is_number(column):
                selected = tuple(m for m in math_in(column) if owners.get(m) is row)
                cells.append(Cell(column, selected, mixed_parts(column, selected, row_nodes - {row}), slot))
        cells = tuple(cells)
        covers = span_remaining > 0
        span_remaining = max(0, span_remaining - 1)
        for cell in columns:
            if is_number(cell) and (count := cell.get("rowspan", "")).isdigit():
                span_remaining = max(span_remaining, min(int(count) - 1, 100))
        if any(c.math for c in cells):
            labels, tags = number_metadata(row, element)
            found.append(Row(row, cells, labels, tags, covers))
        elif any(c.direct_text for c in cells):
            found.append(Row(row, cells, (), (), False))
    return found


def first_sign(math):
    """Read the leading presentation token without interpreting symbolic meaning."""
    for el in math.iter():
        name = local_name(el)
        if name in {"mo", "mi", "mn", "mtext"} and not any(
                local_name(a) in {"annotation", "annotation-xml"} for a in inside(el, math)):
            return name, (el.text or "").strip()
    return None, None


def boundaries(rows):
    """Return logical candidates and explicitly ambiguous row boundaries."""
    logical, ambiguous = [], set()
    prose_before = False
    for row in rows:
        nonempty = [c for c in row.cells if c.math]
        if not nonempty:
            prose_before = True
            continue
        first = nonempty[0]
        name, op = first_sign(first.math[0])
        own_number = bool(row.tags)
        if logical and not own_number and not prose_before and name == "mo" and op in RELATIONS | ADDITIVE:
            if first.slot > 0 or row.marked_span or op in RELATIONS:
                logical[-1].append(row)
            else:
                ambiguous.add(row.dom)
                logical.append([row])
        else:
            if logical and not own_number and not prose_before and (row.marked_span or first.slot > 0):
                ambiguous.add(row.dom)
            logical.append([row])
        prose_before = False
    return logical, ambiguous


def structured_math(rows):
    """Encode the physical grid using separate cells and presentation children."""
    top = etree.Element(f"{{{MATH_NS}}}math", nsmap={None: MATH_NS})
    table = etree.SubElement(top, "mtable")
    for row in rows:
        tr = etree.SubElement(table, "mtr")
        for cell in row.cells:
            td = etree.SubElement(tr, "mtd")
            for name in ("rowspan", "colspan"):
                if cell.dom.get(name, "").isdigit():
                    td.set("columnspan" if name == "colspan" else name, cell.dom.get(name))
            for kind, child, value in cell.parts:
                if kind == "text":
                    etree.SubElement(td, "mtext").text = value
                    continue
                candidates = list(child)
                semantics = next((el for el in candidates if local_name(el) == "semantics"), None)
                if semantics is not None:
                    candidates = [el for el in semantics if local_name(el) not in ("annotation", "annotation-xml")]
                for source in candidates:
                    if local_name(source):
                        td.append(clone_xml(source))
    return etree.tostring(top, encoding="unicode", with_tail=False)


def emit(doc, element, node, aid):
    """Emit every cell and continuation with exact locators and provisional grouping."""
    rows = rows_of(element)
    row_groups, ambiguous = boundaries(rows)
    if not row_groups:
        return False
    assigned = row_groups if doc.policy == "logical" else [[r for group in row_groups for r in group]]
    fragments = [(r, cell, m, "continuation" if row_index > 0 else
                  "cell" if len(r.cells) > 1 or len(cell.math) > 1 else "whole")
                 for group in row_groups for row_index, r in enumerate(group) for cell in r.cells for m in cell.math]
    possible = {1, len(row_groups)} | {len(row_groups) - i for i in range(1, len(ambiguous) + 1)}
    status = "ambiguous" if ambiguous else "ok"
    group = doc.group(node, locator(element, aid), local_name(element), role_for(element),
                      [(kind, locator(m, aid)) for _, _, m, kind in fragments], possible, status=status)
    if ambiguous:
        doc.unresolved.append("Unclear physical row boundary at " + locator(element, aid)["path"])
    for fragment, (_, cell, m, _) in zip(group["fragments"], fragments, strict=True):
        if cell.dom is not m:
            fragment["locators"].append(locator(cell.dom, aid))
    for selected in assigned:
        owned = {r.dom for r in selected}
        pairs = [(r, fr) for r, fr in zip(fragments, group["fragments"], strict=True) if r[0].dom in owned]
        labels = list(dict.fromkeys(label for row in selected for label in row.labels))
        tags = list(dict.fromkeys(tag for row in selected for tag in row.tags))
        locs = [f["locators"][0] for _, f in pairs]
        affected = any(r.dom in ambiguous for r in selected)
        unit = doc.unit(node, locs, group=group, labels=labels, tags=tags,
                        fragments=[f["fragment_id"] for _, f in pairs], status="ambiguous" if affected else "ok",
                        warning="Boundary may join the previous unit; physical evidence retained." if affected else None)
        if affected:
            unit["eligibility"] = "ambiguous"
        group["tags"].extend(tags)
        if len(pairs) > 1:
            rep = doc.representation(unit, "pmml", structured_math(selected), "derived", status="partial",
                                     warning="Derived visual grid of display fragments; not a whole-formula TeX transcription.")
            add_layout(doc, unit, rep)
        for (_, _, math, _), _ in pairs:
            before = len(doc.data["representations"])
            add_math(doc, unit, math, aid, xml_snapshot=xml_snapshot)
            new = doc.data["representations"][before:]
            supplied = any(r["kind"] == "converter_tex" for r in new)
            if not supplied and math.get("alttext", "").strip():
                doc.representation(unit, "converter_tex", math.get("alttext"), "converter", status="partial",
                                   locators=[locator(math, aid)], warning="Converter alttext; formula scope unverified.")
            if len(pairs) > 1:
                for rep in new:
                    if rep["kind"] in ("converter_tex", "token_stream"):
                        rep["warnings"].append("Individual physical math fragment; whole-formula scope unverified.")
                        if rep["status"] == "ok":
                            rep["status"] = "partial"
    for row in rows:
        for cell in row.cells:
            for source, raw in cell.direct_text:
                doc.span(node, "other" if cell.math else "text", raw, locator(source, aid))
    if label := element.get("id"):
        group["labels"].append(label)
        doc.bind(label, group["group_id"])
    return True
