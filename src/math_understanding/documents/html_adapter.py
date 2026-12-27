"""Compare structural equation groups against a simple MathML display selector."""

import re
from copy import deepcopy
from urllib.parse import unquote

from lxml import etree, html

from math_understanding.documents.mathml import add_layout, add_tex, local_name, optional_structures, unknown_commands, xml_parse

NODES = {"section": "section", "p": "paragraph", "ul": "list", "ol": "list", "li": "list_item",
         "figure": "figure", "figcaption": "caption", "table": "table", "td": "table_cell",
         "aside": "footnote", "header": "header"}


def classes(element):
    """Return CSS class tokens without relying on string substrings."""
    return set(element.get("class", "").split())


def locator(element, aid):
    """Locate a node by unique document XPath and preserve its optional anchor."""
    path = element.getroottree().getpath(element)
    if ":" in path:
        # HTML-mode prefixed tags need an XPath that resolves without bindings.
        ancestry = list(element.iterancestors())
        path = "".join(f"/*[{1 + sum(isinstance(p.tag, str) for p in n.itersiblings(preceding=True))}]"
                       for n in [*reversed(ancestry), element])
    return dict(artifact_id=aid, status="exact", kind="dom", path=path,
                anchor=element.get("id"))


def read_html(path, maximum_bytes=1_000_000):
    """Parse local UTF-8 bytes and reject entity-bearing or unsupported declarations."""
    data = path.read_bytes()
    if len(data) > maximum_bytes or re.search(br"<!\s*ENTITY\b", data, re.I) or re.search(
            br"<!\s*DOCTYPE\b(?!\s+html\s*>)", data, re.I):
        raise ValueError("Nontrivial DTD, entities, or HTML size outside local bounds")
    return html.fromstring(data, parser=etree.HTMLParser(no_network=True, encoding="utf-8"))


def add_math(doc, unit, math, aid, *, xml_snapshot=None):
    """Preserve presentation and explicitly supplied alternatives separately."""
    origin = "converter"
    semantics = next((child for child in math if local_name(child) == "semantics"), None)
    if semantics is None:
        layout = deepcopy(math)
        loc = locator(math, aid)
    else:
        layout = next((deepcopy(child) for child in semantics
                       if local_name(child) not in ("annotation", "annotation-xml", "")), None)
        loc = locator(semantics, aid)
    if layout is not None:
        source = xml_snapshot(layout) if xml_snapshot else etree.tostring(layout, encoding="unicode", with_tail=False)
        xml_parse(source.encode())
        rep = doc.representation(unit, "pmml", source, origin, locators=[loc])
        add_layout(doc, unit, rep)
    if semantics is not None:
        for alternate in semantics:
            encoding = alternate.get("encoding", "").lower()
            loc = locator(alternate, aid)
            if local_name(alternate) == "annotation" and encoding in ("application/x-tex", "application/x-latex"):
                value = "".join(alternate.itertext())
                unknown = unknown_commands(value)
                issue = "Converter annotation has unresolved commands: " + ", ".join(unknown) if unknown else None
                add_tex(doc, unit, value, "converter_tex", origin, "unsupported" if issue else "ok",
                        issue, loc, convert=False)
            if local_name(alternate) == "annotation-xml" and "content" in encoding and len(alternate):
                value = (xml_snapshot(alternate[0]) if xml_snapshot else
                         etree.tostring(alternate[0], encoding="unicode", with_tail=False))
                xml_parse(value.encode())
                doc.representation(unit, "cmml", value, origin, status="partial", locators=[loc],
                                   warning="Supplied content markup preserved; formal interpretation unverified.")


def role_for(element):
    """Describe the nearest article region that contains a displayed occurrence."""
    roles = {"figure": "float", "figcaption": "caption", "aside": "footnote"}
    for ancestor in element.iterancestors():
        if "appendix" in classes(ancestor):
            return "appendix"
        if local_name(ancestor) in roles:
            return roles[local_name(ancestor)]
        if local_name(ancestor) == "table":
            return "table"
    return "body"


def parse(doc, path, structural, *, groups=None, artifact_id=None, maximum_bytes=1_000_000):
    """Populate a document record from retained HTML and native math markup.

    Parameters
    ----------
    doc : Document
        Destination for source nodes, spans, displays and representations.
    path : pathlib.Path
        Local HTML artifact.
    structural : bool
        Use the structural path instead of the simpler comparison path.
    groups : module, optional
        Display-grouping implementation for the structural path.
    artifact_id : str, optional
        Identity of the artifact used in source locators.
    maximum_bytes : int, optional
        Upper bound on the HTML input size.

    Notes
    -----
    The adapter records the original DOM locations and native representations. A
    group can have several physical rows, so a row break alone cannot establish a
    separate equation.
    """
    root = read_html(path, maximum_bytes)
    aid = artifact_id or path.name
    article = next(iter(root.xpath(".//article")), root)
    doc.root["locators"] = [locator(article, aid)]

    def text(node, value, element):
        """Append non-whitespace mixed text without pulling math into prose."""
        if value and value.strip():
            doc.span(node, "text", value, locator(element, aid))

    def units_for(element, node, rows):
        """Group continuation cells and preserve each independently located unit."""
        row_groups = []
        for row, math in rows:
            continuation = "continuation" in classes(row)
            fragment = ("continuation" if continuation else "row", locator(row, aid))
            entry = (fragment, row, math)
            if continuation and row_groups:
                row_groups[-1].append(entry)
            else:
                row_groups.append([entry])
        fragments = [entry[0] for entries in row_groups for entry in entries]
        group = doc.group(node, locator(element, aid), local_name(element), role_for(element), fragments,
                          [1, len(row_groups)])
        sets = row_groups if doc.policy == "logical" else [[entry for entries in row_groups for entry in entries]]
        cursor = 0
        for entries in sets:
            locs = [entry[0][1] for entry in entries]
            tag_nodes = [tag for _, row, _ in entries
                         for tag in row.iterdescendants() if "ltx_tag" in classes(tag)]
            row_labels = [tag.get("id") for tag in tag_nodes if tag.get("id")]
            tags = ["".join(tag.itertext()) for tag in tag_nodes]
            fragment_ids = [record["fragment_id"] for record in group["fragments"][cursor:cursor + len(entries)]]
            cursor += len(entries)
            unit = doc.unit(node, locs, group=group, labels=row_labels, tags=tags, fragments=fragment_ids)
            group["tags"].extend(tags)
            for kind_loc, _, math in entries:
                if kind_loc[0] != "continuation":
                    add_math(doc, unit, math, aid)
            optional_structures(doc, unit)
        label = element.get("id")
        if label:
            group["labels"].append(label)
            doc.bind(label, group["group_id"])

    def visit(element, node):
        """Extract mixed spans in document order without leaking hidden alternatives."""
        name = local_name(element)
        if not name or name in ("script", "style", "annotation", "annotation-xml"):
            return
        css = classes(element)
        if groups and groups.skip(element):
            return
        if groups and groups.handles(element):
            if groups.emit(doc, element, node, aid):
                return
        if not groups and structural and (element.get("aria-hidden") == "true" or "math-alt" in css):
            return
        if not groups and structural and "ltx_equationgroup" in css:
            rows = []
            for candidate in element.iterdescendants():
                if not ({"ltx_eqn_row", "ltx_equation"} & classes(candidate)):
                    continue
                math = next((el for el in candidate.iterdescendants() if local_name(el) == "math" and
                             not any(a.get("aria-hidden") == "true" or "math-alt" in classes(a)
                                     for a in el.iterancestors())), None)
                if math is not None:
                    rows.append((candidate, math))
            if rows:
                units_for(element, node, rows)
                return
        if name == "math":
            if element.get("display") == "block":
                units_for(element, node, [(element, element)])
            else:
                unit = doc.unit(node, [locator(element, aid)])
                add_math(doc, unit, element, aid, xml_snapshot=groups.xml_snapshot if groups else None)
            return
        if name == "a" and "ltx_ref" in css and element.get("href", "").startswith("#"):
            label = element.get("href")[1:]
            if groups:
                label = unquote(label)
            kind = groups.reference_type(element, label) if groups else "equation"
            doc.reference(node, "".join(element.itertext()), label, locator(element, aid), kind)
            return
        if name in NODES:
            node = doc.node(NODES[name], node, locator(element, aid))
        if "ltx_tag" not in css:
            text(node, element.text, element)
        for child in element:
            visit(child, node)
            text(node, child.tail, element)

    visit(article, doc.root)
