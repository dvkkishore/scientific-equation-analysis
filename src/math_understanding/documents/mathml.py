"""Preserve syntax and layout without making scientific meaning inferences."""

import re
from importlib.metadata import version

from lxml import etree

TOKENS = re.compile(r"\\(?:[A-Za-z]+|[^\n])|[0-9]+(?:\.[0-9]+)?|[^\s]")
COMMANDS = frozenset(r"""
begin end frac dfrac tfrac sqrt text mathrm mathbf mathit mathbb mathcal mathsf mathtt
hat bar dot ddot vec tilde overline underline widehat left right middle
alpha beta gamma delta epsilon varepsilon theta lambda mu nu pi rho sigma tau phi varphi omega
Gamma Delta Theta Lambda Pi Sigma Phi Omega infty partial nabla leq geq neq times cdot pm
sum prod int sin cos tan log exp lim quad qquad tag notag nonumber label operatorname
""".split())
LAYOUT_ROLES = {
    "mfrac": ("above", "below"), "msub": ("base", "subscript"),
    "msup": ("base", "superscript"), "msubsup": ("base", "subscript", "superscript"),
    "mover": ("base", "above"), "munder": ("base", "below"),
    "munderover": ("base", "below", "above"), "mroot": ("inside", "index"),
    "mtable": ("row",), "mtr": ("cell",), "mtd": ("inside",), "msqrt": ("inside",),
}
PRESENTATION = frozenset({
    "math", "mrow", "mi", "mn", "mo", "mtext", "mspace", "mstyle", "mfenced", "merror",
    "mpadded", "mphantom", "menclose", "mmultiscripts", "mprescripts", "none", *LAYOUT_ROLES,
})


def local_name(node):
    """Get element local name for XML and HTML parsing modes."""
    return node.tag.rsplit("}", 1)[-1].rsplit(":", 1)[-1].lower() if isinstance(node.tag, str) else ""


def xml_parse(data, *, maximum_bytes=1_000_000):
    """Parse bounded XML with DTDs and external entity resolution disabled."""
    if len(data) > maximum_bytes or re.search(br"<!\s*(?:DOCTYPE|ENTITY)\b", data, re.I):
        raise ValueError("XML DTD/entities or size outside local bounds")
    parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, recover=False)
    return etree.fromstring(data, parser)


def bare_tex(text):
    """Remove only supported numbering metadata from a comparison copy."""
    return re.sub(r"\\(?:label|tag\*?|intertext)\{[^{}]*\}|\\(?:notag|nonumber)\b", "", text)


def values(text):
    """Compare token spellings conservatively, retaining spaces inside text."""
    text = bare_tex(text)
    pieces = re.split(r"(\\text\{[^{}]*\})", text)
    return [token for piece in pieces if piece for token in
            ([piece] if piece.startswith(r"\text{") else
             TOKENS.findall(re.sub(r"(?<!\\)([_^])\{([A-Za-z0-9])\}", r"\1\2", piece)))]


def token_kind(value):
    """Assign a lexical category while preserving the original spelling."""
    if value in ("_", "^"):
        return "script"
    if value[0] == "\\":
        return "style" if value[1:] in ("mathbf", "mathit", "mathbb", "mathcal", "mathrm") else "command"
    if value[0].isdigit():
        return "number"
    if value in "{}[]()&":
        return "delimiter"
    if value in "+-=<>*/|,;":
        return "operator"
    return "symbol"


def unknown_commands(text):
    """Find unsupported controls without treating row-break backslashes as commands."""
    commands = {value[1:] for value in TOKENS.findall(text) if re.fullmatch(r"\\[A-Za-z]+", value)}
    return sorted(commands - COMMANDS)


def tokens_for(rep):
    """Generate typed tokens with exact code-point ranges on their parent."""
    return [dict(token_id=f"{rep['rep_id']}:t{i}", kind=token_kind(match[0]), value=match[0],
                 start_cp=match.start(), end_cp=match.end(), source_token_ids=[], mapping_status="source")
            for i, match in enumerate(TOKENS.finditer(rep["value"]), 1)]


def add_tex(doc, unit, value, kind, origin, status="ok", warning=None, locator=None, convert=True):
    """Save immutable TeX and tokenize it; convert only bounded supported syntax."""
    rep = doc.representation(unit, kind, value, origin, status=status, warning=warning,
                             locators=[locator] if locator else None)
    rep["tokens"] = tokens_for(rep)
    adapter = ("tex_tokens", "1")
    derived = [dict(t, token_id=t["token_id"].replace(rep["rep_id"] + ":", "tokens:" + rep["rep_id"] + ":"),
                    source_token_ids=[t["token_id"]], mapping_status="mapped") for t in rep["tokens"]]
    stream = doc.representation(unit, "token_stream", value, "derived", parent=rep, tokens=derived,
                                method=adapter, status=status, warning=warning)
    doc.event(*adapter, status, "Lossless lexical tokens; whitespace survives in the parent value.",
              [rep["rep_id"]], [stream["rep_id"]])
    if convert:
        tex_to_pmml(doc, unit, rep)
    return rep


def tex_to_pmml(doc, unit, parent):
    """Try local presentation conversion, recording unknown commands as unsupported."""
    from latex2mathml.converter import convert
    method = ("latex2mathml", version("latex2mathml"))
    expression = bare_tex(parent["value"])
    unknown = unknown_commands(expression)
    value = None
    if unknown or parent["status"] in ("unsupported", "ambiguous") or not expression.strip():
        status = "unsupported"
        detail = "Unresolved source syntax: " + (", ".join(unknown) if unknown else parent["status"])
    elif len(expression) > 2048:
        status, detail = "unsupported", "Expression exceeds the bounded conversion length."
    else:
        try:
            value = convert(expression)
            xml_parse(value.encode())
            status, detail = "ok", "Local presentation conversion; exact rendering fidelity unverified."
        except Exception as exc:
            value = None
            status, detail = "failed", f"{type(exc).__name__}: {exc}"
    rep = doc.representation(unit, "pmml", value, "derived", parent=parent, method=method,
                             status=status, warning=detail)
    doc.event(*method, status, detail, [parent["rep_id"]], [rep["rep_id"]])
    if value is not None:
        add_layout(doc, unit, rep)


def add_layout(doc, unit, parent):
    """Map presentation element relationships to a bounded visual layout tree."""
    root = xml_parse(parent["value"].encode())
    nodes, edges = [], []
    method = ("pmml_to_slt", "1")

    def walk(element):
        """Return the layout-node ID while preserving child and argument order."""
        name = local_name(element)
        key = f"{parent['rep_id']}:slt{len(nodes) + 1}"
        value = (element.text or "").strip() or None
        if element.get("mathvariant"):
            value = f"{value or ''}[{element.get('mathvariant')}]"
        status = "ok" if name in PRESENTATION and name != "merror" else "unsupported"
        nodes.append(dict(tree_node_id=key, kind=name, value=value, token_ids=[], status=status))
        children = [child for child in element if local_name(child)]
        roles = LAYOUT_ROLES.get(name, ("next",))
        for i, child in enumerate(children):
            child_key = walk(child)
            edges.append(dict(from_id=key, to_id=child_key, role=roles[min(i, len(roles) - 1)],
                              argument_index=i))
        return key

    walk(root)
    status = "ok" if all(node["status"] == "ok" for node in nodes) else "partial"
    detail = "Visual attachment and argument order only; no application or implicit multiplication inferred."
    rep = doc.representation(unit, "slt", parent["value"], "derived", parent=parent,
                             nodes=nodes, edges=edges, status=status, method=method, warning=detail)
    doc.event(*method, status, detail, [parent["rep_id"]], [rep["rep_id"]])


def optional_structures(doc, unit):
    """Register semantic-tree abstention for ambiguous or non-evaluated grammar."""
    allowed = [r for r in doc.data["representations"] if r["rep_id"] in unit["representation_ids"]
               and r["kind"] in ("raw_tex", "converter_tex")]
    if not allowed:
        return
    parent = allowed[0]
    ambiguity = bool(re.fullmatch(r"[a-zA-Z]+\([a-zA-Z]+\)|[A-Z]{2,}", parent["value"].strip()))
    method = ("formal_structure", "1")
    status = "ambiguous" if ambiguity else "not_attempted"
    detail = ("Application or juxtaposition cannot establish an operator." if ambiguity else
              "General mathematical AST and operator-tree inference are outside the bounded pilot.")
    outputs = [doc.representation(unit, kind, None, "derived", status=status, parent=parent,
                                  warning=detail, method=method)["rep_id"] for kind in ("ast", "opt")]
    doc.event(*method, status, detail, [parent["rep_id"]], outputs)
