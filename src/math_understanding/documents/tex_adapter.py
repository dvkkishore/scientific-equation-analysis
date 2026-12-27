"""Compare bounded source scanning, lexical parsing and converter output."""

import re

from math_understanding.documents.archive_guards import safe_relative
from math_understanding.documents.mathml import add_tex, optional_structures, unknown_commands

DISPLAY = frozenset("equation align alignat flalign eqnarray gather multline displaymath".split())
MULTI = DISPLAY - {"equation", "multline", "displaymath"}
TEX_EVENT = re.compile(
    r"\\begin\{([^{}\s]+)\}|\\\[|\\\(|(?<!\\)\$\$?|"
    r"\\(?:input|include|section\*?|subsection\*?|eqref|ref|label|intertext)\{[^{}]*\}|"
    r"\\appendix\b|\\end\{[^{}]*\}|\\[\])]")
DEFINITION = re.compile(r"\\(?:re)?newcommand\*?\{\\([A-Za-z]+)\}(?:\[[0-9]+\])?\s*\{")
CONDITIONAL = re.compile(r"\\if[A-Za-z]*\b.*?\\fi\b", re.S)
EDGES = re.compile(r"\\(?:begin|end)\{[^{}]+\}|\\(?:[A-Za-z]+|.)|[{}]", re.S)
LABEL = re.compile(r"\\label\{([^{}]+)\}")
TAG = re.compile(r"\\tag\*?\{([^{}]+)\}")
FORMAT = re.compile(r"\\(?:documentclass|usepackage)\{[^{}]*\}")


def mask_ranges(source, ranges):
    """Blank selected syntax while preserving character positions and newlines."""
    masked = list(source)
    for start, end in ranges:
        masked[start:end] = [c if c == "\n" else " " for c in source[start:end]]
    return "".join(masked)


def inert(source):
    """Mask comments and verbatim text before detecting structural syntax."""
    noise = [match.span() for match in re.finditer(
        r"\\begin\{verbatim\*?\}.*?\\end\{verbatim\*?\}|\\verb\*?([^\s]).*?\1", source, re.S)]
    masked = mask_ranges(source, noise)
    # A percent preceded by an even number of backslashes begins a comment.
    for match in re.finditer("%", masked):
        i = match.start()
        j = i
        while j > 0 and masked[j - 1] == "\\":
            j -= 1
        if (i - j) % 2 == 0:
            end = masked.find("\n", i)
            noise.append((i, end if end != -1 else len(source)))
    return mask_ranges(source, noise)


def find_closing(source, start, opening, closing):
    """Find a bounded closing environment or delimiter without executing TeX."""
    if opening.startswith(r"\begin{"):
        depth = 1
        pattern = re.compile(re.escape(opening) + "|" + re.escape(closing))
        for token in pattern.finditer(source, start):
            depth += 1 if token[0] == opening else -1
            if not depth:
                return token.span()
    else:
        for token in re.finditer(re.escape(closing), source[start:]):
            pos = start + token.start()
            count = 0
            i = pos - 1
            while i >= 0 and source[i] == "\\":
                i -= 1
                count += 1
            if count % 2 == 0:
                return pos, start + token.end()
    raise ValueError(f"Unclosed TeX delimiter or environment: {opening}")


def prepared(source):
    """Treat definitions and conditionals as unsupported evidence for assembly."""
    masked = inert(source)
    marks, definitions = [], []
    for match in DEFINITION.finditer(masked):
        _, end = matching_brace(masked, match.end())
        definitions.append((match[1], match.start(), end))
        marks.append((match.start(), end))
    for match in CONDITIONAL.finditer(masked):
        marks.append(match.span())
    return mask_ranges(masked, marks), definitions


def matching_brace(source, start):
    """Find a closing unescaped brace from inside a group."""
    depth = 1
    for match in EDGES.finditer(source, start):
        if match[0] == "{":
            depth += 1
        elif match[0] == "}":
            depth -= 1
            if not depth:
                return match.span()
    raise ValueError("Unclosed braced TeX argument")


def lexical_math(masked, event):
    """Return mode and exact content intervals for scanner-discovered math."""
    value = event[0]
    env = event[1]
    if env and env.rstrip("*") in DISPLAY:
        close = r"\end{" + env + "}"
        mode = "display"
    elif value in (r"\[", "$$", "$", r"\("):
        close = {r"\[": r"\]", r"\(": r"\)"}.get(value, value)
        mode = "display" if value in ("$$", r"\[") else "inline"
        env = value
    else:
        return None
    end, after = find_closing(masked, event.end(), value, close)
    return mode, env, event.end(), end, after


def walker_math(masked):
    """Discover math independently using LatexWalker node and delimiter offsets."""
    from pylatexenc.latexwalker import LatexEnvironmentNode, LatexMathNode, LatexWalker

    def visit(nodes):
        """Yield outer mathematical constructs before visiting prose wrappers."""
        for node in nodes or []:
            if isinstance(node, LatexMathNode):
                begin, end = node.delimiters
                yield node.pos, (node.displaytype, begin, node.pos + len(begin),
                                 node.pos + node.len - len(end), node.pos + node.len)
                continue
            if isinstance(node, LatexEnvironmentNode) and node.environmentname.rstrip("*") in DISPLAY:
                env = node.environmentname
                opening = re.match(r"\\begin\s*\{" + re.escape(env) + r"\}", masked[node.pos:])
                if opening:
                    closing = re.search(r"\\end\s*\{" + re.escape(env) + r"\}\s*$",
                                        masked[node.pos:node.pos + node.len])
                    if closing:
                        yield node.pos, ("display", env, node.pos + opening.end(),
                                         node.pos + closing.start(), node.pos + node.len)
                continue
            yield from visit(getattr(node, "nodelist", None))
            args = getattr(getattr(node, "nodeargd", None), "argnlist", ())
            for arg in args or ():
                yield from visit(getattr(arg, "nodelist", None))

    nodes, _, _ = LatexWalker(masked, tolerant_parsing=False).get_latex_nodes()
    return dict(visit(nodes))


def tex_loc(name, data, start, end, chain, state="exact"):
    """Convert parser code-point positions to artifact byte offsets."""
    return dict(artifact_id=name, status=state, kind="tex", archive_path=name,
                byte_range=[len(data[:start].encode()), len(data[:end].encode())], include_chain=list(chain))


def split_rows(masked, first, last):
    """Split top-level row breaks while leaving nested matrices and groups intact."""
    parts = []
    env_depth = brace_depth = 0
    cursor = first
    for match in EDGES.finditer(masked, first, last):
        value = match[0]
        if value.startswith(r"\begin{"):
            env_depth += 1
        elif value.startswith(r"\end{"):
            env_depth -= 1
        elif value == "{":
            brace_depth += 1
        elif value == "}":
            brace_depth -= 1
        elif value == r"\\" and not env_depth and not brace_depth:
            parts.append((cursor, match.start()))
            cursor = match.end()
    parts.append((cursor, last))
    return [(a, b) for a, b in parts if masked[a:b].strip()]


def row_sets(masked, rows, env):
    """Associate written continuation rows with their preceding statement."""
    groups = []
    for first, last in rows:
        value = re.sub(r"\\intertext\{[^{}]*\}", "", masked[first:last]).strip()
        continuation = env.rstrip("*") in ("multline", "split") or bool(re.match(r"^&?\s*[-+=]|^&", value))
        if continuation and groups:
            groups[-1].append((first, last, "continuation"))
        else:
            groups.append([(first, last, "row")])
    return groups


def source_math(doc, node, source, masked, name, chain, found, role, parent_label=None):
    """Convert a discovered source span into units, fragments and raw evidence."""
    mode, env, first, last, _ = found
    if not masked[first:last].strip():
        return
    loc = tex_loc(name, source, first, last, chain)
    if mode == "inline":
        unit = doc.unit(node, [loc])
        add_tex(doc, unit, source[first:last], "raw_tex", "author_source")
        return
    intertext = list(re.finditer(r"\\intertext\{([^{}]*)\}", masked[first:last]))
    formula_mask = mask_ranges(masked, [(first + m.start(), first + m.end()) for m in intertext])
    rows = (split_rows(formula_mask, first, last)
            if env.rstrip("*") in MULTI or env.rstrip("*") == "multline" else [(first, last)])
    sets = row_sets(formula_mask, rows, env)
    if env.rstrip("*") not in MULTI:
        sets = [[part for rows in sets for part in rows]]
    fragments = [(kind if len(rows) > 1 else "whole", tex_loc(name, source, a, b, chain))
                 for entries in sets for a, b, kind in entries]
    group = doc.group(node, loc, env, role, fragments, [1, len(sets)])
    if parent_label:
        group["labels"].append(parent_label)
        doc.bind(parent_label, group["group_id"])
    if doc.policy == "block":
        sets = [[part for rows in sets for part in rows]]
    cursor = 0
    for rows in sets:
        a, b = rows[0][0], rows[-1][1]
        expression = source[a:b]
        unknown = unknown_commands(formula_mask[a:b])
        issue = "Unexpanded command(s): " + ", ".join(unknown) if unknown else None
        status = "unsupported" if issue else "ok"
        labels, tags = LABEL.findall(expression), TAG.findall(expression)
        utloc = tex_loc(name, source, a, b, chain)
        fids = [f["fragment_id"] for f in group["fragments"][cursor:cursor + len(rows)]]
        unit = doc.unit(node, [utloc], group=group, labels=labels, tags=tags,
                        fragments=fids, status=status, warning=issue)
        group["tags"].extend(tags)
        cursor += len(rows)
        add_tex(doc, unit, expression, "raw_tex", "author_source", status, issue, utloc)
        optional_structures(doc, unit)
        if issue and len(doc.data["units"]) <= 25:
            doc.unresolved.append(f"{name} bytes {utloc['byte_range']}: {issue}")
    for match in intertext:
        a, b = first + match.start(1), first + match.end(1)
        doc.span(node, "text", match[1], tex_loc(name, source, a, b, chain))


def render_free_source(doc, folder, walker):
    """Read whitelisted fixture members, recurse literally, and preserve audits."""
    file_ids = {a["artifact_id"] for a in doc.data["artifacts"]}

    def load(name, chain, parent):
        """Traverse one source member and its bounded include chain."""
        if name in chain or len(chain) >= 5:
            raise ValueError("Cyclic or overly deep input chain")
        chain = (*chain, name)
        if name not in file_ids:
            raise ValueError("Include target not in fixture artifacts: " + name)
        source = (folder / name).read_bytes().decode("utf-8")
        if len(source) > 40_000:
            raise ValueError("Source exceeds local bounds")
        masked, definitions = prepared(source)
        for macro, start, end in definitions:
            loc = tex_loc(name, source, start, end, chain)
            doc.span(parent, "other", source[start:end], loc, status="unsupported")
            doc.event(doc.method, doc.version, "unsupported",
                      f"Definition of \\{macro} preserved without expansion ({name} {loc['byte_range']}).", [name])
        for match in CONDITIONAL.finditer(inert(source)):
            doc.unresolved.append(f"Uninterpreted conditional in {name} at character {match.start()}.")
            doc.span(parent, "other", match[0], tex_loc(name, source, *match.span(), chain), status="unsupported")
        discovered = walker_math(masked) if walker else {}
        section = parent
        paragraph = None
        role = "body"
        parent_label = None

        def prose(a, b):
            """Keep distinct source text spans, including tails surrounding math."""
            nonlocal paragraph
            for match in re.finditer(r"[^\n]+", masked[a:b]):
                value = match[0].strip()
                if not value or value in ("{", "}", ".") or value.startswith("\\"):
                    continue
                start, end = a + match.start(), a + match.end()
                loc = tex_loc(name, source, start, end, chain)
                if paragraph is None:
                    paragraph = doc.node("paragraph", section, loc)
                doc.span(paragraph, "text", source[start:end], loc)

        cursor = 0
        while event := TEX_EVENT.search(masked, cursor):
            start, end = event.span()
            prose(cursor, start)
            raw = event[0]
            math = discovered.get(start) if walker else lexical_math(masked, event)
            if math:
                source_math(doc, (paragraph if math[0] == "inline" and paragraph else section),
                            source, masked, name, chain, math, role, parent_label)
                paragraph = paragraph if math[0] == "inline" else None
                cursor = math[-1]
                continue
            loc = tex_loc(name, source, start, end, chain)
            command, _, value = raw.partition("{")
            value = value.removesuffix("}")
            if command in (r"\input", r"\include"):
                target = safe_relative(value if value.endswith(".tex") else value + ".tex")
                load(target, chain, section)
                paragraph = None
            elif command.rstrip("*") in (r"\section", r"\subsection"):
                section = doc.node("section", parent, loc)
                doc.span(section, "text", value, loc)
                paragraph = None
            elif command in (r"\eqref", r"\ref"):
                doc.reference(paragraph or section, raw, value, loc)
            elif raw == r"\appendix":
                role = "appendix"
            elif command == r"\begin" and value.rstrip("*") in ("figure", "table"):
                role = "float" if value.startswith("figure") else "table"
            elif command == r"\end" and value.rstrip("*") in ("figure", "table"):
                role = "body"
            elif raw == r"\begin{subequations}":
                label = LABEL.match(masked, end)
                parent_label = label[1] if label else None
            elif raw == r"\end{subequations}":
                parent_label = None
            cursor = end
        prose(cursor, len(masked))

    load("main.tex", (), doc.root)
