import re

import math_understanding.recovery.tex_rendering as rendering

import math_understanding.documents.typography as typography

STANDARD = {"\\" + name for name in (
    "left right middle big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr Biggl Biggr "
    "langle rangle lvert rvert lVert rVert vert Vert lbrace rbrace lfloor rfloor lceil rceil "
    "displaystyle textstyle scriptstyle scriptscriptstyle operatorname mathop limits nolimits "
    "dfrac tfrac binom dbinom tbinom stackrel substack mathbb mathcal mathfrak mathsf mathtt "
    "rm bf cal it sf tt mathord mathbin mathopen mathclose mathpunct mathinner "
    "overbrace underbrace widehat widetilde check breve acute grave ring textnormal textbf textit "
    "arg min max inf sup lim limsup liminf det dim ker deg gcd Pr mod bmod pmod pod "
    "quad qquad enspace thinspace medspace thickspace negthinspace not colon setminus smallsetminus "
    "dots ldots cdots vdots ddots dotsb dotsc dotso ell hbar imath jmath Re Im prime "
    "simeq asymp cong propto approx ne neq le leq ge geq notin nin subset subseteq supset supseteq "
    "sqsubseteq sqsupseteq prec preceq succ succeq parallel perp mid nmid equiv triangleq doteq "
    "oplus ominus otimes oslash odot cup cap bigcup bigcap bigoplus bigotimes wedge vee lor land "
    "to gets rightarrow leftarrow leftrightarrow Rightarrow Leftarrow Leftrightarrow "
    "longrightarrow longleftarrow longleftrightarrow Longrightarrow Longleftarrow Longleftrightarrow "
    "mapsto longmapsto uparrow downarrow updownarrow Uparrow Downarrow Updownarrow "
    "sum prod coprod int iint iiint oint partial nabla infty emptyset varnothing forall exists nexists "
    "neg top bot angle measuredangle Box square checkmark dagger ddagger star ast times div bullet "
    "phantom hphantom vphantom rule mspace hspace vspace textsubscript textsuperscript "
    "tiny scriptsize footnotesize small normalsize large Large LARGE huge Huge ensuremath "
    "circ bigcirc backslash lnot mbox textrm hskip vskip mathchoice bm over underbracket overbracket "
    "fbox texttt textsf textsc gtrsim lesssim triangle triangleleft triangleright ntriangleleft "
    "xrightarrow xleftarrow thinspace medspace thickspace enskip smallskip medskip bigskip"
).split()}

ENVIRONMENTS = rendering.ENV | {"alignedat", "gathered", "split", "cases", "dcases", "pmatrix", "bmatrix",
                                "Bmatrix", "vmatrix", "Vmatrix", "smallmatrix"}

ENVIRONMENT = re.compile(r"\\(begin|end)\s*\{([A-Za-z]+)\}")

COMMENTS = re.compile(r"(?<!\\)%[^\r\n]*")

def syntax(value, *, preserve_token_boundaries=False):
    """Check inert math TeX with a mathematical command allowlist and balanced scopes."""
    if not value or len(value) > 16000 or "^^" in value or any(ord(c) < 32 and c not in "\r\n\t" for c in value):
        raise ValueError("empty, oversized or active TeX notation")
    encoded = COMMENTS.sub("", value)
    environments = []

    def safe_environment(match):
        """Map a known environment to the accepted syntax check after matching exact names."""
        action, name = match.groups()
        if name not in ENVIRONMENTS:
            raise ValueError("environment outside the math-only allowlist")
        if action == "begin":
            environments.append(name)
        elif not environments or environments.pop() != name:
            raise ValueError("mismatched math environment")
        return "\\" + action + "{aligned}"

    encoded = ENVIRONMENT.sub(safe_environment, encoded)
    if environments:
        raise ValueError("unclosed math environment")
    extended = STANDARD | typography.FUNCTIONS | {r"\{", r"\}", r"\|", r"\_", r"\ ", r"\%", r"\$",
                                                   r"\&", r"\#", r"\~", r"\^", r"\/", r"\>"}
    # Keep token boundaries adjacent to allowed commands and Unicode glyphs.
    # A bare x can extend an otherwise valid control word (for example \\epsilon\\quad).
    placeholder = "{x}" if preserve_token_boundaries else "x"
    surrogate = rendering.MACRO.sub(lambda m: placeholder if m[0] in extended else m[0], encoded)
    # Converter TeX can carry literal Unicode math and prose. The source remains untouched.
    surrogate = "".join(" " if c == "~" else c if c.isascii() else placeholder for c in surrogate)
    rendering.syntax(surrogate)
