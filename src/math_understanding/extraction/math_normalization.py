from math_understanding.extraction.formula_reconstruction import syntax as baseline_syntax

STYLES = ("displaystyle", "textstyle", "scriptstyle", "scriptscriptstyle")

COMPONENT = lambda style: rf"{{\mathrel{{\hbox to0.0pt{{$\{style}\perp$\hss}}\mkern 2.0mu{{\{style}\perp}}}}}}"

DOUBLE_PERP = r"\mathchoice" + "".join(COMPONENT(s) for s in STYLES)

CANONICAL = r"\mathrel{" + DOUBLE_PERP + "}"

def syntax(value):
    """Check real math and one sealed, exactly matched typesetting primitive as inert data."""
    baseline_syntax(value.replace(CANONICAL, r"\mathrel{\perp}"))
