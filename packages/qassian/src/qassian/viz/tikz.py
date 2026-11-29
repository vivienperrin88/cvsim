"""TikZ renderer: a scene as a ``tikzpicture`` for LaTeX documents such as the guide book.

Coordinates are in centimetres (``UNIT`` = 0.8 per scene unit), ``y`` flipped upwards; the colours are
those of :mod:`~qassian.viz.palette`, as RGB so that no package beyond TikZ is needed. Labels
are written for pdfLaTeX: Greek letters, kets and arrows become math, and LaTeX's special
characters are escaped. The output is deterministic, two decimals per coordinate.
"""

from __future__ import annotations

from .palette import SHAPES, TEXT
from .scene import Circle, Line, Polygon, Rect, Scene, Shape

__all__ = ["latex_text", "to_tikz"]

UNIT = 0.8  # centimetres per scene unit, so that scriptsize labels fit their columns


def _rgb(hex_colour: str) -> str:
    """``#2a78d6`` as the TikZ colour ``{rgb,255:red,42;green,120;blue,214}``."""
    r, g, b = (int(hex_colour[i : i + 2], 16) for i in (1, 3, 5))
    return f"{{rgb,255:red,{r};green,{g};blue,{b}}}"


#: (draw colour, fill colour or None) per role, from the palette.
COLOURS = {role: (_rgb(stroke), _rgb(fill) if fill else None) for role, (stroke, fill) in SHAPES.items()}
TEXT_COLOURS = {role: _rgb(colour) for role, colour in TEXT.items()}

_SPECIAL = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "#": r"\#", "$": r"\$", "%": r"\%", "&": r"\&",
            "_": r"\_", "^": r"\^{}", "~": r"\~{}"}  # fmt: skip
_MATH = {"⟩": r"\rangle", "φ": r"\varphi", "θ": r"\theta", "α": r"\alpha", "β": r"\beta", "γ": r"\gamma",
         "η": r"\eta", "κ": r"\kappa", "σ": r"\sigma", "→": r"\to", "²": r"^2", "·": r"\cdot"}  # fmt: skip


def latex_text(text: str) -> str:
    """``text`` for pdfLaTeX: special characters escaped, the symbols of labels as inline math.

    Parameters
    ----------
    text
        A label of a scene (Unicode).
    """
    out = []
    for ch in text:
        if ch in _MATH:
            out.append(f"${_MATH[ch]}$")
        elif ch == "|":
            out.append("$|$")
        else:
            out.append(_SPECIAL.get(ch, ch))
    return "".join(out).replace("$$", "")


def _p(x: float, y: float) -> str:
    def n(v: float) -> str:
        s = f"{v * UNIT:.2f}"
        return "0.00" if s == "-0.00" else s

    return f"({n(x)},{n(-y)})"


def _shape(s: Shape) -> str:
    draw, fill = COLOURS.get(s.role, ("black", None))
    if isinstance(s, Circle) and s.filled:
        fill = draw
    style = f"draw={draw}" + (f", fill={fill}" if fill else "")
    if isinstance(s, Line):
        extra = ", double, double distance=0.8pt" if s.double else ""
        extra += ", dashed" if s.dashed else ""
        return f"\\draw[{style}, line width=0.6pt{extra}] {_p(s.x1, s.y1)} -- {_p(s.x2, s.y2)};"
    if isinstance(s, Rect):
        extra = ", dashed" if s.dashed else ""
        return (
            f"\\draw[{style}, line width=0.6pt, rounded corners=1pt{extra}] "
            f"{_p(s.x, s.y)} rectangle {_p(s.x + s.width, s.y + s.height)};"
        )
    if isinstance(s, Circle):
        return f"\\draw[{style}, line width=0.6pt] {_p(s.cx, s.cy)} circle ({s.r * UNIT:.2f});"
    if isinstance(s, Polygon):
        path = " -- ".join(_p(x, y) for x, y in s.points)
        return f"\\draw[{style}, line width=0.6pt] {path} -- cycle;"
    anchor = {"middle": "", "start": ", anchor=west", "end": ", anchor=east"}[s.anchor]
    colour = f", text={TEXT_COLOURS[s.role]}" if s.role in TEXT_COLOURS else ""
    size = r"\tiny" if s.role in ("weight", "loop", "classical", "setting", "correction") else r"\scriptsize"
    return f"\\node[inner sep=0pt, font={size}{anchor}{colour}] at {_p(s.x, s.y)} {{{latex_text(s.text)}}};"


def to_tikz(scene: Scene) -> str:
    """The ``tikzpicture`` environment of ``scene``.

    Parameters
    ----------
    scene
        Any scene.
    """
    lines = [r"\begin{tikzpicture}"]
    lines.append(f"\\useasboundingbox {_p(0, 0)} rectangle {_p(scene.width, scene.height)};")
    lines.extend(_shape(s) for s in scene.shapes)
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines) + "\n"
