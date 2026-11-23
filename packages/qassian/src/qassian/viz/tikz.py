"""TikZ renderer: a scene as a ``tikzpicture`` for LaTeX documents such as the guide book.

Coordinates are in centimetres (``UNIT`` = 0.8 per scene unit), ``y`` flipped upwards; the colours are
the book's (blue, orange, aqua and grey, as RGB so that no package beyond TikZ is needed). Labels
are written for pdfLaTeX: Greek letters, kets and arrows become math, and LaTeX's special
characters are escaped. The output is deterministic, two decimals per coordinate.
"""

from __future__ import annotations

from .scene import Circle, Line, Polygon, Rect, Scene, Shape

__all__ = ["latex_text", "to_tikz"]

UNIT = 0.8  # centimetres per scene unit, so that scriptsize labels fit their columns


def _rgb(r: int, g: int, b: int) -> str:
    return f"{{rgb,255:red,{r};green,{g};blue,{b}}}"


BLUE, BLUE_FILL = _rgb(42, 120, 214), _rgb(234, 242, 252)
ORANGE = _rgb(235, 104, 52)
AQUA, AQUA_FILL = _rgb(27, 175, 122), _rgb(230, 246, 239)
GREY, GREY_FILL, WIRE = _rgb(137, 135, 129), _rgb(244, 243, 239), _rgb(107, 106, 100)

#: (draw colour, fill colour or None) per role, as in the SVG renderer.
COLOURS = {
    "wire": (WIRE, None),
    "classical": (ORANGE, None),
    "prepare": (BLUE, BLUE_FILL),
    "gate": (BLUE, BLUE_FILL),
    "channel": (GREY, GREY_FILL),
    "measure": (AQUA, AQUA_FILL),
    "node": (BLUE, BLUE_FILL),
    "edge": (BLUE, None),
    "loop": (ORANGE, None),
}
TEXT_COLOURS = {"mode": WIRE, "weight": BLUE, "loop": ORANGE, "classical": ORANGE}

_SPECIAL = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "#": r"\#", "$": r"\$", "%": r"\%", "&": r"\&",
            "_": r"\_", "^": r"\^{}", "~": r"\~{}"}  # fmt: skip
_MATH = {"⟩": r"\rangle", "φ": r"\varphi", "θ": r"\theta", "α": r"\alpha", "η": r"\eta", "κ": r"\kappa",
         "σ": r"\sigma", "→": r"\to", "²": r"^2", "·": r"\cdot"}  # fmt: skip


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
    size = r"\tiny" if s.role in ("weight", "loop", "classical") else r"\scriptsize"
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
