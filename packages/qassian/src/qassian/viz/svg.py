"""SVG renderer: a scene as a standalone SVG document (no dependency; shown inline by Jupyter).

The output is deterministic: coordinates with two decimals, shapes in scene order, styles from a
fixed table of roles (CONVENTIONS.md, "Drawings"), so that an unchanged scene gives byte-for-byte
the same file. The colours are those of :mod:`~qassian.viz.palette`.
"""

from __future__ import annotations

from xml.sax.saxutils import escape

from .palette import INK, SHAPES, TEXT
from .scene import Circle, Line, Polygon, Rect, Scene, Shape

__all__ = ["to_svg"]

SCALE = 48.0  # pixels per unit


def _rule(role: str, width: str, extra: str = "") -> str:
    stroke, fill = SHAPES[role]
    return f".{role}{{stroke:{stroke};stroke-width:{width};fill:{fill or 'none'}{extra}}}"


STYLE = (
    "\n".join(
        [
            _rule("wire", "1.2"),
            _rule("classical", "1"),
            _rule("prepare", "1.2"),
            _rule("gate", "1.2"),
            f".gate.dot{{fill:{SHAPES['gate'][0]}}}",
            _rule("channel", "1.2", ";stroke-dasharray:4 3"),
            _rule("measure", "1.2"),
            _rule("node", "1.4"),
            _rule("edge", "1.4"),
            _rule("loop", "1.2"),
            f"text{{font-family:'IBM Plex Sans','Helvetica Neue',Arial,sans-serif;font-size:12px;fill:{INK};",
            " dominant-baseline:central}",
            f"text.mode{{fill:{TEXT['mode']}}}",
            f"text.weight{{fill:{TEXT['weight']};font-size:11px}}",
            f"text.loop{{fill:{TEXT['loop']};font-size:11px;stroke:none}}",
            f"text.classical{{fill:{TEXT['classical']};font-size:11px;stroke:none}}",
        ]
    )
    + "\n"
)

#: Rules of the pattern view, written only into drawings of patterns (other drawings stay as they were).
PATTERN_STYLE = (
    "\n".join(
        [
            _rule("input", "1.2"),
            _rule("output", "1.2"),
            f"text.setting{{fill:{TEXT['setting']};font-size:11px;stroke:none}}",
        ]
    )
    + "\n"
)
PATTERN_ROLES = frozenset({"input", "output", "setting"})

#: Rules of the flow view, written only into drawings of flows.
FLOW_STYLE = (
    "\n".join(
        [
            _rule("correction", "1.2"),
            f"text.correction{{fill:{TEXT['correction']};font-size:11px;stroke:none}}",
        ]
    )
    + "\n"
)


def _n(v: float) -> str:
    """A coordinate in pixels with two decimals and no negative zero."""
    s = f"{v * SCALE:.2f}"
    return "0.00" if s == "-0.00" else s


def _shape(s: Shape) -> list[str]:
    if isinstance(s, Line):
        dash = ' stroke-dasharray="4 3"' if s.dashed else ""
        if s.double:  # two thin parallel strokes
            if s.y1 == s.y2:
                offsets = [(0.0, -0.04), (0.0, 0.04)]
            else:
                offsets = [(-0.04, 0.0), (0.04, 0.0)]
            return [
                f'<line class="{s.role}" x1="{_n(s.x1 + dx)}" y1="{_n(s.y1 + dy)}" '
                f'x2="{_n(s.x2 + dx)}" y2="{_n(s.y2 + dy)}"{dash}/>'
                for dx, dy in offsets
            ]
        return [f'<line class="{s.role}" x1="{_n(s.x1)}" y1="{_n(s.y1)}" x2="{_n(s.x2)}" y2="{_n(s.y2)}"{dash}/>']
    if isinstance(s, Rect):
        dash = ' stroke-dasharray="4 3"' if s.dashed else ""
        return [
            f'<rect class="{s.role}" x="{_n(s.x)}" y="{_n(s.y)}" width="{_n(s.width)}" '
            f'height="{_n(s.height)}" rx="3"{dash}/>'
        ]
    if isinstance(s, Circle):
        cls = f"{s.role} dot" if s.filled else s.role
        return [f'<circle class="{cls}" cx="{_n(s.cx)}" cy="{_n(s.cy)}" r="{_n(s.r)}"/>']
    if isinstance(s, Polygon):
        points = " ".join(f"{_n(x)},{_n(y)}" for x, y in s.points)
        return [f'<polygon class="{s.role}" points="{points}"/>']
    anchor = {"middle": "middle", "start": "start", "end": "end"}[s.anchor]
    return [f'<text class="{s.role}" x="{_n(s.x)}" y="{_n(s.y)}" text-anchor="{anchor}">{escape(s.text)}</text>']


def to_svg(scene: Scene) -> str:
    """The SVG document of ``scene`` (UTF-8 text, one element per line).

    Parameters
    ----------
    scene
        Any scene.
    """
    w, h = _n(scene.width), _n(scene.height)
    roles = {s.role for s in scene.shapes}
    style = STYLE + (PATTERN_STYLE if roles & PATTERN_ROLES else "") + (FLOW_STYLE if "correction" in roles else "")
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f"<style>\n{style}</style>",
    ]
    for shape in scene.shapes:
        lines.extend(_shape(shape))
    lines.append("</svg>")
    return "\n".join(lines) + "\n"
