"""SVG renderer: a scene as a standalone SVG document (no dependency; shown inline by Jupyter).

The output is deterministic: coordinates with two decimals, shapes in scene order, styles from a
fixed table of roles (CONVENTIONS.md, "Drawings"), so that an unchanged scene gives byte-for-byte
the same file. The colours are those of the guide book (blue for quantum operations, orange for
classical lines, aqua for measurements), readable on a light and a dark page.
"""

from __future__ import annotations

from xml.sax.saxutils import escape

from .scene import Circle, Line, Polygon, Rect, Scene, Shape

__all__ = ["to_svg"]

SCALE = 48.0  # pixels per unit
FONT = 12  # pixels

STYLE = """\
.wire{stroke:#6b6a64;stroke-width:1.2;fill:none}
.classical{stroke:#eb6834;stroke-width:1;fill:none}
.prepare{stroke:#2a78d6;stroke-width:1.2;fill:#eaf2fc}
.gate{stroke:#2a78d6;stroke-width:1.2;fill:#eaf2fc}
.gate.dot{fill:#2a78d6}
.channel{stroke:#898781;stroke-width:1.2;fill:#f4f3ef;stroke-dasharray:4 3}
.measure{stroke:#1baf7a;stroke-width:1.2;fill:#e6f6ef}
.node{stroke:#2a78d6;stroke-width:1.4;fill:#eaf2fc}
.edge{stroke:#2a78d6;stroke-width:1.4;fill:none}
.loop{stroke:#eb6834;stroke-width:1.2;fill:none}
text{font-family:'IBM Plex Sans','Helvetica Neue',Arial,sans-serif;font-size:12px;fill:#0b0b0b;
 dominant-baseline:central}
text.mode{fill:#6b6a64}
text.weight{fill:#2a78d6;font-size:11px}
text.loop{fill:#eb6834;font-size:11px;stroke:none}
text.classical{fill:#eb6834;font-size:11px;stroke:none}
"""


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
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f"<style>\n{STYLE}</style>",
    ]
    for shape in scene.shapes:
        lines.extend(_shape(shape))
    lines.append("</svg>")
    return "\n".join(lines) + "\n"
