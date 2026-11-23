"""Matplotlib renderer (optional extra ``plot``): a scene drawn on a matplotlib axes.

matplotlib is imported only when this renderer is called (decision D14); without it the call
raises an ``ImportError`` that names the extra to install. The styles follow the SVG renderer's
table of roles.
"""

from __future__ import annotations

from typing import Any

from .scene import Circle, Line, Polygon, Rect, Scene, Text

__all__ = ["to_matplotlib"]

#: (edge colour, face colour) per role, as in the SVG renderer.
COLOURS = {
    "wire": ("#6b6a64", "none"),
    "classical": ("#eb6834", "none"),
    "prepare": ("#2a78d6", "#eaf2fc"),
    "gate": ("#2a78d6", "#eaf2fc"),
    "channel": ("#898781", "#f4f3ef"),
    "measure": ("#1baf7a", "#e6f6ef"),
    "node": ("#2a78d6", "#eaf2fc"),
    "edge": ("#2a78d6", "none"),
    "loop": ("#eb6834", "none"),
}
TEXT_COLOURS = {"mode": "#6b6a64", "weight": "#2a78d6", "loop": "#eb6834", "classical": "#eb6834"}


def to_matplotlib(scene: Scene, ax: Any = None) -> Any:
    """Draw ``scene`` on ``ax`` (a new figure sized to the scene by default) and return the axes.

    Parameters
    ----------
    scene
        Any scene.
    ax
        A matplotlib ``Axes``; a new figure is made when ``None``.

    Raises
    ------
    ImportError
        matplotlib is not installed (install the extra ``qassian[plot]``).
    """
    try:
        import matplotlib.patches as mpatches
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - the development environment has matplotlib
        raise ImportError("drawing with matplotlib needs the optional extra: pip install 'qassian[plot]'") from exc
    if ax is None:
        _, ax = plt.subplots(figsize=(scene.width * 0.5, scene.height * 0.5))
    for z, s in enumerate(scene.shapes):  # z: scene order, as in SVG (later shapes on top)
        edge, face = COLOURS.get(s.role, ("#0b0b0b", "none"))
        if isinstance(s, Line):
            style = "--" if s.dashed else "-"
            if s.double:
                dx, dy = (0.0, 0.04) if s.y1 == s.y2 else (0.04, 0.0)
                for sign in (-1, 1):
                    ax.plot(
                        [s.x1 + sign * dx, s.x2 + sign * dx],
                        [s.y1 + sign * dy, s.y2 + sign * dy],
                        color=edge,
                        lw=0.8,
                        zorder=z,
                    )
            else:
                ax.plot([s.x1, s.x2], [s.y1, s.y2], color=edge, lw=1.2, ls=style, zorder=z)
        elif isinstance(s, Rect):
            ax.add_patch(
                mpatches.FancyBboxPatch(
                    (s.x, s.y), s.width, s.height, boxstyle="round,pad=0,rounding_size=0.06",
                    edgecolor=edge, facecolor=face, lw=1.2, ls="--" if s.dashed else "-", zorder=z,
                )
            )  # fmt: skip
        elif isinstance(s, Circle):
            ax.add_patch(
                mpatches.Circle(
                    (s.cx, s.cy), s.r, edgecolor=edge, facecolor=edge if s.filled else face, lw=1.2, zorder=z
                )
            )
        elif isinstance(s, Polygon):
            ax.add_patch(
                mpatches.Polygon(list(s.points), closed=True, edgecolor=edge, facecolor=face, lw=1.2, zorder=z)
            )
        elif isinstance(s, Text):
            size = 7.0 if s.role in ("weight", "loop", "classical") else 8.0
            ha = {"middle": "center", "start": "left", "end": "right"}[s.anchor]
            ax.text(
                s.x, s.y, s.text, ha=ha, va="center", fontsize=size, color=TEXT_COLOURS.get(s.role, "#0b0b0b"), zorder=z
            )
    ax.set_xlim(0, scene.width)
    ax.set_ylim(scene.height, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax
