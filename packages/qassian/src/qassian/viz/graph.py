"""The graph view: a weighted graph, or a Gaussian graph ``Z`` with its self-loops (decision D19).

Nodes are circles numbered from 0, edges straight lines. Weights are written at the middle of each
edge unless every edge has weight 1. A diagonal entry is drawn as a self-loop above its node with
its value: for a Gaussian graph ``Z = V + iU`` these are the imaginary self-loops ``i e^{−2r}`` of
finite squeezing (Menicucci, Flammia and van Loock 2011, Fig. 2), the error of the state as a
cluster state. Positions come from :mod:`qassian.viz.layouts` or are given.
"""

from __future__ import annotations

from dataclasses import fields, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from ..errors import ShapeError
from ..mbqc import Graph
from . import layouts
from .scene import Circle, Line, Scene, Shape, Text

__all__ = ["graph_scene", "weight_text"]

NODE_R = 0.22
LOOP_R = 0.2
MARGIN = 0.8


def weight_text(w: complex | float) -> str:
    """A weight with three significant digits: ``0.5``, ``-1``, ``i0.135``, ``1+i0.1``.

    Parameters
    ----------
    w
        Real or complex weight.
    """
    z = complex(w)
    if z.imag == 0:
        return f"{z.real:.3g}"
    imaginary = f"i{abs(z.imag):.3g}"
    if z.real == 0:
        return imaginary if z.imag > 0 else f"-{imaginary}"
    return f"{z.real:.3g}{'+' if z.imag > 0 else '-'}{imaginary}"


def graph_scene(graph: Graph | npt.ArrayLike, positions: npt.ArrayLike | None = None) -> Scene:
    """The scene of ``graph``.

    Parameters
    ----------
    graph
        A :class:`~qassian.mbqc.Graph` or an adjacency matrix (real or complex).
    positions
        ``N x 2`` node positions in units (``y`` down); :func:`~qassian.viz.layouts.spectral` by
        default.

    Raises
    ------
    ShapeError
        ``positions`` is not ``N x 2``.
    """
    g = graph if isinstance(graph, Graph) else Graph(graph)
    n = g.num_nodes
    xy = layouts.spectral(g) if positions is None else np.asarray(positions, dtype=float)
    if xy.shape != (n, 2) or not np.all(np.isfinite(xy)):
        raise ShapeError(f"positions must be a finite {n} x 2 array, got shape {xy.shape}")
    A = np.asarray(g.adjacency)
    shapes: list[Shape] = []
    weighted = any(w != 1 for _, _, w in g.edges)
    for j, k, w in g.edges:
        (x1, y1), (x2, y2) = xy[j], xy[k]
        shapes.append(Line(float(x1), float(y1), float(x2), float(y2), "edge"))
        if weighted:
            dx, dy = x2 - x1, y2 - y1
            norm = max(float(np.hypot(dx, dy)), 1e-12)
            mx, my = (x1 + x2) / 2 - 0.18 * dy / norm, (y1 + y2) / 2 + 0.18 * dx / norm
            shapes.append(Text(float(mx), float(my), weight_text(w), "weight"))
    for j in range(n):
        if A[j, j] != 0:
            ux, uy = _free_direction(xy, g.neighbours(j), j)
            x, y = xy[j]
            d = NODE_R + LOOP_R - 0.04
            shapes.append(Circle(float(x + d * ux), float(y + d * uy), LOOP_R, "loop", owner=j))
            d = NODE_R + 2 * LOOP_R + 0.2
            shapes.append(Text(float(x + d * ux), float(y + d * uy), weight_text(A[j, j]), "loop", owner=j))
    for j in range(n):
        x, y = xy[j]
        shapes.append(Circle(float(x), float(y), NODE_R, "node", owner=j))
        shapes.append(Text(float(x), float(y), str(j), "label", owner=j))
    return _fitted(shapes)


def _free_direction(xy: np.ndarray, neighbours: tuple[int, ...], j: int) -> tuple[float, float]:
    """Unit vector into the largest empty angle around node ``j`` (straight up without neighbours)."""
    if not neighbours:
        return 0.0, -1.0
    angles = np.sort([np.arctan2(xy[k, 1] - xy[j, 1], xy[k, 0] - xy[j, 0]) for k in neighbours])
    gaps = np.diff(np.concatenate([angles, [angles[0] + 2 * np.pi]]))
    widest = int(np.argmax(gaps))
    middle = angles[widest] + gaps[widest] / 2
    return float(np.cos(middle)), float(np.sin(middle))


def _extent(s: Shape) -> tuple[float, float, float, float]:
    """``(x_min, y_min, x_max, y_max)`` of a shape; text counts 0.09 unit per character each side."""
    if isinstance(s, Line):
        return min(s.x1, s.x2), min(s.y1, s.y2), max(s.x1, s.x2), max(s.y1, s.y2)
    if isinstance(s, Circle):
        return s.cx - s.r, s.cy - s.r, s.cx + s.r, s.cy + s.r
    assert isinstance(s, Text)
    half = 0.09 * len(s.text)
    return s.x - half, s.y - 0.15, s.x + half, s.y + 0.15


def _fitted(shapes: list[Shape]) -> Scene:
    """The scene with every shape moved so that the drawing starts at the margin, coordinates rounded to 1e-6."""
    boxes = np.array([_extent(s) for s in shapes])
    dx, dy = MARGIN - boxes[:, 0].min(), MARGIN - boxes[:, 1].min()
    width = float(boxes[:, 2].max() + dx + MARGIN)
    height = float(boxes[:, 3].max() + dy + MARGIN)
    moved = []
    for s in shapes:
        changes: dict[str, Any] = {}
        for f in fields(s):
            value = getattr(s, f.name)
            if isinstance(value, float):
                shift = dx if f.name in ("x", "x1", "x2", "cx") else dy if f.name in ("y", "y1", "y2", "cy") else 0.0
                changes[f.name] = round(value + shift, 6)
        moved.append(replace(s, **changes))
    return Scene(round(width, 6), round(height, 6), tuple(moved))
