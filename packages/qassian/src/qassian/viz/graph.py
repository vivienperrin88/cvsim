"""The graph view: a weighted graph, a Gaussian graph ``Z`` with its self-loops, or a pattern (D19).

Nodes are circles numbered from 0, edges straight lines. Weights are written at the middle of each
edge unless every edge has weight 1. A diagonal entry is drawn as a self-loop above its node with
its value: for a Gaussian graph ``Z = V + iU`` these are the imaginary self-loops ``i e^{−2r}`` of
finite squeezing (Menicucci, Flammia and van Loock 2011, Fig. 2), the error of the state as a
cluster state. Positions come from :mod:`qassian.viz.layouts` or are given.

A pattern (S15) is drawn as the graph of its ``E`` commands with the pattern's node numbers: input
nodes boxed in a square, output nodes with a double ring, columns by distance from the inputs, and
the measurements listed below the graph in time order (CONVENTIONS.md, "Drawings").
"""

from __future__ import annotations

from dataclasses import fields, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from ..errors import ShapeError
from ..mbqc import Graph, M, Pattern
from . import layouts
from .circuit import value_text
from .scene import Circle, Line, Rect, Scene, Shape, Text

__all__ = ["graph_scene", "pattern_scene", "weight_text"]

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
    return _fitted(_graph_shapes(g, _positions(g, positions), tuple(range(g.num_nodes))))


def pattern_scene(pattern: Pattern, positions: npt.ArrayLike | None = None) -> Scene:
    """The scene of a pattern: the graph of its ``E`` commands, with its inputs, outputs and measurements.

    Nodes carry the pattern's numbers. An input node is boxed in a square and an output node drawn
    with a double ring. The measurements are listed below the graph in time order, one line each:
    ``M<node>: p`` for ``α = β = γ = 0``, otherwise the parameters that are not zero.

    Parameters
    ----------
    pattern
        Any pattern.
    positions
        ``N x 2`` positions of ``pattern.nodes``, in that order; by default
        :func:`~qassian.viz.layouts.layered` from the inputs.

    Raises
    ------
    ShapeError
        ``positions`` is not ``N x 2``.
    """
    g = pattern.graph()
    labels = pattern.nodes
    row = {n: k for k, n in enumerate(labels)}
    if positions is None:
        positions = layouts.layered(g, [row[n] for n in pattern.inputs])
    xy = _positions(g, positions)
    shapes = _graph_shapes(g, xy, labels)
    left, bottom = float(xy[:, 0].min()) - NODE_R, float(xy[:, 1].max()) + NODE_R + 0.6
    measurements = [c for c in pattern.commands if isinstance(c, M)]
    for k, c in enumerate(measurements):
        settings = [f"{s}={value_text(getattr(c, name))}" for name, s in _SETTINGS if getattr(c, name) != 0.0]
        text = f"M{c.node}: " + (", ".join(settings) or "p")
        shapes.append(Text(left, bottom + 0.4 * k, text, "setting", owner=c.node, anchor="start"))
    side = 2 * (NODE_R + 0.08)
    for n in pattern.inputs:
        x, y = xy[row[n]]
        shapes.append(Rect(float(x - side / 2), float(y - side / 2), side, side, "input", owner=n))
    for n in pattern.outputs:
        x, y = xy[row[n]]
        shapes.append(Circle(float(x), float(y), NODE_R + 0.07, "output", owner=n))
    return _fitted(shapes)


_SETTINGS = (("alpha", "α"), ("beta", "β"), ("gamma", "γ"))


def _positions(g: Graph, positions: npt.ArrayLike | None) -> np.ndarray:
    n = g.num_nodes
    xy = layouts.spectral(g) if positions is None else np.asarray(positions, dtype=float)
    if xy.shape != (n, 2) or not np.all(np.isfinite(xy)):
        raise ShapeError(f"positions must be a finite {n} x 2 array, got shape {xy.shape}")
    return xy


def _graph_shapes(g: Graph, xy: np.ndarray, labels: tuple[int, ...]) -> list[Shape]:
    """Edges, weights, self-loops and numbered nodes; row ``j`` of the graph is node ``labels[j]``."""
    n = g.num_nodes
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
            shapes.append(Circle(float(x + d * ux), float(y + d * uy), LOOP_R, "loop", owner=labels[j]))
            d = NODE_R + 2 * LOOP_R + 0.2
            shapes.append(Text(float(x + d * ux), float(y + d * uy), weight_text(A[j, j]), "loop", owner=labels[j]))
    for j in range(n):
        x, y = xy[j]
        shapes.append(Circle(float(x), float(y), NODE_R, "node", owner=labels[j]))
        shapes.append(Text(float(x), float(y), str(labels[j]), "label", owner=labels[j]))
    return shapes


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
    """``(x_min, y_min, x_max, y_max)`` of a shape; text counts 0.18 unit per character from its anchor."""
    if isinstance(s, Line):
        return min(s.x1, s.x2), min(s.y1, s.y2), max(s.x1, s.x2), max(s.y1, s.y2)
    if isinstance(s, Circle):
        return s.cx - s.r, s.cy - s.r, s.cx + s.r, s.cy + s.r
    if isinstance(s, Rect):
        return s.x, s.y, s.x + s.width, s.y + s.height
    assert isinstance(s, Text)
    width = 0.18 * len(s.text)
    left = {"start": s.x, "end": s.x - width}.get(s.anchor, s.x - width / 2)
    return left, s.y - 0.15, left + width, s.y + 0.15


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
