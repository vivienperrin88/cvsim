"""The graph view: a weighted graph, a Gaussian graph ``Z`` with its self-loops, or a pattern (D19).

Nodes are circles numbered from 0, edges straight lines. Weights are written at the middle of each
edge unless every edge has weight 1. A diagonal entry is drawn as a self-loop above its node with
its value: for a Gaussian graph ``Z = V + iU`` these are the imaginary self-loops ``i e^{−2r}`` of
finite squeezing (Menicucci, Flammia and van Loock 2011, Fig. 2), the error of the state as a
cluster state. Positions come from :mod:`qassian.viz.layouts` or are given.

A pattern (S15) is drawn as the graph of its ``E`` commands with the pattern's node numbers: input
nodes boxed in a square, output nodes with a double ring, columns by distance from the inputs, and
the measurements listed below the graph in time order (CONVENTIONS.md, "Drawings").

A CV flow (S16) is drawn in graphix's style: the layers in columns, the first measured on the left
and the outputs on the right; the graph's edges dashed; one arrow from each measured node ``j`` to
each node ``k`` of its correction, labelled with ``c_k`` (the correction is ``X_k(−c_k m_j)``).

A qubit flow (Q3) is drawn the same way, with one arrow from ``u`` to each other node of ``p(u)`` and no
label on it. The lines below the graph give what arrows cannot: the nodes of each plane or axis, and
the nodes that belong to their own correction set.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from ..errors import ShapeError
from ..mbqc import CVFlow, Graph, M, Pattern, QubitFlow
from ..mbqc.qubit_flows import LABELS
from ..mbqc.stepping import Step
from . import layouts
from .circuit import value_text
from .scene import Circle, Line, Polygon, Rect, Scene, Shape, Text

__all__ = ["flow_scene", "graph_scene", "pattern_scene", "steps_scenes", "weight_text"]

NODE_R = 0.22
LOOP_R = 0.2
MARGIN = 0.8
FLOW_GAP = 3.0  # distance between the layers of a flow, in units
# Every other layer of a qubit flow is lowered by a quarter of a row: an arrow that skips a layer crosses it on a row
# or half-way between two, so it passes beside the nodes.
FLOW_STAGGER = layouts.SPACING / 4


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
    lines: list[tuple[str, int | None]] = []
    for c in pattern.commands:
        if isinstance(c, M):
            settings = [f"{s}={value_text(getattr(c, name))}" for name, s in _SETTINGS if getattr(c, name) != 0.0]
            lines.append((f"M{c.node}: " + (", ".join(settings) or "p"), c.node))
    shapes += _lines_below(xy, lines)
    shapes += _ends(xy, row, pattern.inputs, pattern.outputs)
    return _fitted(shapes)


def flow_scene(flow: CVFlow | QubitFlow, positions: npt.ArrayLike | None = None) -> Scene:
    """The scene of a CV or qubit flow: its open graph by layers, with the correction arrows.

    Parameters
    ----------
    flow
        A flow from :func:`~qassian.mbqc.find_cv_flow` or :func:`~qassian.mbqc.find_qubit_flow`, or built by hand.
    positions
        ``N x 2`` positions of ``flow.open_graph.nodes``, in that order; by default
        :func:`~qassian.viz.layouts.columns` of the layers, the first measured on the left, ``FLOW_GAP``
        apart so that the labels of the arrows fit; every other layer of a qubit flow is lowered, because its
        arrows often skip layers.

    Raises
    ------
    ShapeError
        ``positions`` is not ``N x 2``.
    """
    og = flow.open_graph
    labels = og.nodes
    row = {n: k for k, n in enumerate(labels)}
    if positions is None:
        positions = layouts.columns(list(reversed(flow.layers)), labels, FLOW_GAP)
        if isinstance(flow, QubitFlow):
            positions[[row[n] for layer in flow.layers[1::2] for n in layer], 1] += FLOW_STAGGER
    xy = _positions(og.graph, positions)
    # dashed edges, weights two thirds along (crossing edges between two layers meet half-way)
    graph_shapes = _graph_shapes(og.graph, xy, labels, along=2 / 3)
    shapes = [replace(s, dashed=True) if isinstance(s, Line) else s for s in graph_shapes]
    if isinstance(flow, CVFlow):
        for j, correction in flow.corrections.items():
            for k, c in correction.items():
                shapes += _arrow(xy[row[j]], xy[row[k]], weight_text(c), owner=j)
    else:
        for u, correcting in flow.corrections.items():
            for v in sorted(correcting - {u}):
                shapes += _arrow(xy[row[u]], xy[row[v]], None, owner=u)
        shapes += _lines_below(xy, _qubit_flow_lines(flow))
    shapes += _ends(xy, row, og.inputs, og.outputs)
    return _fitted(shapes)


def steps_scenes(pattern: Pattern, steps: Sequence[Step], positions: npt.ArrayLike | None = None) -> list[Scene]:
    """One scene per step of :func:`qassian.mbqc.stepping.measurement_steps`, on one canvas.

    Each scene draws the Gaussian graph of the nodes left, at the positions of the whole pattern
    (:func:`~qassian.viz.layouts.layered` from the inputs by default), with its self-loops; inputs
    boxed, outputs ringed; the node measured next ringed in the colour of measurements. The captions of
    the steps are not drawn: the canvas fits the graph, and :class:`qassian.viz.Steps` shows them once.

    Parameters
    ----------
    pattern
        The pattern the steps come from.
    steps
        Its steps.
    positions
        ``N x 2`` positions of ``pattern.nodes``, in that order.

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
    frames = []
    for k, step in enumerate(steps):
        nodes = step.nodes
        sub = xy[[row[n] for n in nodes]]
        shapes = _graph_shapes(step.graph, sub, nodes) if step.graph is not None else []
        shapes += _ends(
            xy, row, tuple(n for n in pattern.inputs if n in nodes), tuple(n for n in pattern.outputs if n in nodes)
        )
        nxt = steps[k + 1].measured if k + 1 < len(steps) else None
        if nxt is not None:  # drawn first, so that the node and its label stay on top
            x, y = xy[row[nxt]]
            shapes.insert(0, Circle(float(x), float(y), NODE_R + 0.12, "measure", owner=nxt))
        frames.append(shapes)
    return _fitted_together(frames)


def _ends(xy: np.ndarray, row: dict[int, int], inputs: tuple[int, ...], outputs: tuple[int, ...]) -> list[Shape]:
    """Inputs boxed in a square, outputs with a double ring."""
    side = 2 * (NODE_R + 0.08)
    shapes: list[Shape] = []
    for n in inputs:
        x, y = xy[row[n]]
        shapes.append(Rect(float(x - side / 2), float(y - side / 2), side, side, "input", owner=n))
    for n in outputs:
        x, y = xy[row[n]]
        shapes.append(Circle(float(x), float(y), NODE_R + 0.07, "output", owner=n))
    return shapes


def _arrow(start: np.ndarray, end: np.ndarray, label: str | None, owner: int) -> list[Shape]:
    """An arrow from the rim of the node at ``start`` to the rim of the node at ``end``, with its label, if any.

    The label sits near the tail, a quarter of the way along, on the side opposite to the edge weights: the arrows
    leaving one node fan out there, before they cross the arrows of other nodes.
    """
    (x1, y1), (x2, y2) = start, end
    length = max(float(np.hypot(x2 - x1, y2 - y1)), 1e-12)
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    gap = NODE_R + 0.1  # clear of the output ring
    tail = (float(x1 + NODE_R * ux), float(y1 + NODE_R * uy))
    tip = (float(x2 - gap * ux), float(y2 - gap * uy))
    head, half = 0.16, 0.07
    base = (tip[0] - head * ux, tip[1] - head * uy)
    wing = (-uy * half, ux * half)
    lx, ly = x1 + (x2 - x1) / 4 + 0.16 * uy, y1 + (y2 - y1) / 4 - 0.16 * ux
    arrow: list[Shape] = [
        Line(tail[0], tail[1], base[0], base[1], "correction", owner=owner),
        Polygon(
            (tip, (base[0] + wing[0], base[1] + wing[1]), (base[0] - wing[0], base[1] - wing[1])),
            "correction",
            owner=owner,
        ),
    ]
    return arrow if label is None else [*arrow, Text(float(lx), float(ly), label, "correction", owner=owner)]


def _qubit_flow_lines(flow: QubitFlow) -> list[tuple[str, int | None]]:
    """The nodes of each plane or axis, then those in their own correction set."""
    groups = [(label, [u for u in flow.corrections if flow.labels[u] == label]) for label in LABELS]
    groups.append(("in their own set", [u for u, correcting in flow.corrections.items() if u in correcting]))
    return [(f"{name}: " + ", ".join(str(u) for u in nodes), None) for name, nodes in groups if nodes]


def _lines_below(xy: np.ndarray, lines: list[tuple[str, int | None]]) -> list[Shape]:
    """Lines of text under the graph, ``(text, the node it belongs to)``."""
    left, top = float(xy[:, 0].min()) - NODE_R, float(xy[:, 1].max()) + NODE_R + 0.6
    return [Text(left, top + 0.4 * k, text, "setting", owner=n, anchor="start") for k, (text, n) in enumerate(lines)]


_SETTINGS = (("alpha", "α"), ("beta", "β"), ("gamma", "γ"))


def _positions(g: Graph, positions: npt.ArrayLike | None) -> np.ndarray:
    n = g.num_nodes
    xy = layouts.spectral(g) if positions is None else np.asarray(positions, dtype=float)
    if xy.shape != (n, 2) or not np.all(np.isfinite(xy)):
        raise ShapeError(f"positions must be a finite {n} x 2 array, got shape {xy.shape}")
    return xy


def _graph_shapes(g: Graph, xy: np.ndarray, labels: tuple[int, ...], along: float = 0.5) -> list[Shape]:
    """Edges, weights, self-loops and numbered nodes; row ``j`` of the graph is node ``labels[j]``.

    The weight of an edge ``j < k`` is written at the fraction ``along`` of the way from ``j`` to ``k``.
    """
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
            mx, my = x1 + along * dx - 0.18 * dy / norm, y1 + along * dy + 0.18 * dx / norm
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
    if isinstance(s, Polygon):
        xs, ys = [x for x, _ in s.points], [y for _, y in s.points]
        return min(xs), min(ys), max(xs), max(ys)
    assert isinstance(s, Text)
    width = 0.18 * len(s.text)
    left = {"start": s.x, "end": s.x - width}.get(s.anchor, s.x - width / 2)
    return left, s.y - 0.15, left + width, s.y + 0.15


def _fitted(shapes: list[Shape]) -> Scene:
    """The scene with every shape moved so that the drawing starts at the margin, coordinates rounded to 1e-6."""
    return _fitted_together([shapes])[0]


def _fitted_together(frames: list[list[Shape]]) -> list[Scene]:
    """Scenes of several frames moved by the same amount onto one canvas, so that a node keeps its place."""
    boxes = np.array([_extent(s) for shapes in frames for s in shapes])
    dx, dy = MARGIN - boxes[:, 0].min(), MARGIN - boxes[:, 1].min()
    width = round(float(boxes[:, 2].max() + dx + MARGIN), 6)
    height = round(float(boxes[:, 3].max() + dy + MARGIN), 6)
    return [Scene(width, height, tuple(_moved(s, dx, dy) for s in shapes)) for shapes in frames]


def _moved(s: Shape, dx: float, dy: float) -> Shape:
    changes: dict[str, Any] = {}
    for f in fields(s):
        value = getattr(s, f.name)
        if isinstance(value, float):
            shift = dx if f.name in ("x", "x1", "x2", "cx") else dy if f.name in ("y", "y1", "y2", "cy") else 0.0
            changes[f.name] = round(value + shift, 6)
        elif f.name == "points":
            changes[f.name] = tuple((round(x + dx, 6), round(y + dy, 6)) for x, y in value)
    return replace(s, **changes)
