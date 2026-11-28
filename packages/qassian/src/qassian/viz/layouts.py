"""Node positions for the graph view: deterministic layouts, no dependency.

Each function returns an ``N x 2`` array of ``(x, y)`` positions in units, ``y`` pointing down. The
``grid``, ``circle`` and ``line`` layouts match the numbering of the generators of
:mod:`qassian.mbqc.graphs`. :func:`spectral` places any graph by the eigenvectors of its Laplacian
(Hall 1970; Koren 2005, cited from memory), with the signs fixed so that the result does not depend
on LAPACK's choices; it falls back to :func:`circle` when the layout is not unique (a disconnected graph, or a third
eigenvalue equal to the fourth, as for a complete graph) or when two nodes would come too close.
:func:`layered` places nodes in columns by their distance from given roots (the default for patterns);
:func:`columns` places given groups of nodes in columns (the layers of a flow).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence

import numpy as np

from ..core import _checks
from ..core import linalg as la
from ..core._types import FloatArray
from ..errors import InputError
from ..mbqc import Graph

__all__ = ["SPACING", "circle", "columns", "grid", "layered", "line", "spectral"]

SPACING = 1.4  # distance between neighbouring nodes of the regular layouts, in units


def line(num_nodes: int) -> FloatArray:
    """Nodes ``0 … N−1`` from left to right.

    Parameters
    ----------
    num_nodes
        ``N >= 1``.
    """
    n = _checks.integer("num_nodes", num_nodes, 1)
    return np.column_stack([SPACING * np.arange(n), np.zeros(n)])


def grid(rows: int, cols: int) -> FloatArray:
    """A ``rows x cols`` lattice numbered row by row, as :func:`qassian.mbqc.graphs.grid`.

    Parameters
    ----------
    rows, cols
        Lattice size, each ``>= 1``.
    """
    nr, nc = _checks.integer("rows", rows, 1), _checks.integer("cols", cols, 1)
    i, j = np.divmod(np.arange(nr * nc), nc)
    return np.column_stack([SPACING * j, SPACING * i]).astype(float)


def circle(num_nodes: int) -> FloatArray:
    """Nodes on a circle, node 0 at the top, then clockwise; neighbours ``SPACING`` apart.

    Parameters
    ----------
    num_nodes
        ``N >= 1``.
    """
    n = _checks.integer("num_nodes", num_nodes, 1)
    if n == 1:
        return np.zeros((1, 2))
    radius = SPACING / (2 * math.sin(math.pi / n))
    t = 2 * math.pi * np.arange(n) / n
    return np.column_stack([radius * np.sin(t), -radius * np.cos(t)])


def spectral(graph: Graph) -> FloatArray:
    """Positions from the second and third eigenvectors of the Laplacian ``D − |A|`` (self-loops ignored).

    The eigenvectors are scaled so that the closest pair of nodes is ``SPACING`` apart; each is
    given the sign that makes its largest component positive.

    Parameters
    ----------
    graph
        Any graph (the magnitudes of complex weights are used).
    """
    n = graph.num_nodes
    if n <= 2:
        return line(n)
    W = np.abs(np.asarray(graph.adjacency))
    np.fill_diagonal(W, 0.0)
    values, vectors = la.eigh(np.diag(W.sum(axis=1)) - W)
    tol = 1e-9 * max(1.0, float(values[-1]))
    disconnected = values[1] < tol
    ambiguous = n > 3 and values[3] - values[2] < tol  # the plane of eigenvectors 2 and 3 is not unique
    if disconnected or ambiguous:
        return circle(n)
    xy = np.asarray(vectors[:, 1:3], dtype=float)
    for k in range(2):
        if xy[np.argmax(np.abs(xy[:, k])), k] < 0:
            xy[:, k] = -xy[:, k]
    gaps = [math.dist(xy[a], xy[b]) for a in range(n) for b in range(a + 1, n)]
    spread = float(np.ptp(xy, axis=0).max())
    if min(gaps) < 0.15 * spread / math.sqrt(n):
        return circle(n)
    return xy * (SPACING / min(gaps))


def layered(graph: Graph, roots: Sequence[int]) -> FloatArray:
    """Columns by distance from ``roots``, left to right; within a column, by the row of the parent.

    Column ``c`` holds the nodes at graph distance ``c`` from the nearest root (a breadth-first
    search). A node keeps the row of its first parent when that row is free in its column, and
    otherwise takes the next free row below; roots take rows ``0, 1, …`` in the order given. Nodes
    that no root reaches start new searches, from the lowest-numbered one. For a pattern the roots
    are its inputs: a wire, a chain or a gadget reads from inputs (left) to outputs (right).

    Parameters
    ----------
    graph
        Any graph (edges of any weight count).
    roots
        Nodes of column 0, in row order.

    Raises
    ------
    InputError
        A root is not a node of the graph, or is repeated.
    """
    n = graph.num_nodes
    order = [_checks.integer("root", r, 0) for r in roots]
    if len(set(order)) != len(order) or any(r >= n for r in order):
        raise InputError(f"roots must be distinct nodes among 0 … {n - 1}, got {list(roots)}")
    column: dict[int, int] = {}
    row: dict[int, int] = {}
    used: dict[int, set[int]] = {}

    def place(node: int, col: int, wanted_row: int) -> None:
        column[node] = col
        row[node] = _free_row(used.setdefault(col, set()), wanted_row)

    for k, r in enumerate(order):
        place(r, 0, k)
    queue = deque(order)
    while len(column) < n:
        if not queue:  # a part of the graph no root reaches: start again from its first node
            start = min(j for j in range(n) if j not in column)
            place(start, 0, 0)
            queue.append(start)
        j = queue.popleft()
        for k in sorted(graph.neighbours(j)):
            if k not in column:
                place(k, column[j] + 1, row[j])
                queue.append(k)
    return np.array([[SPACING * column[j], SPACING * row[j]] for j in range(n)], dtype=float)


def columns(groups: Sequence[Sequence[int]], nodes: Sequence[int], gap: float = SPACING) -> FloatArray:
    """One column per group, ``gap`` apart, left to right; within a column, nodes ``SPACING`` apart from the top.

    Parameters
    ----------
    groups
        Groups of node labels that together hold every label of ``nodes`` once, each in order.
    nodes
        The labels, in the order of the rows of the result.
    gap
        Distance between columns, in units.

    Raises
    ------
    InputError
        The groups do not hold every label of ``nodes`` exactly once.
    """
    place = {int(n): (c, r) for c, group in enumerate(groups) for r, n in enumerate(group)}
    labels = [int(n) for n in nodes]
    if sorted(place) != sorted(labels) or sum(len(g) for g in groups) != len(labels):
        raise InputError(f"groups must hold the nodes {labels} once each, got {[list(g) for g in groups]}")
    return np.array([[gap * place[n][0], SPACING * place[n][1]] for n in labels], dtype=float)


def _free_row(taken: set[int], wanted: int) -> int:
    """The first row from ``wanted`` down that is free, marked as taken."""
    r = wanted
    while r in taken:
        r += 1
    taken.add(r)
    return r
