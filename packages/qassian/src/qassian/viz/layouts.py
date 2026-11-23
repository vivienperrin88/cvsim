"""Node positions for the graph view: deterministic layouts, no dependency.

Each function returns an ``N x 2`` array of ``(x, y)`` positions in units, ``y`` pointing down. The
``grid``, ``circle`` and ``line`` layouts match the numbering of the generators of
:mod:`qassian.mbqc.graphs`. :func:`spectral` places any graph by the eigenvectors of its Laplacian
(Hall 1970; Koren 2005, cited from memory), with the signs fixed so that the result does not depend
on LAPACK's choices; it falls back to :func:`circle` when the layout is not unique (a disconnected graph, or a third
eigenvalue equal to the fourth, as for a complete graph) or when two nodes would come too close.
"""

from __future__ import annotations

import math

import numpy as np

from ..core import _checks
from ..core import linalg as la
from ..core._types import FloatArray
from ..mbqc import Graph

__all__ = ["SPACING", "circle", "grid", "line", "spectral"]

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
