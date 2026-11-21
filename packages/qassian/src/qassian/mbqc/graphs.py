"""Weighted graphs, the resource of measurement-based computing (roadmap S14).

A graph on ``N`` nodes is its symmetric ``N x N`` adjacency matrix.

* **Real weights** ``A_jk`` are the strengths of the controlled-Z gates ``exp(i A_jk q_j q_k)`` that
  turn ``N`` momentum-squeezed modes into a CV cluster state (Menicucci et al., Phys. Rev. Lett. 97,
  110501, 2006). A diagonal entry ``A_jj`` is a self-loop: the shear ``exp(i A_jj q_j² / 2)``.
* **Complex weights** ``Z = V + iU`` (``U`` positive definite) describe any Gaussian pure state up to
  displacements, the "Gaussian graph" of Menicucci, Flammia and van Loock, Phys. Rev. A 83, 042335
  (2011), Sec. II D; see :mod:`qassian.mbqc.graph_states`.

The generators build the families used throughout the measurement-based literature, with every
edge of the same weight. Nodes are numbered from 0; a grid is numbered row by row.

Example
-------
>>> from qassian.mbqc import graphs
>>> g = graphs.line(3)
>>> g.edges
((0, 1, 1.0), (1, 2, 1.0))
>>> graphs.grid(2, 2).neighbours(0)
(1, 2)
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import numpy.typing as npt

from ..core import _checks
from ..core.conventions import ATOL
from ..errors import InputError, ShapeError

__all__ = ["Graph", "complete", "grid", "line", "ring", "star"]


class Graph:
    """An undirected graph with real or complex edge weights, stored as its adjacency matrix.

    Parameters
    ----------
    adjacency
        Symmetric ``N x N`` matrix of finite weights; a zero entry means no edge. Complex entries
        make a Gaussian graph ``Z`` (Menicucci et al. 2011).

    Raises
    ------
    ShapeError
        ``adjacency`` is not a square 2-D array with at least one node.
    InputError
        ``adjacency`` has non-finite entries or is not symmetric.
    """

    __slots__ = ("_adjacency",)
    _adjacency: np.ndarray

    def __init__(self, adjacency: npt.ArrayLike):
        A = np.atleast_2d(np.asarray(adjacency))
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
            raise ShapeError(f"adjacency must be a non-empty square matrix, got shape {A.shape}")
        if A.dtype.kind not in "biufc":
            raise InputError(f"adjacency must hold numbers, got dtype {A.dtype}")
        A = A.astype(complex) if np.iscomplexobj(A) and np.any(A.imag != 0) else np.real(A).astype(float)
        if not np.all(np.isfinite(A)):
            raise InputError("adjacency weights must be finite")
        asymmetry = float(np.abs(A - A.T).max())
        if asymmetry > ATOL * max(1.0, float(np.abs(A).max())):
            raise InputError(f"adjacency must be symmetric, max |A - Aᵀ| = {asymmetry:.2e}")
        A = (A + A.T) / 2
        A.setflags(write=False)
        self._adjacency = A

    @classmethod
    def from_edges(cls, num_nodes: int, edges: Iterable[Sequence[float]]) -> Graph:
        """The graph with the given edges, each ``(j, k)`` (weight 1) or ``(j, k, weight)``.

        ``j == k`` sets a self-loop. An edge given twice keeps its last weight.

        Parameters
        ----------
        num_nodes
            Number of nodes ``N >= 1``.
        edges
            Pairs or triples of node indices in ``[0, N)`` and a real or complex weight.

        Raises
        ------
        InputError
            A node index is out of range or an edge is not a pair or a triple.
        """
        n = _checks.integer("num_nodes", num_nodes, 1)
        A = np.zeros((n, n), dtype=complex)
        for edge in edges:
            if len(edge) not in (2, 3):
                raise InputError(f"an edge is (j, k) or (j, k, weight), got {tuple(edge)!r}")
            j, k = (_checks.integer("node", node, 0) for node in edge[:2])
            if j >= n or k >= n:
                raise InputError(f"edge {tuple(edge)!r} names a node outside [0, {n})")
            weight = complex(edge[2]) if len(edge) == 3 else 1.0
            A[j, k] = A[k, j] = weight
        return cls(A)

    @property
    def adjacency(self) -> np.ndarray:
        """The adjacency matrix (read-only; real unless some weight is complex)."""
        return self._adjacency

    @property
    def num_nodes(self) -> int:
        """Number of nodes."""
        return int(self._adjacency.shape[0])

    @property
    def is_real(self) -> bool:
        """Whether every weight is real (a cluster-state graph rather than a Gaussian graph)."""
        return not np.iscomplexobj(self._adjacency)

    @property
    def edges(self) -> tuple[tuple[int, int, complex | float], ...]:
        """Edges ``(j, k, weight)`` with ``j < k`` and a non-zero weight, in row order."""
        A = self._adjacency
        return tuple(
            (j, k, A[j, k].item()) for j in range(self.num_nodes) for k in range(j + 1, self.num_nodes) if A[j, k] != 0
        )

    def neighbours(self, node: int) -> tuple[int, ...]:
        """Nodes linked to ``node`` by a non-zero weight, itself excluded.

        Parameters
        ----------
        node
            Node index in ``[0, N)``.
        """
        j = node_index(node, self.num_nodes)
        return tuple(int(k) for k in np.flatnonzero(self._adjacency[j]) if k != j)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Graph) and np.array_equal(self._adjacency, other._adjacency)

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        kind = "real" if self.is_real else "complex"
        return f"Graph({self.num_nodes} nodes, {len(self.edges)} edges, {kind} weights)"


def node_index(node: int, num_nodes: int) -> int:
    """``node`` as an index in ``[0, num_nodes)``, or :class:`InputError` naming the range."""
    j = _checks.integer("node", node, 0)
    if j >= num_nodes:
        raise InputError(f"node must be in [0, {num_nodes}), got {node!r}")
    return j


# ------------------------------------------------------------------------------- generators
def _weight(weight: float) -> float:
    return _checks.finite("weight", weight)


def line(num_nodes: int, weight: float = 1.0) -> Graph:
    """The path ``0 - 1 - … - (N−1)``: the wire that carries one mode through single-mode gates.

    Parameters
    ----------
    num_nodes
        ``N >= 1``.
    weight
        Weight of every edge.
    """
    n, w = _checks.integer("num_nodes", num_nodes, 1), _weight(weight)
    return Graph.from_edges(n, [(j, j + 1, w) for j in range(n - 1)])


def ring(num_nodes: int, weight: float = 1.0) -> Graph:
    """The cycle ``0 - 1 - … - (N−1) - 0``.

    Parameters
    ----------
    num_nodes
        ``N >= 3``.
    weight
        Weight of every edge.
    """
    n, w = _checks.integer("num_nodes", num_nodes, 3), _weight(weight)
    return Graph.from_edges(n, [(j, (j + 1) % n, w) for j in range(n)])


def star(num_nodes: int, weight: float = 1.0) -> Graph:
    """Node 0 linked to every other node; the graph a CV GHZ state becomes after one Fourier transform.

    Parameters
    ----------
    num_nodes
        ``N >= 2``.
    weight
        Weight of every edge.
    """
    n, w = _checks.integer("num_nodes", num_nodes, 2), _weight(weight)
    return Graph.from_edges(n, [(0, k, w) for k in range(1, n)])


def complete(num_nodes: int, weight: float = 1.0) -> Graph:
    """Every pair of nodes linked.

    Parameters
    ----------
    num_nodes
        ``N >= 2``.
    weight
        Weight of every edge.
    """
    n, w = _checks.integer("num_nodes", num_nodes, 2), _weight(weight)
    return Graph.from_edges(n, [(j, k, w) for j in range(n) for k in range(j + 1, n)])


def grid(rows: int, cols: int, weight: float = 1.0) -> Graph:
    """The square lattice of ``rows x cols`` nodes, numbered row by row (node ``i·cols + j``).

    Parameters
    ----------
    rows, cols
        Lattice size, each ``>= 1``, with at least two nodes in total.
    weight
        Weight of every edge.
    """
    nr, nc, w = _checks.integer("rows", rows, 1), _checks.integer("cols", cols, 1), _weight(weight)
    if nr * nc < 2:
        raise InputError(f"a grid needs at least two nodes, got {nr} x {nc}")
    edges = [(i * nc + j, i * nc + j + 1, w) for i in range(nr) for j in range(nc - 1)]
    edges += [(i * nc + j, (i + 1) * nc + j, w) for i in range(nr - 1) for j in range(nc)]
    return Graph.from_edges(nr * nc, edges)
