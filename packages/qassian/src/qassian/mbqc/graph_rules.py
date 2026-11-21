"""Graph rules: Gaussian gates and homodyne measurements as transformations of a Gaussian graph ``Z``.

From Menicucci, Flammia and van Loock, Phys. Rev. A 83, 042335 (2011) [MFvL], in qassian's
conventions (the same as theirs except for the sign of the phase shift: their ``S_phase(θ)`` is
qassian's ``R(−θ)``; see ``CONVENTIONS.md``, "Sources and errata"). Displacements do not change
``Z``, so the rules hold for every outcome; the outcome only moves the mean.

* **Gate** with symplectic matrix ``S = [[A, B], [C, D]]`` (xxpp): ``Z' = (C + D Z)(A + B Z)⁻¹``
  [MFvL Eq. 2.24]. ``A + B Z`` is invertible whenever ``Im Z > 0`` [MFvL App. A].
* **Homodyne** of ``x_φ = cos φ q + sin φ p`` on node ``j``: the rotation ``R(−φ)`` on ``j`` (which
  makes ``x_φ`` the new ``q``), then deletion of row and column ``j`` [MFvL Sec. III D]. For
  ``φ = 0`` this is the deletion alone; for ``φ = π/2`` it is the Schur complement
  ``W − r rᵀ / t`` of the node's self-loop ``t`` (links ``r``, rest ``W``): the neighbours of the
  measured node become linked.

Every local rule of [MFvL Sec. III E] (shear, squeezing, phase shift, Fourier transform, CZ, beam
splitter) is a special case of the first rule; each is checked against its closed form in
``tests/test_graphs.py``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from ..core import _checks
from ..core import conventions as cv
from ..core import linalg as la
from ..errors import InputError, ShapeError
from .graph_states import GraphLike, complex_adjacency
from .graphs import Graph

__all__ = ["apply_gate", "homodyne"]


def _node(node: int, n: int) -> int:
    j = _checks.integer("node", node, 0)
    if j >= n:
        raise InputError(f"node must be in [0, {n}), got {node!r}")
    return j


def apply_gate(Z: GraphLike, S: npt.ArrayLike, nodes: Sequence[int] | None = None) -> Graph:
    """The Gaussian graph after the Gaussian unitary of symplectic matrix ``S`` [MFvL Eq. 2.24].

    Parameters
    ----------
    Z
        Gaussian graph (``Im Z`` positive definite).
    S
        Symplectic matrix (xxpp) acting on ``nodes``, in their order.
    nodes
        Nodes ``S`` acts on (all by default).

    Raises
    ------
    InputError
        ``S`` is not symplectic, or a node is out of range or repeated.
    ShapeError
        ``S`` does not match the number of nodes.
    """
    Zm = complex_adjacency(Z)
    n = Zm.shape[0]
    S_ = np.asarray(S, dtype=float)
    targets = list(range(n)) if nodes is None else [_node(j, n) for j in nodes]
    if len(set(targets)) != len(targets):
        raise InputError(f"nodes must be distinct, got {list(nodes or [])}")
    if S_.shape != (2 * len(targets), 2 * len(targets)):
        raise ShapeError(f"S must be {2 * len(targets)} x {2 * len(targets)} for {len(targets)} nodes, got {S_.shape}")
    if not cv.is_symplectic(S_, cv.ATOL * max(1.0, float(np.abs(S_).max())) ** 2):
        raise InputError("S is not symplectic")
    full = cv.embed(S_, targets, n)
    A, B, C, D = full[:n, :n], full[:n, n:], full[n:, :n], full[n:, n:]
    Zp = (C + D @ Zm) @ la.inv(A + B @ Zm)
    return Graph((Zp + Zp.T) / 2)


def homodyne(Z: GraphLike, node: int, phi: float = 0.0) -> Graph:
    """The Gaussian graph of the other nodes after a homodyne of ``x_φ = cos φ q + sin φ p`` on ``node``.

    Parameters
    ----------
    Z
        Gaussian graph on at least two nodes.
    node
        Measured node.
    phi
        Local-oscillator phase, as in :func:`qassian.gaussian.measure.homodyne`.

    Raises
    ------
    InputError
        ``node`` is out of range, ``phi`` is not finite, or the graph has a single node.
    """
    Zm = complex_adjacency(Z)
    n = Zm.shape[0]
    j = _node(node, n)
    if n < 2:
        raise InputError("a homodyne on the only node of a graph leaves no graph")
    angle = _checks.finite("phi", phi)
    rotated = apply_gate(Zm, cv.rotation(-angle), [j]).adjacency if angle != 0.0 else Zm
    keep = [k for k in range(n) if k != j]
    return Graph(rotated[np.ix_(keep, keep)])
