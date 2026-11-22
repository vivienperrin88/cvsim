"""Graph states with finite squeezing, their nullifiers and their Gaussian graph ``Z`` (roadmap S14).

Conventions are those of ``CONVENTIONS.md`` (ħ = 1, vacuum covariance ``I/2``, xxpp), which are also
those of Menicucci, Flammia and van Loock, Phys. Rev. A 83, 042335 (2011) [MFvL]; equation numbers
below are theirs. Each relation is derived in the guide book (chapter "Graph states") and tested in
``tests/test_graphs.py`` against the Fock-space oracle and against states built gate by gate.

**Gaussian graph.** A zero-mean Gaussian pure state on ``N`` modes is the wave function
``ψ_Z(q) ∝ exp(i/2 qᵀ Z q)`` with ``Z = V + iU`` complex symmetric and ``U`` positive definite
[MFvL Eq. 2.21]. It satisfies the nullifier relation ``(p − Z q) ψ_Z = 0`` [Eq. 2.35] and has the
covariance matrix [Eq. 2.19]::

    Σ = ½ [[U⁻¹, U⁻¹V], [VU⁻¹, U + VU⁻¹V]]

Conversely ``Z = ⟨q qᵀ⟩⁻¹ ⟨q pᵀ⟩ = Σ_qq⁻¹ (Σ_qp + i/2 I)`` [Eq. 2.27].

**Canonical cluster state.** ``N`` modes squeezed in ``p`` by ``r_j`` (``Var p_j = e^{−2r_j}/2``, the
gate ``S(r_j, π)``) followed by ``CZ(A) = exp(i/2 qᵀ A q)`` have ``Z = A + i diag(e^{−2r_j})``
[Eq. 2.29]. The nullifiers ``p − A q`` are then uncorrelated, each of variance ``e^{−2r_j}/2``; in
general ``cov(p − Re(Z) q) = Im(Z)/2`` [Eq. 2.41], and ``½ tr Im Z`` is the total nullifier variance,
the approximation error of ``Z`` as a cluster state of graph ``Re Z`` [Eq. 2.42].

**Squeezers and one interferometer.** ``N`` modes equally squeezed in ``p`` (``ε = e^{−2r}``)
followed by the passive interferometer ``L = (I + iA)(I + A²)^{−1/2} O = exp(i arctan A) O``, with
``O`` any real orthogonal matrix, have ``Z = (A + iε I)(I − iε A)⁻¹``, independent of ``O`` (derived
here from the transformation law [Eq. 2.24]; the construction is that of van Loock, Weedbrook and
Gu, Phys. Rev. A 76, 032321, 2007, cited from the bibliography of [MFvL]). ``Z → A`` as ``r → ∞``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from ..core import linalg as la
from ..core._types import ComplexArray, FloatArray
from ..core.conventions import ATOL
from ..errors import InputError, PhysicalityError, ShapeError
from ..gaussian import GaussianState, ops
from .graphs import Graph

__all__ = [
    "approximation_error",
    "canonical_graph",
    "canonical_graph_state",
    "cluster_interferometer",
    "covariance",
    "gaussian_graph",
    "graph_state",
    "interferometer_graph",
    "interferometer_graph_state",
    "nullifier_covariance",
    "nullifiers",
]

GraphLike = Graph | npt.ArrayLike


# ------------------------------------------------------------------------------- inputs
def real_adjacency(A: GraphLike) -> FloatArray:
    """The real adjacency matrix of a cluster-state graph, from a :class:`Graph` or an array.

    Raises
    ------
    InputError
        A weight is complex (a Gaussian graph is not a cluster-state graph).
    """
    g = A if isinstance(A, Graph) else Graph(A)
    if not g.is_real:
        raise InputError("a cluster-state graph needs real weights; complex weights describe a Gaussian graph Z")
    return np.asarray(g.adjacency, dtype=float)


def complex_adjacency(Z: GraphLike) -> ComplexArray:
    """The matrix ``Z`` of a Gaussian graph, checking that ``Im Z`` is positive definite.

    Raises
    ------
    PhysicalityError
        ``Im Z`` is not positive definite: no normalisable state has this graph (a real graph is the
        ideal, infinitely squeezed limit of a cluster state).
    """
    g = Z if isinstance(Z, Graph) else Graph(Z)
    Zm = np.asarray(g.adjacency, dtype=complex)
    smallest = float(la.eigvalsh(Zm.imag)[0])
    if smallest <= 0.0:
        raise PhysicalityError(
            f"a Gaussian graph needs Im Z positive definite, smallest eigenvalue {smallest:.3e}; "
            "a real graph is an ideal cluster state, the limit of infinite squeezing"
        )
    return Zm


def _squeezing(r: float | Sequence[float], n: int) -> FloatArray:
    rs = np.broadcast_to(np.asarray(r, dtype=float), (n,)) if np.ndim(r) == 0 else np.asarray(r, dtype=float)
    if rs.shape != (n,):
        raise ShapeError(f"need one squeezing parameter or one per node ({n}), got shape {rs.shape}")
    if not np.all(np.isfinite(rs)):
        raise InputError("squeezing parameters must be finite")
    return np.asarray(rs, dtype=float)


# ------------------------------------------------------------------------------- Z <-> state
def covariance(Z: GraphLike) -> FloatArray:
    """Covariance matrix of the Gaussian pure state with graph ``Z`` [MFvL Eq. 2.19].

    Parameters
    ----------
    Z
        Gaussian graph: complex symmetric, ``Im Z`` positive definite.

    Returns
    -------
    ndarray
        ``Σ = ½ [[U⁻¹, U⁻¹V], [VU⁻¹, U + VU⁻¹V]]`` (xxpp), ``V = Re Z``, ``U = Im Z``.

    Raises
    ------
    PhysicalityError
        ``Im Z`` is not positive definite.
    """
    Zm = complex_adjacency(Z)
    V, U = Zm.real, Zm.imag
    U_inv = la.inv(U)
    cov = 0.5 * np.block([[U_inv, U_inv @ V], [V @ U_inv, U + V @ U_inv @ V]])
    return np.asarray((cov + cov.T) / 2, dtype=float)


def graph_state(Z: GraphLike) -> GaussianState:
    """The zero-mean Gaussian pure state ``ψ_Z(q) ∝ exp(i/2 qᵀ Z q)``.

    Parameters
    ----------
    Z
        Gaussian graph: complex symmetric, ``Im Z`` positive definite.
    """
    cov = covariance(Z)
    return GaussianState(np.zeros(cov.shape[0]), cov)


def gaussian_graph(state: GaussianState) -> Graph:
    """The Gaussian graph ``Z = ⟨q qᵀ⟩⁻¹ ⟨q pᵀ⟩`` of a pure state [MFvL Eq. 2.27]; the mean is ignored.

    Parameters
    ----------
    state
        A pure Gaussian state.

    Raises
    ------
    PhysicalityError
        ``state`` is mixed: only pure states have a graph.
    """
    if not state.is_pure():
        raise PhysicalityError(f"only pure states have a Gaussian graph, got purity {state.purity():.6f}")
    N = state.num_modes
    qq, qp = state.cov[:N, :N], state.cov[:N, N:]
    Z = la.solve(qq, qp + 0.5j * np.eye(N))  # <q pᵀ> = its symmetrised part + [q, pᵀ]/2 = Σ_qp + i/2 I
    return Graph((Z + Z.T) / 2)


# ------------------------------------------------------------------------------- canonical cluster states
def canonical_graph(A: GraphLike, r: float | Sequence[float]) -> Graph:
    """``Z = A + i diag(e^{−2 r_j})``: the graph of :func:`canonical_graph_state` [MFvL Eq. 2.29].

    Parameters
    ----------
    A
        Real adjacency matrix (CZ weights).
    r
        Squeezing parameter, one for all nodes or one per node.
    """
    A_ = real_adjacency(A)
    rs = _squeezing(r, A_.shape[0])
    return Graph(A_ + 1j * np.diag(np.exp(-2.0 * rs)))


def canonical_graph_state(A: GraphLike, r: float | Sequence[float]) -> GaussianState:
    """Modes squeezed in ``p`` by ``r_j`` (gate ``S(r_j, π)``), then ``CZ(A) = exp(i/2 qᵀ A q)``.

    Parameters
    ----------
    A
        Real adjacency matrix (CZ weights; a diagonal entry is a shear).
    r
        Squeezing parameter, one for all nodes or one per node.

    Returns
    -------
    GaussianState
        Zero mean; its nullifiers ``p − A q`` are uncorrelated with variances ``e^{−2r_j}/2``.
    """
    A_ = real_adjacency(A)
    rs = _squeezing(r, A_.shape[0])
    return ops.cz(GaussianState.squeezed(rs.tolist(), [np.pi] * rs.size), A_)


# ------------------------------------------------------------------------------- squeezers and one interferometer
def cluster_interferometer(A: GraphLike, O: npt.ArrayLike | None = None) -> ComplexArray:
    """``L = (I + iA)(I + A²)^{−1/2} O``, the interferometer that turns equal ``p``-squeezers into a cluster of graph A.

    Computed as ``W exp(i arctan Λ) Wᵀ O`` from ``A = W Λ Wᵀ``, since ``(1 + iλ)/√(1 + λ²) = e^{i arctan λ}``.

    Parameters
    ----------
    A
        Real adjacency matrix.
    O
        Real orthogonal matrix (default identity): the freedom left by equal squeezing.

    Raises
    ------
    InputError
        ``O`` is not real and orthogonal of the size of ``A``.
    """
    A_ = real_adjacency(A)
    n = A_.shape[0]
    lam, W = la.eigh(A_)
    L = (W * np.exp(1j * np.arctan(lam))) @ W.T
    O_ = np.eye(n) if O is None else np.asarray(O)
    if O_.shape != (n, n) or np.iscomplexobj(O_) or not np.allclose(O_ @ O_.T, np.eye(n), rtol=0, atol=ATOL):
        raise InputError(f"O must be a real orthogonal {n} x {n} matrix, got shape {O_.shape}")
    return np.asarray(L @ O_, dtype=complex)


def interferometer_graph(A: GraphLike, r: float) -> Graph:
    """``Z = (A + iε I)(I − iε A)⁻¹``, ``ε = e^{−2r}``: the graph of :func:`interferometer_graph_state`.

    Parameters
    ----------
    A
        Real adjacency matrix.
    r
        Squeezing parameter of every input mode.
    """
    A_ = real_adjacency(A)
    eps = float(np.exp(-2.0 * _squeezing(r, 1)[0]))
    eye = np.eye(A_.shape[0])
    # A and I − iεA commute, so the product is a solve.
    return Graph(la.solve(eye - 1j * eps * A_, A_ + 1j * eps * eye))


def interferometer_graph_state(A: GraphLike, r: float, O: npt.ArrayLike | None = None) -> GaussianState:
    """Modes equally squeezed in ``p`` by ``r``, then the interferometer :func:`cluster_interferometer`.

    Parameters
    ----------
    A
        Real adjacency matrix.
    r
        Squeezing parameter of every input mode.
    O
        Real orthogonal matrix (default identity); the state does not depend on it.
    """
    L = cluster_interferometer(A, O)
    n = L.shape[0]
    r_ = float(_squeezing(r, 1)[0])
    return ops.interferometer(GaussianState.squeezed([r_] * n, [np.pi] * n), L)


# ------------------------------------------------------------------------------- nullifiers
def nullifiers(A: GraphLike) -> FloatArray:
    """Rows of the nullifiers ``p_j − Σ_k A_jk q_k`` as linear forms on ``(q, p)``: the matrix ``[−A | I]``.

    Parameters
    ----------
    A
        Real adjacency matrix of the ideal cluster state.
    """
    A_ = real_adjacency(A)
    return np.hstack([-A_, np.eye(A_.shape[0])])


def nullifier_covariance(state: GaussianState, A: GraphLike) -> FloatArray:
    """Covariance matrix ``K Σ Kᵀ`` of the nullifiers ``p − A q`` (``K`` from :func:`nullifiers`) in ``state``.

    Parameters
    ----------
    state
        Any Gaussian state on as many modes as ``A`` has nodes (mixed states included).
    A
        Real adjacency matrix of the ideal cluster state.

    Raises
    ------
    ShapeError
        ``state`` and ``A`` have different sizes.
    """
    K = nullifiers(A)
    if 2 * state.num_modes != K.shape[1]:
        raise ShapeError(f"state has {state.num_modes} modes, the graph {K.shape[0]} nodes")
    C = K @ state.cov @ K.T
    return np.asarray((C + C.T) / 2, dtype=float)


def approximation_error(Z: GraphLike) -> float:
    """``½ tr Im Z``: the total nullifier variance of ``Z`` as an approximation of the cluster state ``Re Z``.

    Parameters
    ----------
    Z
        Gaussian graph.
    """
    return float(0.5 * np.trace(complex_adjacency(Z).imag))
