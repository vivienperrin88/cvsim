"""Entanglement witnesses from variances of quadrature combinations (van Loock–Furusawa type).

**Bound.** Let ``o₁ = a·r`` and ``o₂ = b·r`` be real linear combinations of the quadratures
``r = (q, p)`` (xxpp), and split the modes into parties ``P``. For a state that is a product over
the parties, or a mixture of such products::

    Var(o₁) + Var(o₂)  >=  Σ_P |a_Pᵀ Ω b_P|

where ``a_P`` keeps the coefficients of the modes of ``P`` and ``Ω = [[0, I], [−I, 0]]``. A value of
``Var(o₁) + Var(o₂)`` below the bound proves that the state is not separable over that partition.

*Derivation (in qassian's units, ħ = 1, [q, p] = i).* For a product state the parts on different
parties are uncorrelated, so each variance is a sum over parties. For each party,
``Var(a_P·r) + Var(b_P·r) >= 2 √(Var Var) >= |⟨[a_P·r, b_P·r]⟩|`` by the arithmetic–geometric mean
and Robertson's relation, and ``[a_P·r, b_P·r] = i a_Pᵀ Ω b_P``. The variance is concave over
mixtures and the bound is the same number for every product in the mixture, so it holds for
mixtures as well.

*Source.* P. van Loock and A. Furusawa, Phys. Rev. A 67, 052315 (2003), arXiv:quant-ph/0212052,
Eqs. (17)–(21), for ``o₁ = Σ h_k q_k`` and ``o₂ = Σ g_k p_k``. They use ``[q, p] = i/2`` and write the
bound ``(Σ_P |Σ_{k∈P} h_k g_k|)/2``; in qassian's units it is ``Σ_P |Σ_{k∈P} h_k g_k|``, which the
formula above gives for those operators (tested). The form for general combinations is derived
here.

**Graph states.** For the nullifiers ``δ_j = p_j − Σ_k A_jk q_k`` of two neighbours ``j`` and ``k``
on opposite sides of a cut, the bound is ``2 |A_jk|`` whatever their other neighbours are, while a
canonical cluster state squeezed by ``r`` gives ``Var δ_j + Var δ_k = e^{−2r}``. The state is fully
inseparable when every bipartition is violated by some pair. A witness is sufficient only: a state
that violates no bound may still be entangled.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from ..core import conventions as cv
from ..errors import InputError, ShapeError
from ..gaussian import GaussianState
from .graph_states import GraphLike, nullifiers, real_adjacency

__all__ = ["bipartition_witnesses", "fully_inseparable", "separability_bound", "witness"]


def _coefficients(o: npt.ArrayLike, num_modes: int, name: str) -> np.ndarray:
    c = np.asarray(o, dtype=float)
    if c.shape != (2 * num_modes,):
        raise ShapeError(f"{name} needs one coefficient per quadrature ({2 * num_modes}), got shape {c.shape}")
    if not np.all(np.isfinite(c)):
        raise InputError(f"{name} has non-finite coefficients")
    return c


def _partition(parties: Sequence[Sequence[int]], num_modes: int) -> list[list[int]]:
    groups = [[int(m) for m in party] for party in parties]
    flat = sorted(m for group in groups for m in group)
    if len(groups) < 2 or any(not group for group in groups) or flat != list(range(num_modes)):
        raise InputError(
            f"parties must split the modes 0..{num_modes - 1} into at least two non-empty disjoint groups, "
            f"got {parties!r}"
        )
    return groups


def separability_bound(o1: npt.ArrayLike, o2: npt.ArrayLike, parties: Sequence[Sequence[int]]) -> float:
    """``Σ_P |a_Pᵀ Ω b_P|``: the smallest ``Var(o₁) + Var(o₂)`` of a state separable over ``parties``.

    Parameters
    ----------
    o1, o2
        Coefficients ``a``, ``b`` of the two combinations on ``(q₁…q_M, p₁…p_M)``.
    parties
        A partition of the modes ``0..M−1`` into at least two groups.

    Raises
    ------
    InputError
        ``parties`` is not a partition of the modes, or a coefficient is not finite.
    """
    num_modes = np.asarray(o1).shape[0] // 2
    a, b = _coefficients(o1, num_modes, "o1"), _coefficients(o2, num_modes, "o2")
    Om = cv.omega(num_modes)
    bound = 0.0
    for party in _partition(parties, num_modes):
        mask = np.zeros(2 * num_modes)
        mask[cv.mode_indices(party, num_modes)] = 1.0
        bound += abs(float((a * mask) @ Om @ (b * mask)))
    return bound


def witness(state: GaussianState, o1: npt.ArrayLike, o2: npt.ArrayLike, parties: Sequence[Sequence[int]]) -> float:
    """``Var(o₁) + Var(o₂) − separability_bound``: negative proves the state is not separable over ``parties``.

    Parameters
    ----------
    state
        Any Gaussian state (pure or mixed).
    o1, o2
        Coefficients of the two combinations on ``(q₁…q_M, p₁…p_M)``.
    parties
        A partition of the modes into at least two groups.
    """
    M = state.num_modes
    a, b = _coefficients(o1, M, "o1"), _coefficients(o2, M, "o2")
    return float(a @ state.cov @ a + b @ state.cov @ b) - separability_bound(a, b, parties)


def bipartition_witnesses(state: GaussianState, A: GraphLike) -> dict[tuple[int, ...], float]:
    """For each bipartition, the most negative witness built from two nullifiers of neighbours across it.

    Parameters
    ----------
    state
        Gaussian state on as many modes as ``A`` has nodes.
    A
        Real adjacency matrix of the target cluster state.

    Returns
    -------
    dict
        Keyed by the side that contains node 0 (all ``2^{N−1} − 1`` bipartitions, so keep ``N``
        small); ``inf`` when no edge crosses the cut.

    Raises
    ------
    ShapeError
        ``state`` and ``A`` have different sizes.
    """
    A_ = real_adjacency(A)
    N = A_.shape[0]
    if state.num_modes != N:
        raise ShapeError(f"state has {state.num_modes} modes, the graph {N} nodes")
    K = nullifiers(A_)
    result: dict[tuple[int, ...], float] = {}
    for size in range(1, N):
        for side in itertools.combinations(range(N), size):
            if 0 not in side:
                continue
            other = [m for m in range(N) if m not in side]
            values = [witness(state, K[j], K[k], [list(side), other]) for j in side for k in other if A_[j, k] != 0]
            result[side] = min(values, default=np.inf)
    return result


def fully_inseparable(state: GaussianState, A: GraphLike) -> bool:
    """Whether the nullifier witnesses of :func:`bipartition_witnesses` are violated for every bipartition.

    ``True`` proves full inseparability; ``False`` proves nothing.

    Parameters
    ----------
    state
        Gaussian state on as many modes as ``A`` has nodes.
    A
        Real adjacency matrix of the target cluster state.
    """
    return all(value < 0.0 for value in bipartition_witnesses(state, A).values())
