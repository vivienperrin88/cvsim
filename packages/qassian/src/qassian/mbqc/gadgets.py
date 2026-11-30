"""Ready-made patterns: the one-edge wire, a chain of wires, the CZ gadget (S15) and any single-mode gate (S17).

Each is written with its corrections right after the measurement it depends on (a runnable pattern
that is not in standard form; :meth:`Pattern.standardize` gives the standard form). In the ideal
limit ``r → ∞`` each implements a Gaussian unitary on its inputs, given by the matching ``*_map``
function as ``x → S x + d`` (xxpp order of the inputs, then of the outputs); the error of finite
squeezing falls as ``e^{−2r}`` (tested in ``tests/test_patterns.py``).
:func:`fidelity_to_ideal` compares an output state with the ideal one.

* **Wire** (input 0, output 1): ``N1(r) E0,1(w) M0(α, β) X1(−m0/w)`` implements
  ``D(w) F U(α, β)``, with ``U(α, β) = e^{iαq} e^{iβq²}`` (first ``P(2β)``, then ``p → p + α``),
  ``F = R(π/2)`` and ``D(w)`` the scaling ``q → q/w``, ``p → w p`` (the squeezer ``S(ln w)`` when
  ``w > 0``). This is the teleportation of Gu et al., Phys. Rev. A 79, 062318 (2009), in qassian's
  conventions; qlustrix's documentation writes it ``X(m/w) S(1/w) F`` before the correction, its
  ``S(η)`` stretching ``q`` by ``η``.
* **Chain**: ``n`` wires in a row, node ``k`` feeding node ``k + 1``; implements the product of the
  ``n`` single-step unitaries, the first step applied first.
* **CZ gadget** (inputs 0 and 1, outputs 2 and 3): each input teleported by a wire, the two outputs
  joined by ``E2,3(g)``. Because an ``X`` before the edge becomes ``X`` and ``Z`` after it, the
  corrections are ``X2(−m0/w) Z3(−g m0/w)`` and ``X3(−m1/w) Z2(−g m1/w)``; it implements
  ``CZ(g) (D(w) F ⊗ D(w) F)``.
* **Single-mode gate** (input 0, output ``n``): any single-mode Gaussian unitary ``x → S x + d`` in a
  few wire steps; the displacement ``d`` is applied by ``X`` and ``Z`` shifts on the output.

  *Weighted steps* (default, :func:`weighted_steps`). A step of weight ``w`` measured with ``β = s/2``
  maps ``x → D(w) F P(s) x = [[−s/w, −1/w], [w, 0]] x``. One step makes every ``S`` with ``d = 0``
  (``w = c``, ``s = −a c``): ``F`` itself, ``F⁻¹``. Two steps make every ``S`` with ``d ≠ 0``: the product
  ``D(w₂) F P(s₂) D(w₁) F P(s₁)`` is ``[[s₁s₂/(w₁w₂) − w₁/w₂, s₂/(w₁w₂)], [−s₁w₂/w₁, −w₂/w₁]]``, so
  ``w₂ = −d w₁``, ``s₁ = c/d``, ``s₂ = b w₁ w₂``, and the upper-left entry then follows from
  ``ad − bc = 1``. ``w₁`` is free; ``w₁ = |d|^{−1/2}`` balances the two weights. When ``|d| < |c|`` a
  first step ``F`` (``w = 1``, ``s = 0``) is taken out and the other two make ``S F⁻¹``, whose ``d`` is the
  old ``c``: weights and shears stay of the order of the entries of ``S``.

  *Unit-weight steps* (:func:`shear_steps`), for devices whose edges all have weight 1. A step with
  ``β = s/2`` maps ``x → F P(s) x``, and since ``F⁴ = 1``,
  ``F P(s₄) F P(s₃) F P(s₂) F P(s₁) = U(−s₄) L(s₃) U(−s₂) L(s₁)`` with the shears ``L(s) = P(s)``
  (``p → p + s q``) and ``U(x) = [[1, x], [0, 1]]`` (``q → q + x p``), because
  ``F L(s) F⁻¹ = U(−s)`` and ``F² = −1`` commutes with everything. A matrix
  ``[[a, b], [c, d]]`` with ``c ≠ 0`` is ``U((a − 1)/c) L(c) U((d − 1)/c)``, so ``s₁ = 0`` and three
  steps carry it; when ``c = 0`` the first step takes ``s₁ = 1`` and the rest ``S L(−1)``, whose
  ``c`` is ``−d ≠ 0``. Four steps suffice for every ``S`` (Ukai et al., Phys. Rev. A 81, 032315,
  2010, cited from memory; the decomposition here is derived and tested independently).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from ..core import _checks
from ..core import conventions as cv
from ..core._types import FloatArray
from ..errors import InputError
from ..gaussian import GaussianState
from .patterns import E, M, N, Pattern, X, Z, outcome

__all__ = [
    "chain",
    "chain_map",
    "cz_gadget",
    "cz_map",
    "fidelity_to_ideal",
    "shear_steps",
    "single_mode",
    "single_mode_steps",
    "weighted_steps",
    "wire",
    "wire_map",
]


def _weight(w: float) -> float:
    value = _checks.finite("w", w)
    if value == 0.0:
        raise InputError("the edge weight w must be non-zero: the correction divides by it")
    return value


def wire(r: float, w: float = 1.0, alpha: float = 0.0, beta: float = 0.0) -> Pattern:
    """The one-edge wire: input node 0, output node 1, ``D(w) F U(α, β)`` in the ideal limit.

    Parameters
    ----------
    r
        Squeezing of the ancilla node 1 (in ``p``).
    w
        Edge weight (non-zero).
    alpha, beta
        Parameters of the measurement of node 0.
    """
    w_ = _weight(w)
    return Pattern([N(1, r), E(0, 1, w_), M(0, alpha, beta), X(1, -outcome(0) / w_)], inputs=[0])


def chain(r: float, steps: Sequence[tuple[float, float]], w: float = 1.0) -> Pattern:
    """``len(steps)`` wires in a row: input node 0, output node ``len(steps)``.

    Parameters
    ----------
    r
        Squeezing of every ancilla.
    steps
        ``(α, β)`` of the measurement of node ``k``, for ``k = 0, 1, …``.
    w
        Weight of every edge (non-zero).

    Raises
    ------
    InputError
        ``steps`` is empty.
    """
    if not steps:
        raise InputError("a chain needs at least one step")
    w_ = _weight(w)
    commands: list[N | E | M | X | Z] = []
    for k, (alpha, beta) in enumerate(steps):
        commands += [N(k + 1, r), E(k, k + 1, w_), M(k, alpha, beta), X(k + 1, -outcome(k) / w_)]
    return Pattern(commands, inputs=[0])


def cz_gadget(r: float, g: float, w: float = 1.0) -> Pattern:
    """Two wires joined at their outputs: inputs 0 and 1, outputs 2 and 3, ``CZ(g) (D(w) F)^{⊗2}``.

    Parameters
    ----------
    r
        Squeezing of the ancillas 2 and 3.
    g
        Weight of the edge between the outputs: the strength of the logical CZ.
    w
        Weight of the two wire edges (non-zero).
    """
    w_ = _weight(w)
    g_ = _checks.finite("g", g)
    a, b = outcome(0) / w_, outcome(1) / w_
    return Pattern(
        [
            N(2, r), N(3, r), E(0, 2, w_), E(1, 3, w_), E(2, 3, g_), M(0), M(1),
            X(2, -a), Z(3, -g_ * a), X(3, -b), Z(2, -g_ * b),
        ],
        inputs=[0, 1],
    )  # fmt: skip


def _single_mode_symplectic(S: npt.ArrayLike) -> FloatArray:
    S_ = np.asarray(S, dtype=float)
    if S_.shape != (2, 2) or abs(S_[0, 0] * S_[1, 1] - S_[0, 1] * S_[1, 0] - 1) > cv.ATOL:
        raise InputError(f"a single-mode symplectic matrix is 2 x 2 with determinant 1, got {S_.tolist()}")
    return S_


def shear_steps(S: npt.ArrayLike) -> tuple[float, float, float, float]:
    """The shears ``(s₁, s₂, s₃, s₄)`` with ``S = F P(s₄) F P(s₃) F P(s₂) F P(s₁)`` (module docstring).

    Parameters
    ----------
    S
        A ``2 x 2`` symplectic matrix (determinant 1).

    Raises
    ------
    InputError
        ``S`` is not ``2 x 2`` with determinant 1.
    """
    S_ = _single_mode_symplectic(S)
    first = 0.0
    if abs(S_[1, 0]) < 1e-8:  # c = 0: take the first step L(1) out, leaving c = -d
        first = 1.0
        S_ = S_ @ cv.shear(-first)
    (a, _), (c, d) = S_
    return first, -(d - 1) / c, c, -(a - 1) / c


def weighted_steps(S: npt.ArrayLike) -> tuple[tuple[float, float], ...]:
    """The steps ``(w, s)``, first step first, of ``S = … D(w₂) F P(s₂) D(w₁) F P(s₁)``: one, two or three.

    Parameters
    ----------
    S
        A ``2 x 2`` symplectic matrix (determinant 1).

    Raises
    ------
    InputError
        ``S`` is not ``2 x 2`` with determinant 1.
    """
    S_ = _single_mode_symplectic(S)
    (a, b), (c, d) = S_
    if d == 0.0:
        return ((c, -a * c),)
    if abs(d) < abs(c):  # F first: the rest, S F⁻¹, has lower-right entry c
        return ((1.0, 0.0), *weighted_steps(S_ @ cv.fourier().T))
    w1 = 1.0 / math.sqrt(abs(d))
    w2 = -d * w1
    return ((w1, c / d), (w2, b * w1 * w2))


def single_mode_steps(S: npt.ArrayLike, unit_weights: bool = False) -> tuple[tuple[float, float], ...]:
    """The wire steps ``(w, s)`` of ``S``: :func:`weighted_steps`, or the four unit-weight :func:`shear_steps`.

    Parameters
    ----------
    S
        A ``2 x 2`` symplectic matrix.
    unit_weights
        Use only edges of weight 1 (four steps).
    """
    if unit_weights:
        return tuple((1.0, s) for s in shear_steps(S))
    return weighted_steps(S)


def single_mode(r: float, S: npt.ArrayLike, d: npt.ArrayLike = (0.0, 0.0), unit_weights: bool = False) -> Pattern:
    """Wire steps that implement ``x → S x + d`` on input node 0 as ``r → ∞``; the output is the last node.

    Parameters
    ----------
    r
        Squeezing of the ancillas.
    S
        ``2 x 2`` symplectic matrix.
    d
        Displacement ``(Δq, Δp)``, applied by shifts on the output.
    unit_weights
        Four unit-weight steps instead of one to three weighted ones (module docstring).
    """
    commands: list[N | E | M | X | Z] = []
    for k, (w, s) in enumerate(single_mode_steps(S, unit_weights)):
        commands += [N(k + 1, r), E(k, k + 1, w), M(k, 0.0, s / 2), X(k + 1, -outcome(k) / w)]
    last = len(commands) // 4
    dq, dp = (_checks.finite("d", v) for v in np.asarray(d, dtype=float))
    shifts = ([X(last, dq)] if dq else []) + ([Z(last, dp)] if dp else [])
    return Pattern([*commands, *shifts], inputs=[0])


# ----------------------------------------------------------------------------- ideal maps
def _teleport(w: float) -> FloatArray:
    """``D(w) F``: ``q → −p/w``, ``p → w q``."""
    return np.diag([1.0 / w, w]) @ cv.fourier()


def wire_map(w: float = 1.0, alpha: float = 0.0, beta: float = 0.0) -> tuple[FloatArray, FloatArray]:
    """``(S, d)`` of the ideal wire, ``x → S x + d``: ``D(w) F U(α, β)``.

    Parameters
    ----------
    w
        Edge weight (non-zero).
    alpha, beta
        Parameters of the measurement.
    """
    T = _teleport(_weight(w))
    return T @ cv.shear(2 * _checks.finite("beta", beta)), T @ np.array([0.0, _checks.finite("alpha", alpha)])


def chain_map(steps: Sequence[tuple[float, float]], w: float = 1.0) -> tuple[FloatArray, FloatArray]:
    """``(S, d)`` of the ideal chain: the product of the wire maps, the first step applied first.

    Parameters
    ----------
    steps
        ``(α, β)`` of each step.
    w
        Weight of every edge (non-zero).

    Raises
    ------
    InputError
        ``steps`` is empty.
    """
    if not steps:
        raise InputError("a chain needs at least one step")
    S, d = np.eye(2), np.zeros(2)
    for alpha, beta in steps:
        Sk, dk = wire_map(w, alpha, beta)
        S, d = Sk @ S, Sk @ d + dk
    return S, d


def cz_map(g: float, w: float = 1.0) -> tuple[FloatArray, FloatArray]:
    """``(S, d)`` of the ideal CZ gadget on its two inputs: ``CZ(g) (D(w) F ⊗ D(w) F)``, ``d = 0``.

    Parameters
    ----------
    g
        Weight of the edge between the outputs.
    w
        Weight of the two wire edges (non-zero).
    """
    g_ = _checks.finite("g", g)
    T = _teleport(_weight(w))
    both = cv.embed(T, [0], 2) @ cv.embed(T, [1], 2)
    return cv.cz([[0.0, g_], [g_, 0.0]]) @ both, np.zeros(4)


def fidelity_to_ideal(output: GaussianState, inputs: GaussianState, ideal: tuple[FloatArray, FloatArray]) -> float:
    """Fidelity of a pattern's ``output`` with the ideal map applied to its ``inputs``.

    Parameters
    ----------
    output
        State of the output nodes, in the order of :attr:`Pattern.outputs`.
    inputs
        State of the input nodes, in the order of :attr:`Pattern.inputs`.
    ideal
        ``(S, d)``, from :func:`wire_map`, :func:`chain_map` or :func:`cz_map`.

    Raises
    ------
    InputError
        ``S`` does not act on as many modes as ``inputs`` and ``output`` have.
    """
    S, d = (np.asarray(a, dtype=float) for a in ideal)
    if not inputs.num_modes == output.num_modes == S.shape[0] // 2:
        raise InputError(
            f"the ideal map acts on {S.shape[0] // 2} modes, but inputs have {inputs.num_modes}"
            f" and output {output.num_modes}"
        )
    target = GaussianState(S @ inputs.mean + d, S @ inputs.cov @ S.T)
    return output.fidelity(target)
