"""Ready-made patterns: the one-edge wire, a chain of wires, and the CZ gadget (roadmap S15).

Each is written with its corrections right after the measurement it depends on (a runnable pattern
that is not in standard form; :meth:`Pattern.standardize` gives the standard form). In the ideal
limit ``r → ∞`` each implements a Gaussian unitary on its inputs, which every function states with
its convention; the error of finite squeezing falls as ``e^{−2r}`` (tested in ``tests/test_patterns.py``).

* **Wire** (input 0, output 1): ``N1(r) E0,1(w) M0(α, β) X1(−m0/w)`` implements
  ``S(ln w) F U(α, β)``, with ``U(α, β) = e^{iαq} e^{iβq²}`` (first ``P(2β)``, then ``p → p + α``),
  ``F = R(π/2)`` and ``S(ln w)`` the squeezer ``q → q/w``. This is the teleportation of
  Gu et al., Phys. Rev. A 79, 062318 (2009), in qassian's conventions; qlustrix's documentation writes it
  ``X(m/w) S(1/w) F`` before the correction, its ``S(η)`` stretching ``q`` by ``η``.
* **Chain**: ``n`` wires in a row, node ``k`` feeding node ``k + 1``; implements the product of the
  ``n`` single-step unitaries, the first step applied first.
* **CZ gadget** (inputs 0 and 1, outputs 2 and 3): each input teleported by a wire, the two outputs
  joined by ``E2,3(g)``. Because an ``X`` before the edge becomes ``X`` and ``Z`` after it, the
  corrections are ``X2(−m0/w) Z3(−g m0/w)`` and ``X3(−m1/w) Z2(−g m1/w)``; it implements
  ``CZ(g) (S(ln w) F ⊗ S(ln w) F)``.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..core import _checks
from ..errors import InputError
from .patterns import E, M, N, Pattern, X, Z, outcome

__all__ = ["chain", "cz_gadget", "wire"]


def _weight(w: float) -> float:
    value = _checks.finite("w", w)
    if value == 0.0:
        raise InputError("the edge weight w must be non-zero: the correction divides by it")
    return value


def wire(r: float, w: float = 1.0, alpha: float = 0.0, beta: float = 0.0) -> Pattern:
    """The one-edge wire: input node 0, output node 1, ``S(ln w) F U(α, β)`` in the ideal limit.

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
    """Two wires joined at their outputs: inputs 0 and 1, outputs 2 and 3, ``CZ(g) (S(ln w) F)^{⊗2}``.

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
