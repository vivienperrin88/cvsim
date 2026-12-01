"""Seeded samplers of the settings of measurement-based computations (roadmap S18).

A sampler draws the parameters of a trial: the measurement settings of a pattern's nodes, the
squeezing of its ancillas, or a random logical circuit. Each takes a ``numpy.random.Generator`` and
nothing else random, so that a trial is reproduced exactly from its seed; :func:`qassian.experiments.sweep`
gives every trial its own generator. The outcomes of measurements are sampled by the backends
(``backends.run(..., rng=...)``), not here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ..core import _checks
from ..core import conventions as cv
from ..errors import InputError
from ..ir import Op, op
from ..mbqc import Circuit

__all__ = ["measurement_settings", "random_circuit", "squeezings"]


def _interval(name: str, bounds: Sequence[float]) -> tuple[float, float]:
    lo, hi = (_checks.finite(name, v) for v in bounds)
    if not lo <= hi:
        raise InputError(f"{name} must be an interval (low, high) with low <= high, got {tuple(bounds)}")
    return lo, hi


def measurement_settings(
    rng: np.random.Generator,
    nodes: Sequence[int],
    alpha: Sequence[float] = (0.0, 0.0),
    beta: Sequence[float] = (-0.5, 0.5),
) -> dict[int, tuple[float, float]]:
    """``{node: (α, β)}`` with ``α`` and ``β`` uniform in the given intervals, node by node in the order given.

    The result is what :meth:`qassian.mbqc.CVFlow.to_pattern` takes as ``measurements``.

    Parameters
    ----------
    rng
        Generator.
    nodes
        Measured nodes.
    alpha, beta
        Intervals ``(low, high)`` of the two settings (a point interval fixes the setting).

    Raises
    ------
    InputError
        An interval is not finite or has ``low > high``.
    """
    a_lo, a_hi = _interval("alpha", alpha)
    b_lo, b_hi = _interval("beta", beta)
    return {int(n): (float(rng.uniform(a_lo, a_hi)), float(rng.uniform(b_lo, b_hi))) for n in nodes}


def squeezings(rng: np.random.Generator, nodes: Sequence[int], db: Sequence[float]) -> dict[int, float]:
    """``{node: r}`` with each squeezing uniform in decibels over ``db``, converted to ``r``.

    The result is what :meth:`qassian.mbqc.CVFlow.to_pattern` takes as ``r``.

    Parameters
    ----------
    rng
        Generator.
    nodes
        Prepared nodes.
    db
        Interval ``(low, high)`` of the squeezing in dB (``10 log₁₀ e^{2r}``), both ``>= 0``.

    Raises
    ------
    InputError
        The interval is not finite, is negative, or has ``low > high``.
    """
    lo, hi = _interval("db", db)
    if lo < 0:
        raise InputError(f"db must be >= 0, got {tuple(db)}")
    return {int(n): float(cv.r_from_db(rng.uniform(lo, hi))) for n in nodes}


_ONE_MODE = ("R", "S", "P", "F", "D")
_TWO_MODE = ("CZ", "CX", "BS")


def _gate(rng: np.random.Generator, name: str, modes: int | tuple[int, int]) -> Op:
    if name == "R":
        return op("R", modes, theta=float(rng.uniform(-math.pi, math.pi)))
    if name == "S":
        return op("S", modes, r=float(rng.uniform(-0.5, 0.5)), phi=float(rng.uniform(-math.pi, math.pi)))
    if name == "P":
        return op("P", modes, s=float(rng.normal()))
    if name == "F":
        return op("F", modes)
    if name == "D":
        return op("D", modes, alpha=complex(rng.normal(0, 0.5), rng.normal(0, 0.5)))
    if name == "BS":
        return op(
            "BS", modes, theta=float(rng.uniform(-math.pi / 2, math.pi / 2)), phi=float(rng.uniform(-math.pi, math.pi))
        )
    return op(name, modes, g=float(rng.normal()))


def random_circuit(rng: np.random.Generator, num_modes: int, num_gates: int, two_mode: float = 0.4) -> Circuit:
    """A logical circuit of ``num_gates`` gates drawn from ``R``, ``S``, ``P``, ``F``, ``D``, ``CZ``, ``CX``, ``BS``.

    Each gate is two-mode with probability ``two_mode`` (when there are two modes or more), on a random
    pair, otherwise single-mode on a random mode. Parameters: ``θ, φ`` uniform in ``(−π, π)`` (a beam
    splitter's ``θ`` in ``(−π/2, π/2)``), squeezing ``r`` uniform in ``(−0.5, 0.5)``, shears and gains
    standard normal, displacements of standard deviation 0.5 per quadrature component.

    Parameters
    ----------
    rng
        Generator.
    num_modes
        Number of modes, ``>= 1``.
    num_gates
        Number of gates, ``>= 0``.
    two_mode
        Probability of a two-mode gate, in ``[0, 1]``.

    Raises
    ------
    InputError
        A count is out of range or ``two_mode`` is not a probability.
    """
    m = _checks.integer("num_modes", num_modes, 1)
    n = _checks.integer("num_gates", num_gates, 0)
    p = _checks.finite("two_mode", two_mode)
    if not 0.0 <= p <= 1.0:
        raise InputError(f"two_mode must be a probability in [0, 1], got {two_mode}")
    gates = []
    for _ in range(n):
        if m > 1 and rng.random() < p:
            a, b = (int(k) for k in rng.choice(m, size=2, replace=False))
            gates.append(_gate(rng, str(rng.choice(_TWO_MODE)), (a, b)))
        else:
            gates.append(_gate(rng, str(rng.choice(_ONE_MODE)), int(rng.integers(m))))
    return Circuit(m, gates)
