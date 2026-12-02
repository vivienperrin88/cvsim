"""Kraus operators of qubit channels (roadmap Q1).

A channel is ``ρ → Σ_k K_k ρ K_k†`` with ``Σ_k K_k† K_k = I`` (trace preserving). On one qubit:

* **depolarising** with error probability ``p``: ``√(1 − p) I``, ``√(p/3) X``, ``√(p/3) Y``, ``√(p/3) Z``;
  the Bloch vector shrinks by ``1 − 4p/3`` (``p = 3/4`` gives ``I/2``). This is graphix's
  ``depolarising_channel(p)``; the other common form ``(1 − λ)ρ + λ I/2`` has ``λ = 4p/3``;
* **dephasing** with flip probability ``p``: ``√(1 − p) I``, ``√p Z``; the ``x`` and ``y`` components of
  the Bloch vector shrink by ``1 − 2p`` (graphix's ``dephasing_channel(p)``);
* **amplitude damping** with decay probability ``γ``: ``[[1, 0], [0, √(1 − γ)]]`` and ``[[0, √γ], [0, 0]]``;
  ``|1⟩`` decays to ``|0⟩`` with probability ``γ``, coherences shrink by ``√(1 − γ)``.

These are textbook channels (Nielsen and Chuang, Sec. 8.3, cited from memory); their action on the
Bloch vector is derived and tested in ``tests/test_qubit.py``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from ..core import _checks
from ..core._types import ComplexArray
from ..errors import InputError, ShapeError
from . import gates

__all__ = ["amplitude_damping", "check_kraus", "dephasing", "depolarizing"]

KRAUS_ATOL = 1e-10  # tolerance of Σ K†K = I: round-off of a few products of entries of order 1


def check_kraus(kraus: Sequence[npt.ArrayLike] | npt.ArrayLike) -> ComplexArray:
    """The Kraus operators as one ``k x d x d`` complex array, after checking ``Σ K†K = I``.

    Parameters
    ----------
    kraus
        One or more ``d x d`` matrices, ``d = 2^n`` for ``n`` qubits.

    Raises
    ------
    ShapeError
        The operators are not square matrices of a power-of-two size.
    InputError
        Non-finite entries, or not trace preserving (to 1e-10).
    """
    a = np.array(kraus, dtype=complex)
    if a.ndim == 2:
        a = a[np.newaxis]
    if a.ndim != 3 or a.shape[0] == 0 or a.shape[1] != a.shape[2] or a.shape[1] < 2 or a.shape[1] & (a.shape[1] - 1):
        raise ShapeError(f"Kraus operators must be d x d matrices with d a power of two, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise InputError("Kraus operators have non-finite entries")
    total = sum(k.conj().T @ k for k in a)
    error = float(np.abs(total - np.eye(a.shape[1])).max())
    if error > KRAUS_ATOL:
        raise InputError(f"Kraus operators must satisfy Σ K†K = I (trace preserving), off by {error:.3g}")
    a.setflags(write=False)
    return a


def depolarizing(p: float) -> ComplexArray:
    """Kraus operators of the depolarising channel with error probability ``p`` (each Pauli ``p/3``).

    Parameters
    ----------
    p
        In ``[0, 1]``.
    """
    prob = _checks.in_range("p", p, 0.0, 1.0)
    return check_kraus(
        [math.sqrt(1 - prob) * gates.I, *(math.sqrt(prob / 3) * pauli for pauli in (gates.X, gates.Y, gates.Z))]
    )


def dephasing(p: float) -> ComplexArray:
    """Kraus operators of the dephasing channel: ``Z`` with probability ``p``.

    Parameters
    ----------
    p
        In ``[0, 1]``.
    """
    prob = _checks.in_range("p", p, 0.0, 1.0)
    return check_kraus([math.sqrt(1 - prob) * gates.I, math.sqrt(prob) * gates.Z])


def amplitude_damping(gamma: float) -> ComplexArray:
    """Kraus operators of amplitude damping: ``|1⟩ → |0⟩`` with probability ``γ``.

    Parameters
    ----------
    gamma
        In ``[0, 1]``.
    """
    g = _checks.in_range("gamma", gamma, 0.0, 1.0)
    return check_kraus(np.array([[[1, 0], [0, math.sqrt(1 - g)]], [[0, math.sqrt(g)], [0, 0]]]))
