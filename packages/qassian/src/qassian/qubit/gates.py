"""Matrices of qubit gates and the bases of measurements in a plane of the Bloch sphere (roadmap Q1).

Conventions (CONVENTIONS.md, "Qubits"):

* ``|0⟩ = (1, 0)``, ``|1⟩ = (0, 1)``; the Paulis ``X``, ``Y``, ``Z`` and ``H = (X + Z)/√2``,
  ``S = diag(1, i)``, ``S† = diag(1, −i)``;
* rotations ``RX(θ) = exp(−iθX/2)``, ``RY(θ) = exp(−iθY/2)``, ``RZ(θ) = exp(−iθZ/2)``, angles in radians;
* a two-qubit matrix acts on ``(a, b)`` with ``a`` the more significant bit: ``CZ = diag(1, 1, 1, −1)``,
  ``CX`` flips ``b`` when ``a`` is 1, ``SWAP`` exchanges them, ``RZZ(θ) = exp(−iθ Z⊗Z/2)``; ``CCX`` (Toffoli) acts on
  ``(a, b, c)`` and flips ``c`` when ``a`` and ``b`` are 1;
* a measurement in plane ``XY``, ``YZ`` or ``XZ`` at angle ``α`` measures the observable
  ``cos α A + sin α B`` with ``(A, B) = (X, Y)``, ``(Z, Y)`` and ``(Z, X)``; outcome 0 is its
  eigenvalue ``+1``. These are the planes of graphix 0.4.1, whose angles are in units of ``π``.
"""

from __future__ import annotations

import math

import numpy as np

from ..core import _checks
from ..core._types import ComplexArray
from ..errors import InputError
from ..ir import Free

__all__ = [
    "CCX",
    "CX",
    "CZ",
    "PLANES",
    "SDG",
    "SWAP",
    "H",
    "I",
    "S",
    "X",
    "Y",
    "Z",
    "measurement_basis",
    "observable",
    "plane_state",
    "quarter_turns",
    "rx",
    "ry",
    "rz",
    "rzz",
]


def _frozen(rows: list[list[complex]]) -> ComplexArray:
    a = np.array(rows, dtype=complex)
    a.setflags(write=False)
    return a


_R = 1 / math.sqrt(2)
_QUARTER_ATOL = 1e-12  # round-off of an angle computed as a multiple of π/2
I = _frozen([[1, 0], [0, 1]])
X = _frozen([[0, 1], [1, 0]])
Y = _frozen([[0, -1j], [1j, 0]])
Z = _frozen([[1, 0], [0, -1]])
H = _frozen([[_R, _R], [_R, -_R]])
S = _frozen([[1, 0], [0, 1j]])
SDG = _frozen([[1, 0], [0, -1j]])
CZ = _frozen([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]])
CX = _frozen([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
SWAP = _frozen([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
CCX = _frozen([[float(i == (j ^ (j >= 6))) for j in range(8)] for i in range(8)])  # swaps |110⟩ and |111⟩

#: The measurement planes, and the Paulis ``(A, B)`` that carry ``cos α`` and ``sin α`` in each.
PLANES = {"XY": (X, Y), "YZ": (Z, Y), "XZ": (Z, X)}


def _rotation(pauli: ComplexArray, theta: float) -> ComplexArray:
    """``exp(−iθP/2) = cos(θ/2) I − i sin(θ/2) P`` for a Pauli ``P`` (``P² = I``)."""
    angle = _checks.finite("theta", theta)
    return np.asarray(math.cos(angle / 2) * I - 1j * math.sin(angle / 2) * pauli, dtype=complex)


def rx(theta: float) -> ComplexArray:
    """``RX(θ) = exp(−iθX/2)``.

    Parameters
    ----------
    theta
        Angle in radians.
    """
    return _rotation(X, theta)


def ry(theta: float) -> ComplexArray:
    """``RY(θ) = exp(−iθY/2)``.

    Parameters
    ----------
    theta
        Angle in radians.
    """
    return _rotation(Y, theta)


def rz(theta: float) -> ComplexArray:
    """``RZ(θ) = exp(−iθZ/2)``.

    Parameters
    ----------
    theta
        Angle in radians.
    """
    return _rotation(Z, theta)


def rzz(theta: float) -> ComplexArray:
    """``RZZ(θ) = exp(−iθ Z⊗Z/2) = diag(e^{−iθ/2}, e^{iθ/2}, e^{iθ/2}, e^{−iθ/2})``.

    Parameters
    ----------
    theta
        Angle in radians.
    """
    half = _checks.finite("theta", theta) / 2
    return np.diag(np.exp(1j * half * np.array([-1, 1, 1, -1])))


def _plane(plane: str) -> tuple[ComplexArray, ComplexArray]:
    if plane not in PLANES:
        raise InputError(f"plane must be one of {list(PLANES)}, got {plane!r}")
    return PLANES[plane]


def quarter_turns(angle: float | Free) -> int | None:
    """``k`` when ``angle`` is ``k π/2`` within 1e-12, else ``None`` (also for an angle with a free parameter).

    A rotation by such an angle is a Clifford gate, and a measurement at it, in any plane, measures a
    Pauli: ``A``, ``B``, ``−A``, ``−B`` for ``k`` = 0, 1, 2, 3 modulo 4.

    Parameters
    ----------
    angle
        Angle in radians.
    """
    if isinstance(angle, Free):
        return None
    k = round(angle / (math.pi / 2))
    return k if abs(angle - k * math.pi / 2) <= _QUARTER_ATOL else None


def observable(plane: str, angle: float) -> ComplexArray:
    """The measured observable ``cos α A + sin α B`` of the plane (``(A, B)`` as in :data:`PLANES`).

    Parameters
    ----------
    plane
        ``"XY"``, ``"YZ"`` or ``"XZ"``.
    angle
        ``α`` in radians.

    Raises
    ------
    InputError
        Unknown plane or non-finite angle.
    """
    A, B = _plane(plane)
    alpha = _checks.finite("angle", angle)
    return math.cos(alpha) * A + math.sin(alpha) * B


def plane_state(plane: str, angle: float) -> ComplexArray:
    """The state of Bloch vector ``cos α a + sin α b`` (``a``, ``b`` the axes of the plane): the eigenvector of
    :func:`observable` for ``+1``, with the phase of graphix's ``PlanarState``.

    ``XY``: ``(|0⟩ + e^{iα}|1⟩)/√2``; ``YZ``: ``cos(α/2)|0⟩ + i sin(α/2)|1⟩``; ``XZ``:
    ``cos(α/2)|0⟩ + sin(α/2)|1⟩``.

    Parameters
    ----------
    plane
        ``"XY"``, ``"YZ"`` or ``"XZ"``.
    angle
        ``α`` in radians.

    Raises
    ------
    InputError
        Unknown plane or non-finite angle.
    """
    _plane(plane)
    alpha = _checks.finite("angle", angle)
    if plane == "XY":
        return np.array([_R, _R * np.exp(1j * alpha)])
    if plane == "YZ":
        return np.array([math.cos(alpha / 2), 1j * math.sin(alpha / 2)])
    return np.array([math.cos(alpha / 2), math.sin(alpha / 2)], dtype=complex)


def measurement_basis(plane: str, angle: float) -> tuple[ComplexArray, ComplexArray]:
    """The states of outcomes 0 and 1: :func:`plane_state` at ``α`` and at ``α + π`` (eigenvalues ``+1`` and ``−1``).

    Parameters
    ----------
    plane
        ``"XY"``, ``"YZ"`` or ``"XZ"``.
    angle
        ``α`` in radians.

    Raises
    ------
    InputError
        Unknown plane or non-finite angle.
    """
    alpha = _checks.finite("angle", angle)
    return plane_state(plane, alpha), plane_state(plane, alpha + math.pi)
