"""The meaning of the qubit operations of the IR: gates as matrices, channels as Kraus operators, prepared states.

One dispatch from the operation names ``q…`` to :mod:`~qassian.qubit.gates`, :mod:`~qassian.qubit.clifford` and
:mod:`~qassian.qubit.channels`, shared by the backends and by logical circuits (as
:mod:`qassian.gaussian.program_ops` for modes).
"""

from __future__ import annotations

import numpy as np

from ..ir import Op
from . import channels, clifford, gates

__all__ = ["ZERO", "op_kraus", "op_matrix", "op_state"]

_PAULIS = {"qX": gates.X, "qY": gates.Y, "qZ": gates.Z}
_FIXED = {
    "qH": gates.H,
    "qS": gates.S,
    "qSDG": gates.SDG,
    "qCZ": gates.CZ,
    "qCX": gates.CX,
    "qSWAP": gates.SWAP,
    "qCCX": gates.CCX,
}
#: ``|0⟩``, the state every qubit starts in.
ZERO = np.array([1, 0], dtype=complex)
ZERO.setflags(write=False)
_ROTATIONS = {"qRX": gates.rx, "qRY": gates.ry, "qRZ": gates.rz, "qRZZ": gates.rzz}


def op_matrix(o: Op) -> np.ndarray:
    """The matrix of a qubit gate operation (its expressions already evaluated).

    Parameters
    ----------
    o
        A gate ``q…`` of the IR.
    """
    if o.name in _PAULIS:  # P^power: the Pauli when the power is odd, the identity when even
        return _PAULIS[o.name] if int(o.params["power"]) % 2 else gates.I
    if o.name in _FIXED:
        return _FIXED[o.name]
    if o.name in _ROTATIONS:
        return _ROTATIONS[o.name](o.params["theta"])
    return clifford.clifford(o.params["index"])


def op_kraus(o: Op) -> np.ndarray:
    """The Kraus operators of a qubit channel operation (checked: ``Σ K†K = I``).

    Parameters
    ----------
    o
        A channel ``q…`` of the IR.
    """
    p = o.params
    if o.name == "qDepolarizing":
        return channels.depolarizing(p["p"])
    if o.name == "qDephasing":
        return channels.dephasing(p["p"])
    if o.name == "qAmplitudeDamping":
        return channels.amplitude_damping(p["gamma"])
    return channels.check_kraus(p["kraus"])


def op_state(o: Op) -> np.ndarray:
    """The single-qubit state of a preparation operation.

    Parameters
    ----------
    o
        ``qZero``, ``qPlus`` or ``qPlanar``.
    """
    if o.name == "qZero":
        return ZERO
    if o.name == "qPlus":
        return gates.plane_state("XY", 0.0)
    return gates.plane_state(o.params["plane"], o.params["angle"])
