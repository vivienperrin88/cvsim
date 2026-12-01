"""Qubits (layer 2, decision D16): states, gates, measurement planes, Cliffords and channels.

Implemented (Q1):

* :mod:`~qassian.qubit.gates` -- the matrices of the Paulis, ``H``, ``S``, ``S†``, the rotations, ``CZ``,
  ``CX``, ``SWAP``, and the bases of measurements in the ``XY``, ``YZ`` and ``XZ`` planes;
* :mod:`~qassian.qubit.clifford` -- the 24 single-qubit Cliffords in graphix's order, with their
  multiplication, inverse and Pauli-conjugation tables;
* :mod:`~qassian.qubit.channels` -- Kraus operators: depolarising, dephasing, amplitude damping, and
  the check of any Kraus set;
* :mod:`~qassian.qubit.states` -- :class:`StateVector` and :class:`DensityMatrix`.

The backends that run qubit programs (``ir`` operations ``q…``) are
:class:`qassian.backends.StateVectorBackend` and :class:`qassian.backends.DensityMatrixBackend`.

Planned: the stabiliser simulator with local complementation (Q4).
"""

from __future__ import annotations

from . import channels, clifford, gates
from .states import DensityMatrix, StateVector

__all__ = ["DensityMatrix", "StateVector", "channels", "clifford", "gates"]
