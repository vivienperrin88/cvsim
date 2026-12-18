"""Qubits (layer 2, decision D16): states, gates, measurement planes, Cliffords and channels.

Implemented (Q1):

* :mod:`~qassian.qubit.gates` -- the matrices of the Paulis, ``H``, ``S``, ``S†``, the rotations, ``CZ``,
  ``CX``, ``SWAP``, and the bases of measurements in the ``XY``, ``YZ`` and ``XZ`` planes;
* :mod:`~qassian.qubit.clifford` -- the 24 single-qubit Cliffords in graphix's order, with their
  multiplication, inverse and Pauli-conjugation tables;
* :mod:`~qassian.qubit.channels` -- Kraus operators: depolarising, dephasing, amplitude damping, and
  the check of any Kraus set;
* :mod:`~qassian.qubit.states` -- :class:`StateVector` and :class:`DensityMatrix`.

Implemented (Q4):

* :mod:`~qassian.qubit.stabilizer` -- :class:`StabilizerState`, any number of qubits under Clifford gates and
  Pauli measurements, stored as a graph with a Clifford per qubit (:mod:`~qassian.qubit.graph_form`:
  local complementation and the rules for ``CZ`` and measurements).

The backends that run qubit programs (``ir`` operations ``q…``) are
:class:`qassian.backends.StateVectorBackend`, :class:`qassian.backends.DensityMatrixBackend` and
:class:`qassian.backends.StabilizerBackend`.
"""

from __future__ import annotations

from . import channels, clifford, gates
from .stabilizer import StabilizerState
from .states import DensityMatrix, StateVector

__all__ = ["DensityMatrix", "StabilizerState", "StateVector", "channels", "clifford", "gates"]
