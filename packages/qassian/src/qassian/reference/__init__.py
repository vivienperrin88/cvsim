"""Independent oracles used by the test suite (aside from the layers).

:mod:`qassian.reference.fock_dense` computes in a truncated Fock space with no phase-space shortcut;
:mod:`qassian.reference.sources` recomputes the source models from their equations of motion
(input–output theory, pixel-basis Hamiltonians, Lyapunov equations); :mod:`qassian.reference.qubit_dense`
builds full qubit operators entry by entry; :mod:`qassian.reference.pauli_tableau` follows the generators
of a stabiliser group as bit strings.
Modules here import NumPy and SciPy only -- never qassian -- and no qassian module imports them, so a
convention or formula error in the library cannot be reproduced by its own check.
"""

from __future__ import annotations

from . import fock_dense, pauli_tableau, qubit_dense, sources

__all__ = ["fock_dense", "pauli_tableau", "qubit_dense", "sources"]
