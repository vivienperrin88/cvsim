"""Contract: Q1 qubits against graphix 0.4.1 (Apache-2.0, extra ``compare``).

Convention map (measured on graphix before the comparisons, CONVENTIONS.md "Qubits"):

* angles: graphix in units of ``π``, qassian in radians (``angle_graphix = α / π``);
* planes: the same, graphix's current orientation (``YZ``: ``cos`` on ``Z``, ``sin`` on ``Y``; ``XZ``: ``cos``
  on ``Z``, ``sin`` on ``X``); ``PlanarState(plane, a)`` is qassian's ``plane_state(plane, π a)``, phase
  included;
* qubit order: qubit 0 is the most significant bit in both;
* Cliffords: index ``k`` is graphix's ``Clifford(k)``; qassian's matrices are products of graphix's
  words, so they agree up to a global phase; graphix's ``Clifford.measure(P)`` is ``C† P C``, qassian's
  ``PAULI_IMAGE[k][P]`` is ``C P C†``, so graphix's ``measure`` of ``C_k`` is qassian's image under
  ``C_k† = C_{INVERSE[k]}``;
* channels: graphix's ``depolarising_channel(p)``, ``dephasing_channel(p)`` and
  ``amplitude_damping_channel(γ)`` have qassian's parameters.

Tolerances: 1e-12 for matrices and single states (a few products of order-1 numbers); 1e-11 for
states after some 30 gates.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qassian import backends, ir
from qassian.ir import op
from qassian.qubit import DensityMatrix, StateVector, channels, clifford, gates

pytestmark = pytest.mark.graphix

TOL = 1e-12


def graphix_axis(name: str):
    from graphix.fundamentals import Axis

    return {"X": Axis.X, "Y": Axis.Y, "Z": Axis.Z}[name]


def test_cliffords_and_their_tables_match_graphix():
    """The 24 matrices equal graphix's up to a global phase; the multiplication and inverse tables are graphix's; the
    Pauli images are graphix's ``measure`` of the inverse."""
    from graphix import Clifford
    from graphix.fundamentals import ComplexUnit
    from graphix.pauli import Pauli

    for k in range(24):
        theirs = np.asarray(Clifford(k).matrix)
        assert abs(abs(np.trace(theirs.conj().T @ clifford.CLIFFORDS[k])) - 2) < TOL
        assert clifford.INVERSE[k] == Clifford(k).conj.value
        for j in range(24):
            assert clifford.MULTIPLY[k][j] == (Clifford(k) @ Clifford(j)).value
        for name in "XYZ":
            measured = Clifford(k).measure(Pauli(graphix_axis(name)))
            sign, image = clifford.PAULI_IMAGE[clifford.INVERSE[k]][name]
            assert measured.symbol == graphix_axis(image)
            assert measured.unit == (ComplexUnit.MINUS_ONE if sign < 0 else ComplexUnit.ONE)


def test_plane_states_match_graphix():
    """``PlanarState(plane, α/π)`` is ``plane_state(plane, α)`` with the same phase, in the three planes."""
    from graphix import Plane
    from graphix.states import PlanarState

    planes = {"XY": Plane.XY, "YZ": Plane.YZ, "XZ": Plane.XZ}
    for plane, theirs in planes.items():
        for alpha in np.linspace(-3.0, 3.0, 13):
            vector = PlanarState(theirs, alpha / math.pi).to_statevector_numpy()
            assert np.allclose(gates.plane_state(plane, alpha), vector, rtol=0, atol=TOL)


@pytest.mark.parametrize("seed", range(6))
def test_state_vectors_match_graphix(seed):
    """30 random gates (Cliffords, rotations, CZ, CX, SWAP) on 4 qubits from ``|+⟩`` states: qassian's state-vector
    backend and graphix's ``Statevector.evolve`` give the same state up to a global phase."""
    from graphix.sim.statevec import Statevector
    from graphix.states import BasicStates

    rng = np.random.default_rng(1300 + seed)
    n = 4
    theirs = Statevector(data=BasicStates.PLUS, nqubit=n)
    ops = [op("qPlus", q) for q in range(n)]
    for _ in range(30):
        if rng.random() < 0.3:
            a, b = (int(x) for x in rng.choice(n, size=2, replace=False))
            name = str(rng.choice(["qCZ", "qCX", "qSWAP"]))
            matrix = {"qCZ": gates.CZ, "qCX": gates.CX, "qSWAP": gates.SWAP}[name]
            ops.append(op(name, (a, b)))
            theirs.evolve(np.asarray(matrix), [a, b])
        else:
            q = int(rng.integers(n))
            if rng.random() < 0.5:
                k = int(rng.integers(24))
                ops.append(op("qClifford", q, index=k))
                from graphix import Clifford

                theirs.evolve_single(np.asarray(Clifford(k).matrix), q)
            else:
                theta = float(rng.uniform(-3, 3))
                ops.append(op("qRY", q, theta=theta))
                theirs.evolve_single(gates.ry(theta), q)
    ours = backends.run(ir.Program(n, ops), "statevector").state
    assert isinstance(ours, StateVector)
    assert ours.isclose(StateVector(np.asarray(theirs.flatten())), atol=1e-11)


def test_channels_match_graphix():
    """Depolarising, dephasing and amplitude damping on a random 2-qubit mixed state: qassian's density matrix and
    graphix's ``DensityMatrix.apply_channel`` agree entry by entry."""
    from graphix.channels import amplitude_damping_channel, dephasing_channel, depolarising_channel
    from graphix.sim.density_matrix import DensityMatrix as GraphixDensityMatrix

    rng = np.random.default_rng(1400)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    cases = [
        (channels.depolarizing(0.3), depolarising_channel(0.3)),
        (channels.dephasing(0.2), dephasing_channel(0.2)),
        (channels.amplitude_damping(0.4), amplitude_damping_channel(0.4)),
    ]
    for ours_kraus, theirs_channel in cases:
        for qubit in (0, 1):
            theirs = GraphixDensityMatrix(data=rho)
            theirs.apply_channel(theirs_channel, [qubit])
            ours = DensityMatrix(rho).apply_kraus(ours_kraus, [qubit])
            assert np.allclose(ours.matrix, np.asarray(theirs.rho), rtol=0, atol=TOL)
