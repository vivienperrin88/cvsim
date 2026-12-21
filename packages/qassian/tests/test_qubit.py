"""qassian.qubit (Q1): gates, measurement planes, Cliffords, channels and states.

Independent references:

* **The dense oracle** (``qassian.reference.qubit_dense``): gates written from their definitions
  (``expm`` of Paulis, controlled gates from projectors), full ``2^n x 2^n`` operators built entry by
  entry, measurement bases from ``eigh`` of the plane's observable, measured qubits removed by summing
  amplitudes. Round-off of a few products of order-1 entries: 1e-12.
* **Closed forms**: eigen-relations of the measurement bases, the Bloch vectors of plane states, the
  action of the three channels on the Bloch vector, ``X Y = iZ`` kept by every Clifford, and the group
  axioms of the multiplication table (all 24³ products).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from qassian import ir
from qassian.errors import InputError, ShapeError
from qassian.qubit import DensityMatrix, StateVector, channels, clifford, gates
from qassian.reference import qubit_dense as dense

TOL = 1e-12


def bloch(state: StateVector | DensityMatrix) -> np.ndarray:
    """``(⟨X⟩, ⟨Y⟩, ⟨Z⟩)`` of a single-qubit state."""
    return np.array([state.expectation(p, [0]) for p in (gates.X, gates.Y, gates.Z)])


def random_state(rng: np.random.Generator, n: int) -> StateVector:
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return StateVector(v / np.linalg.norm(v))


def random_density(rng: np.random.Generator, n: int) -> DensityMatrix:
    A = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
    rho = A @ A.conj().T
    return DensityMatrix(rho / np.trace(rho))


# ----------------------------------------------------------------------------- gates and planes
class TestGates:
    def test_gates_equal_their_definitions(self):
        """Every fixed gate and the rotations (RZZ included) at several angles equal the oracle's matrices built from
        definitions."""
        fixed = {"X": gates.X, "Y": gates.Y, "Z": gates.Z, "H": gates.H, "S": gates.S, "SDG": gates.SDG}
        fixed |= {"CZ": gates.CZ, "CX": gates.CX, "SWAP": gates.SWAP, "CCX": gates.CCX}
        for name, m in fixed.items():
            assert np.allclose(m, dense.gate(name), rtol=0, atol=TOL), name
        for theta in (-2.3, 0.0, 0.7, math.pi):
            for name, f in (("RX", gates.rx), ("RY", gates.ry), ("RZ", gates.rz), ("RZZ", gates.rzz)):
                assert np.allclose(f(theta), dense.gate(name, theta=theta), rtol=0, atol=TOL), (name, theta)

    def test_measurement_bases(self):
        """In each plane, outcome 0 is the eigenvector for +1 of ``cos α A + sin α B`` and outcome 1 for −1, the two
        orthonormal; the observable is the oracle's; the Bloch vector of the plane state is ``cos α a + sin α b``."""
        axes = {"XY": (0, 1), "YZ": (2, 1), "XZ": (2, 0)}
        assert tuple(gates.PLANES) == ir.PLANES
        for plane, angle in itertools.product(gates.PLANES, np.linspace(-3.0, 3.0, 9)):
            O = gates.observable(plane, angle)
            assert np.allclose(O, dense.plane_observable(plane, angle), rtol=0, atol=TOL)
            v0, v1 = gates.measurement_basis(plane, angle)
            assert np.allclose(O @ v0, v0, rtol=0, atol=TOL) and np.allclose(O @ v1, -v1, rtol=0, atol=TOL)
            assert abs(np.vdot(v0, v1)) < TOL and abs(np.vdot(v0, v0) - 1) < TOL
            expected = np.zeros(3)
            a, b = axes[plane]
            expected[a], expected[b] = math.cos(angle), math.sin(angle)
            assert np.allclose(bloch(StateVector(v0)), expected, rtol=0, atol=TOL)

    def test_plane_states_have_the_documented_phase(self):
        """The closed forms of the docstring: ``(|0⟩ + e^{iα}|1⟩)/√2``, ``cos(α/2)|0⟩ + i sin(α/2)|1⟩``,
        ``cos(α/2)|0⟩ + sin(α/2)|1⟩``."""
        a = 0.9
        xy = [1 / math.sqrt(2), np.exp(1j * a) / math.sqrt(2)]
        assert np.allclose(gates.plane_state("XY", a), xy, rtol=0, atol=TOL)
        assert np.allclose(gates.plane_state("YZ", a), [math.cos(a / 2), 1j * math.sin(a / 2)], rtol=0, atol=TOL)
        assert np.allclose(gates.plane_state("XZ", a), [math.cos(a / 2), math.sin(a / 2)], rtol=0, atol=TOL)

    def test_invalid_planes_and_angles(self):
        """An unknown plane or a non-finite angle raises InputError (and the oracle knows no gate ``T``)."""
        with pytest.raises(KeyError):
            dense.gate("T")
        with pytest.raises(InputError, match="plane"):
            gates.observable("XX", 0.0)
        with pytest.raises(InputError, match="angle"):
            gates.measurement_basis("XY", math.nan)
        with pytest.raises(InputError, match="theta"):
            gates.rx(math.inf)


# ----------------------------------------------------------------------------- Cliffords
class TestClifford:
    def test_the_24_are_distinct_cliffords(self):
        """The 24 matrices are unitary, distinct up to phase, map each Pauli to a signed Pauli and keep ``XY = iZ``;
        the first seven are I, X, Y, Z, S, S†, H."""
        for a, b in itertools.combinations(clifford.CLIFFORDS, 2):
            assert abs(abs(np.trace(a.conj().T @ b)) - 2) > 0.5
        for k, c in enumerate(clifford.CLIFFORDS):
            assert np.allclose(c @ c.conj().T, np.eye(2), rtol=0, atol=TOL)
            image = {p: c @ m @ c.conj().T for p, m in (("X", gates.X), ("Y", gates.Y), ("Z", gates.Z))}
            assert np.allclose(image["X"] @ image["Y"], 1j * image["Z"], rtol=0, atol=TOL)
            for p, (sign, q) in clifford.PAULI_IMAGE[k].items():
                assert np.allclose(image[p], sign * {"X": gates.X, "Y": gates.Y, "Z": gates.Z}[q], rtol=0, atol=TOL)
        for k, m in enumerate((gates.I, gates.X, gates.Y, gates.Z, gates.S, gates.SDG, gates.H)):
            assert clifford.index_of(m) == k and clifford.NAMES[k] in ("I", "X", "Y", "Z", "S", "SDG", "H")

    def test_tables_form_the_group(self):
        """Identity row and column, inverses, and associativity over all 24³ triples; the products agree with the
        matrices up to phase; known images: H swaps X and Z and negates Y, S sends X to Y and Y to −X."""
        M, inv = clifford.MULTIPLY, clifford.INVERSE
        assert M[0] == tuple(range(24)) and all(M[k][0] == k for k in range(24))
        assert all(M[k][inv[k]] == 0 == M[inv[k]][k] for k in range(24))
        for i, j, k in itertools.product(range(24), repeat=3):
            assert M[M[i][j]][k] == M[i][M[j][k]]
        for i, j in itertools.product(range(24), repeat=2):
            assert clifford.index_of(clifford.CLIFFORDS[i] @ clifford.CLIFFORDS[j]) == M[i][j]
        assert clifford.PAULI_IMAGE[6] == {"X": (1, "Z"), "Y": (-1, "Y"), "Z": (1, "X")}
        assert clifford.PAULI_IMAGE[4] == {"X": (1, "Y"), "Y": (-1, "X"), "Z": (1, "Z")}

    def test_errors(self):
        """A non-Clifford matrix, a matrix of the wrong size and an index out of range raise InputError."""
        with pytest.raises(InputError, match="not a single-qubit Clifford"):
            clifford.index_of(gates.rz(0.3))
        with pytest.raises(InputError, match="2 x 2"):
            clifford.index_of(np.eye(4))
        for bad in (24, -1, 1.0, True):
            with pytest.raises(InputError, match=r"\[0, 23\]"):
                clifford.clifford(bad)


# ----------------------------------------------------------------------------- channels
class TestChannels:
    def test_action_on_the_bloch_vector(self):
        """On random states: depolarising shrinks the Bloch vector by ``1 − 4p/3``; dephasing shrinks ``x`` and ``y`` by
        ``1 − 2p``; amplitude damping maps ``z → γ + (1 − γ) z`` and shrinks ``x``, ``y`` by ``√(1 − γ)``."""
        rng = np.random.default_rng(31)
        for _ in range(5):
            rho = random_density(rng, 1)
            x, y, z = bloch(rho)
            p, g = rng.uniform(0, 1, size=2)
            depolarized = bloch(rho.apply_kraus(channels.depolarizing(p), [0]))
            assert np.allclose(depolarized, (1 - 4 * p / 3) * np.array([x, y, z]), rtol=0, atol=TOL)
            dephased = bloch(rho.apply_kraus(channels.dephasing(p), [0]))
            assert np.allclose(dephased, [(1 - 2 * p) * x, (1 - 2 * p) * y, z], rtol=0, atol=TOL)
            damped = bloch(rho.apply_kraus(channels.amplitude_damping(g), [0]))
            s = math.sqrt(1 - g)
            assert np.allclose(damped, [s * x, s * y, g + (1 - g) * z], rtol=0, atol=TOL)

    def test_check_kraus(self):
        """A trace-preserving set passes (one matrix is promoted to a set); a set that is not, a wrong shape and
        non-finite entries raise."""
        assert channels.check_kraus(gates.H).shape == (1, 2, 2)
        with pytest.raises(InputError, match="trace preserving"):
            channels.check_kraus([0.9 * gates.I])
        for bad in (np.eye(3), np.ones((2, 2, 3)), np.zeros((0, 2, 2))):
            with pytest.raises(ShapeError):
                channels.check_kraus(bad)
        with pytest.raises(InputError, match="non-finite"):
            channels.check_kraus([[math.nan, 0], [0, 1]])
        with pytest.raises(InputError, match="p"):
            channels.depolarizing(1.5)


# ----------------------------------------------------------------------------- states
class TestStates:
    def test_state_vector_against_the_oracle(self):
        """Random 4-qubit states: a one-qubit gate, a two-qubit gate on qubits in reverse order, a projection with
        the qubit removed, an insertion, and an expectation value agree with the oracle."""
        rng = np.random.default_rng(5)
        for _ in range(4):
            psi = random_state(rng, 4)
            U1 = gates.ry(rng.uniform(-3, 3)) @ gates.rz(rng.uniform(-3, 3))
            out = psi.apply(U1, [2]).apply(gates.CX, [3, 1])
            ref = dense.apply(dense.apply(psi.vector, U1, [2]), dense.gate("CX"), [3, 1])
            assert np.allclose(out.vector, ref, rtol=0, atol=TOL)
            plane, angle = str(rng.choice(list(gates.PLANES))), float(rng.uniform(-3, 3))
            for bit in (0, 1):
                p, rest = out.project(1, gates.measurement_basis(plane, angle)[bit])
                q, ref_rest = dense.measure(ref, 1, plane, angle, bit)
                assert abs(p - q) < TOL and rest is not None and rest.isclose(StateVector(ref_rest))
            single = gates.plane_state("XZ", 0.4)
            assert np.allclose(out.insert(2, single).vector, dense.prepare(ref, 2, single), rtol=0, atol=TOL)
            O = np.kron(gates.Z, gates.X)
            assert abs(out.expectation(O, [0, 3]) - np.vdot(ref, dense.embed(O, [0, 3], 4) @ ref).real) < TOL

    def test_density_matrix_against_the_oracle(self):
        """Random 3-qubit mixed states: a gate, a two-qubit Kraus channel, a projection, an insertion and an expectation
        agree with the oracle; a pure state's density matrix has purity 1."""
        rng = np.random.default_rng(6)
        two_qubit = [math.sqrt(0.7) * np.eye(4), math.sqrt(0.3) * np.kron(gates.X, gates.Z)]
        for _ in range(3):
            rho = random_density(rng, 3)
            out = rho.apply(gates.H, [1]).apply_kraus(two_qubit, [2, 0])
            ref = dense.kraus(dense.apply(rho.matrix, gates.H, [1]), two_qubit, [2, 0])
            assert np.allclose(out.matrix, ref, rtol=0, atol=TOL)
            p, rest = out.project(2, gates.measurement_basis("YZ", 0.8)[1])
            q, ref_rest = dense.measure(ref, 2, "YZ", 0.8, 1)
            assert abs(p - q) < TOL and rest is not None and rest.isclose(DensityMatrix(ref_rest), atol=TOL)
            single = gates.plane_state("XY", 1.1)
            assert np.allclose(out.insert(1, single).matrix, dense.prepare(ref, 1, single), rtol=0, atol=TOL)
            O = gates.observable("XZ", 0.2)
            assert abs(out.expectation(O, [1]) - np.trace(dense.embed(O, [1], 3) @ ref).real) < TOL
            assert out.eigenvalues().min() > -TOL and out.purity() <= 1 + TOL
        assert abs(random_state(rng, 2).density_matrix().purity() - 1) < TOL

    def test_last_qubit_and_zero_probability(self):
        """Projecting the last qubit leaves no state; an outcome of probability zero leaves none either."""
        p, rest = StateVector.zero(1).project(0, [1, 0])
        assert p == 1.0 and rest is None
        p, rest = StateVector.zero(2).project(0, [0, 1])
        assert p == 0.0 and rest is None
        p, rest = DensityMatrix.zero(2).project(1, [0, 1])
        assert p == 0.0 and rest is None
        assert StateVector.plus(2).isclose(StateVector(np.full(4, 0.5) * 1j))  # global phase
        assert not StateVector.plus(1).isclose(StateVector.plus(2))

    def test_invalid_states(self):
        """Wrong sizes, non-normalised or non-finite vectors, non-Hermitian, non-unit-trace or negative matrices, bad
        qubit lists, gate shapes and positions raise."""
        with pytest.raises(ShapeError):
            StateVector([1, 0, 0])
        with pytest.raises(ShapeError):
            StateVector([1])
        with pytest.raises(InputError, match="unit norm"):
            StateVector([1, 1])
        with pytest.raises(InputError, match="non-finite"):
            StateVector([math.nan, 0])
        with pytest.raises(InputError, match="Hermitian"):
            DensityMatrix([[1, 1], [0, 0]])
        with pytest.raises(InputError, match="trace 1"):
            DensityMatrix(np.eye(2))
        with pytest.raises(InputError, match="positive"):
            DensityMatrix([[1.5, 0], [0, -0.5]])
        with pytest.raises(ShapeError):
            DensityMatrix(np.ones((2, 3)) / 2)
        with pytest.raises(InputError, match="non-finite"):
            DensityMatrix([[math.nan, 0], [0, 1]])
        psi = StateVector.zero(2)
        with pytest.raises(InputError, match="distinct"):
            psi.apply(gates.CZ, [0, 0])
        with pytest.raises(ShapeError, match="4 x 4"):
            psi.apply(gates.H, [0, 1])
        with pytest.raises(InputError, match="position"):
            psi.insert(3, [1, 0])
        with pytest.raises(InputError, match="position"):
            DensityMatrix.zero(1).insert(2, [1, 0])
        with pytest.raises(ShapeError, match="2 entries"):
            psi.project(0, [1, 0, 0])
        with pytest.raises(InputError, match="unit norm"):
            psi.project(0, [1, 1])
        assert repr(psi) == "StateVector(2 qubits)" and repr(DensityMatrix.plus(1)) == "DensityMatrix(1 qubits)"
