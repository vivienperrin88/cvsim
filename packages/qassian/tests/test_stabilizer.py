"""qassian.qubit.stabilizer and the ``stabilizer`` backend (Q4): stabiliser states in graph form.

Independent references:

* **The state vector** (:mod:`qassian.qubit.states`, itself checked against the dense oracle in
  ``test_qubit.py``): same random Clifford circuits, same projections, on up to 6 qubits. Round-off of
  some hundred gates: 1e-10.
* **The tableau oracle** (``qassian.reference.pauli_tableau``): generators of the stabiliser group as bit
  strings, without graphs, on 40 to 80 qubits. Everything there is an integer, so the comparison is exact.
* **Closed forms**: the stabilisers of a graph state, GHZ states as star graphs, the orbit of the
  complete graph under local complementation, teleportation along a chain.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from qassian import backends, ir
from qassian.errors import InputError, ShapeError
from qassian.ir import op, ref
from qassian.qubit import StabilizerState, StateVector, clifford, gates
from qassian.reference.pauli_tableau import Tableau

ATOL = 1e-10
PAULIS = {"X": gates.X, "Y": gates.Y, "Z": gates.Z}
TWO = {"CZ": gates.CZ, "CX": gates.CX, "SWAP": gates.SWAP}
H, S = clifford.NAMES.index("H"), clifford.NAMES.index("S")


def eigenstate(pauli: str, outcome: int) -> np.ndarray:
    """The eigenstate of ``pauli`` for outcome 0 (``+1``) or 1 (``−1``)."""
    plane, angle = {"X": ("XY", 0.0), "Y": ("XY", math.pi / 2), "Z": ("XZ", 0.0)}[pauli]
    return gates.measurement_basis(plane, angle)[outcome]


def random_pair(rng: np.random.Generator, n: int, length: int) -> tuple[StabilizerState, StateVector]:
    """The same random Clifford circuit applied to ``|0…0⟩`` in both representations."""
    graph, vector = StabilizerState.zero(n), StateVector.zero(n)
    for _ in range(length):
        if rng.random() < 0.5 or n == 1:
            gate, qubits = clifford.CLIFFORDS[rng.integers(24)], [int(rng.integers(n))]
        else:
            gate = TWO[str(rng.choice(list(TWO)))]
            qubits = [int(q) for q in rng.choice(n, 2, replace=False)]
        graph, vector = graph.apply(gate, qubits), vector.apply(gate, qubits)
    return graph, vector


# ----------------------------------------------------------------------------- against state vectors
@pytest.mark.parametrize("seed", range(20))
def test_random_clifford_circuits_match_the_state_vector(seed):
    """After 60 random Clifford gates on 1 to 6 qubits, the graph form expands to the state vector."""
    rng = np.random.default_rng(4100 + seed)
    graph, vector = random_pair(rng, 1 + seed % 6, 60)
    assert graph.to_state_vector().isclose(vector, atol=ATOL)


@pytest.mark.parametrize("seed", range(10))
def test_projections_match_the_state_vector(seed):
    """Every qubit projected on the six Pauli eigenstates: same probability, same state of the others."""
    graph, vector = random_pair(np.random.default_rng(4200 + seed), 2 + seed % 4, 40)
    for q, pauli, outcome in itertools.product(range(graph.num_qubits), PAULIS, (0, 1)):
        p, rest = graph.project(q, eigenstate(pauli, outcome))
        expected, vector_rest = vector.project(q, eigenstate(pauli, outcome))
        assert p in (0.0, 0.5, 1.0) and abs(p - expected) < ATOL
        if p:
            assert rest.to_state_vector().isclose(vector_rest, atol=ATOL)
        else:
            assert rest is None


def test_pair_rule_for_cz_is_complete():
    """``CZ`` on every two-qubit stabiliser state form, 2 x 24 x 24 of them, alone and with a third qubit joined to
    each end whose Clifford keeps ``Z``: the result expands to ``CZ`` of the state vector."""
    worst = 0.0
    for edge, i, j in itertools.product((False, True), range(24), range(24)):
        edges = [(0, 1)] if edge else []
        for extra in ([], [(0, 2)], [(1, 2)], [(0, 2), (1, 2)]):
            state = StabilizerState(3, edges + extra, [i, j, 0])
            image = state.apply(gates.CZ, [0, 1]).to_state_vector().vector
            expected = state.to_state_vector().apply(gates.CZ, [0, 1]).vector
            worst = max(worst, 1 - abs(np.vdot(image, expected)))
    assert worst < ATOL


@pytest.mark.parametrize("seed", range(8))
def test_expectations_of_pauli_products(seed):
    """All ``4^n`` products of Paulis on random states of 3 qubits: exactly −1, 0 or 1, equal to the state vector's
    expectation; the ``2^n`` products with value ±1 are the stabiliser group."""
    graph, vector = random_pair(np.random.default_rng(4300 + seed), 3, 40)
    nonzero = 0
    for letters in itertools.product("IXYZ", repeat=3):
        paulis = {q: p for q, p in enumerate(letters) if p != "I"}
        value = graph.expectation(paulis)
        nonzero += value != 0
        if paulis:
            matrix = np.array([[1.0]])
            for p in paulis.values():
                matrix = np.kron(matrix, PAULIS[p])
            assert abs(value - vector.expectation(matrix, list(paulis))) < ATOL
    assert nonzero == 8


# ----------------------------------------------------------------------------- against the tableau
@pytest.mark.parametrize("seed", range(6))
def test_large_circuits_match_the_tableau(seed):
    """40 to 80 qubits, 600 random gates and 60 Pauli measurements with random outcomes: the probability of each
    is the tableau's, and at the end every generator of one description stabilises the other."""
    rng = np.random.default_rng(4400 + seed)
    n = int(rng.integers(40, 81))
    graph, tableau = StabilizerState.zero(n), Tableau(n)
    live = list(range(n))  # the tableau keeps measured qubits
    for step in range(600):
        a, b = (int(k) for k in rng.choice(len(live), 2, replace=False))
        kind = int(rng.integers(3))
        if kind == 0:
            graph = graph.apply(gates.H, [a])
            tableau.h(live[a])
        elif kind == 1:
            graph = graph.apply(gates.S, [a])
            tableau.s(live[a])
        else:
            graph = graph.apply(gates.CZ, [a, b])
            tableau.cz(live[a], live[b])
        if step % 20 == 19 and len(live) > 10:
            pauli, outcome = str(rng.choice(list(PAULIS))), int(rng.integers(2))
            p, rest = graph.project(a, eigenstate(pauli, outcome))
            if p == 0:
                p, outcome = 1 - p, 1 - outcome
                _, rest = graph.project(a, eigenstate(pauli, outcome))
            assert tableau.measure(live[a], pauli, outcome) == p
            graph = rest
            live.pop(a)
    for generator in graph.stabilizers():
        row = (0, 0, 0 if generator[0] == "+" else 2)
        for q, letter in zip(live, generator[1:], strict=True):
            x, z = letter in "XY", letter in "YZ"
            row = (row[0] | x << q, row[1] | z << q, (row[2] + (x and z)) % 4)
        assert not any(((row[0] & r[1]).bit_count() + (row[1] & r[0]).bit_count()) % 2 for r in tableau.rows)
        assert tableau._contains(row)


# ----------------------------------------------------------------------------- closed forms
def test_stabilizers_of_a_graph_state():
    """The graph state of the chain 0-1-2 is fixed by ``XZI``, ``ZXZ``, ``IZX``; ``S`` on qubit 1 turns its ``X`` into
    ``Y``, and ``Z`` on qubit 0 changes one sign."""
    chain = StabilizerState(3, [(0, 1), (1, 2)])
    assert chain.stabilizers() == ("+XZI", "+ZXZ", "+IZX")
    assert chain.edges == ((0, 1), (1, 2)) and chain.cliffords == (0, 0, 0)
    assert chain.apply(gates.S, [1]).stabilizers() == ("+XZI", "+ZYZ", "+IZX")
    assert chain.apply(gates.Z, [0]).stabilizers() == ("-XZI", "+ZXZ", "+IZX")


def test_local_complementation():
    """Complementing the star at its centre gives the complete graph, twice gives the star again, and the state never
    changes (here and on random graphs of 6 qubits with random Cliffords, checked on the state vector)."""
    star = StabilizerState(5, [(0, k) for k in range(1, 5)])
    complete = star.local_complement(0)
    assert complete.edges == tuple(itertools.combinations(range(5), 2))
    assert complete.local_complement(0).edges == star.edges
    assert complete.isclose(star) and complete.to_state_vector().isclose(star.to_state_vector(), atol=ATOL)
    rng = np.random.default_rng(4500)
    for _ in range(20):
        edges = [e for e in itertools.combinations(range(6), 2) if rng.random() < 0.5]
        state = StabilizerState(6, edges, [int(c) for c in rng.integers(24, size=6)])
        other = state.local_complement(int(rng.integers(6)))
        assert other.isclose(state) and other.to_state_vector().isclose(state.to_state_vector(), atol=ATOL)


def test_ghz_state_of_200_qubits():
    """``H`` and a line of ``CX`` give ``(|0…0⟩ + |1…1⟩)/√2``: ``X⊗…⊗X`` and every ``Z_a Z_b`` have expectation 1,
    one ``Z`` alone 0; after one ``Z`` measurement every other qubit has the same value with certainty."""
    n = 200
    state = StabilizerState.zero(n).apply(gates.H, [0])
    for k in range(n - 1):
        state = state.apply(gates.CX, [k, k + 1])
    assert state.expectation({q: "X" for q in range(n)}) == 1
    assert all(state.expectation({0: "Z", q: "Z"}) == 1 for q in range(1, n))
    assert state.expectation({7: "Z"}) == 0 and state.expectation({}) == 1
    p, rest = state.project(50, [0, 1])
    assert p == 0.5
    assert all(rest.expectation({q: "Z"}) == -1 for q in range(n - 1))


def test_isclose():
    """States with one different sign, or a different size, are not the same; ``|+⟩`` with ``X`` applied is ``|+⟩``."""
    plus = StabilizerState.plus(2)
    assert plus.isclose(plus.apply(gates.X, [0]))
    assert not plus.isclose(plus.apply(gates.Z, [0]))
    assert not plus.isclose(StabilizerState.plus(3))
    assert not StabilizerState.zero(1).isclose(StabilizerState.plus(1))


def test_insert_every_eigenstate():
    """A qubit inserted at each place in each of the six Pauli eigenstates, against the state vector."""
    graph, vector = random_pair(np.random.default_rng(4600), 3, 30)
    for position, pauli, outcome in itertools.product(range(4), PAULIS, (0, 1)):
        v = eigenstate(pauli, outcome)
        assert graph.insert(position, v).to_state_vector().isclose(vector.insert(position, v), atol=ATOL)
        assert StabilizerState.single(v).to_state_vector().isclose(StateVector(v), atol=ATOL)


def test_states_do_not_change():
    """Every operation returns a new state and leaves the old one as it was."""
    state = StabilizerState(3, [(0, 1), (1, 2)], [H, S, 0])
    before = (state.edges, state.cliffords)
    state.local_complement(1)
    state.apply(gates.CZ, [0, 2])
    state.project(1, [1, 0])
    state.insert(0, [1, 0])
    assert (state.edges, state.cliffords) == before
    assert repr(state) == "StabilizerState(3 qubits, 2 edges)"


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        (lambda: StabilizerState(0), InputError, "num_qubits"),
        (lambda: StabilizerState(2, [(0, 0)]), InputError, "distinct"),
        (lambda: StabilizerState(2, [(0, 2)]), InputError, r"\[0, 2\)"),
        (lambda: StabilizerState(2, [(0, 1), (1, 0)]), InputError, "different pairs"),
        (lambda: StabilizerState(3, [(0, 1, 2)]), InputError, "different pairs"),
        (lambda: StabilizerState(2, cliffords=[0]), InputError, "2 indices"),
        (lambda: StabilizerState(1, cliffords=[24]), InputError, r"\[0, 23\]"),
        (lambda: StabilizerState.plus(1).apply(gates.rz(0.3), [0]), InputError, "not a single-qubit Clifford"),
        (lambda: StabilizerState.plus(2).apply(np.kron(gates.S, gates.S), [0, 1]), InputError, "CZ, CX or SWAP"),
        (lambda: StabilizerState.plus(3).apply(np.eye(8), [0, 1, 2]), InputError, "CZ, CX or SWAP"),
        (lambda: StabilizerState.plus(2).project(0, gates.plane_state("XY", 0.3)), InputError, "eigenstates"),
        (lambda: StabilizerState.plus(2).project(0, [1, 0, 0]), ShapeError, "2 entries"),
        (lambda: StabilizerState.plus(2).insert(3, [1, 0]), InputError, "position"),
        (lambda: StabilizerState.plus(2).expectation({2: "X"}), InputError, "distinct indices"),
        (lambda: StabilizerState.plus(2).expectation({0: "I"}), InputError, "'X', 'Y' or 'Z'"),
        (lambda: StabilizerState.plus(21).to_state_vector(), InputError, "at most 20"),
    ],
)
def test_invalid_input(call, error, match):
    """Each invalid input raises the error that names what was expected."""
    with pytest.raises(error, match=match):
        call()


# ----------------------------------------------------------------------------- backend
def random_clifford_program(rng: np.random.Generator, n: int, length: int) -> ir.Program:
    """Random Clifford operations: gates, rotations by multiples of π/2 (some depending on an outcome), preparations
    and sampled Pauli measurements."""
    ops, live, labels = [], set(range(n)), []

    def angle():
        return float(rng.integers(-4, 5)) * math.pi / 2

    for _ in range(length):
        q = int(rng.integers(n))
        if q not in live:
            ops.append(op("qPlanar", q, plane=str(rng.choice(ir.PLANES)), angle=angle()))
            live.add(q)
            continue
        kind = int(rng.integers(6))
        others = sorted(live - {q})
        if kind <= 1 and others:
            name = str(rng.choice(["qCZ", "qCX", "qSWAP"]))
            ops.append(op(name, (q, int(rng.choice(others)))))
        elif kind == 2:
            ops.append(op("qClifford", q, index=int(rng.integers(24))))
        elif kind == 3:
            shift = math.pi * ref(labels[-1]) if labels else 0.0
            ops.append(op(str(rng.choice(["qRX", "qRY", "qRZ"])), q, theta=angle() + shift))
        elif kind == 4 and labels:
            ops.append(op(str(rng.choice(["qX", "qY", "qZ"])), q, power=ref(labels[-1])))
        elif kind == 5:
            labels.append(f"m{len(labels)}")
            ops.append(op("qMeasure", q, plane=str(rng.choice(ir.PLANES)), angle=angle(), label=labels[-1]))
            live.discard(q)
    return ir.Program(n, ops)


@pytest.mark.parametrize("seed", range(12))
def test_backend_matches_the_state_vector(seed):
    """Random Clifford programs with feed-forward: with the outcomes the stabiliser backend sampled, the state vector
    gives the same probabilities and the same final state."""
    rng = np.random.default_rng(4700 + seed)
    program = random_clifford_program(rng, 5, 60)
    result = backends.run(program, "stabilizer", rng=rng)
    expected = backends.run(program, "statevector", outcomes={o.label: int(o.value) for o in result.outcomes})
    assert result.backend == "stabilizer" and result.modes == expected.modes
    assert all(o.density in (0.5, 1.0) for o in result.outcomes)
    densities = [(a.density, b.density) for a, b in zip(result.outcomes, expected.outcomes, strict=True)]
    assert all(abs(a - b) < ATOL for a, b in densities)
    if expected.state is None:
        assert result.state is None
    else:
        assert result.state.to_state_vector().isclose(expected.state, atol=ATOL)


def test_teleportation_along_a_chain_of_300_qubits():
    """``|0⟩`` teleported through 299 ``X`` measurements, all 300 qubits entangled first, with the correction of each
    step applied to the next qubit (``X^m``) and carried (``Z^m`` is the next ``X`` outcome): the last qubit is
    ``H^{299}|0⟩ = |+⟩`` for the sampled outcomes."""
    n = 300
    ops = [op("qPlus", q) for q in range(1, n)] + [op("qCZ", (q, q + 1)) for q in range(n - 1)]
    ops += [op("qMeasure", q, label=f"m{q}") for q in range(n - 1)]
    # each step applies X^m H: an X^m met by an odd number of later H is a Z, by an even number an X
    ops += [op("qX", n - 1, power=sum(ref(f"m{q}") for q in range(n - 2, -1, -2)))]
    ops += [op("qZ", n - 1, power=sum(ref(f"m{q}") for q in range(n - 3, -1, -2)))]
    result = backends.run(ir.Program(n, ops), rng=np.random.default_rng(5))
    assert result.backend == "stabilizer"  # the only one that can hold 300 qubits
    assert {o.value for o in result.outcomes} == {0, 1}
    assert result.state.isclose(StabilizerState.plus(1))


def test_backend_refuses_what_is_not_clifford():
    """An angle that is not a multiple of π/2 is refused before the run, or during it when it depends on an outcome;
    so are channels, an impossible outcome and the preparation of an entangled qubit."""
    with pytest.raises(InputError, match=r"operation 1 \(qRZ\): its angle 0.3 is not a multiple"):
        backends.run(ir.Program(1, [op("qH", 0), op("qRZ", 0, theta=0.3)]), "stabilizer")
    with pytest.raises(InputError, match=r"stabilizer cannot run operation 21 \(qMeasure\): its angle 0.3"):
        backends.run(ir.Program(21, [op("qH", q) for q in range(21)] + [op("qMeasure", 0, angle=0.3, outcome=0)]))
    adaptive = [op("qMeasure", 0, outcome=1, label="m"), op("qRX", 1, theta=0.3 * ref("m"))]
    with pytest.raises(InputError, match=r"operation 1 \(qRX\): its angle 0.3"):
        backends.run(ir.Program(2, adaptive), "stabilizer")
    with pytest.raises(InputError, match="qDephasing"):
        backends.run(ir.Program(1, [op("qDephasing", 0, p=0.1)]), "stabilizer")
    with pytest.raises(InputError, match="qRZZ"):
        backends.run(ir.Program(2, [op("qRZZ", (0, 1), theta=math.pi / 2)]), "stabilizer")
    with pytest.raises(InputError, match="probability 0"):
        backends.run(ir.Program(1, [op("qMeasure", 0, plane="XZ", outcome=1)]), "stabilizer")
    bell = [op("qPlus", 0), op("qCX", (0, 1)), op("qZero", 0)]
    with pytest.raises(InputError, match="entangled"):
        backends.run(ir.Program(2, bell), "stabilizer")
    product = backends.run(ir.Program(2, [op("qPlus", 0), op("qH", 1), op("qZero", 1)]), "stabilizer")
    assert product.state.stabilizers() == ("+XI", "+IZ")


def test_quarter_turns():
    """Multiples of π/2 are recognised within round-off and nothing else is."""
    assert [gates.quarter_turns(k * math.pi / 2) for k in range(-5, 6)] == list(range(-5, 6))
    assert gates.quarter_turns(math.pi / 4) is None and gates.quarter_turns(1e-11) is None
    assert gates.quarter_turns(1e-13) == 0
