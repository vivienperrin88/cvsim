"""Qubit circuits (roadmap Q5): gates, transpilation to patterns, the circuit of a flow, OpenQASM 3.

Independent references: the dense oracle (:mod:`qassian.reference.qubit_dense`), which builds each gate from its
definition and embeds it entry by entry; the pattern oracle of ``qubit_pattern_cases``, which runs every
branch of a pattern from the definitions of its commands; closed forms for the node counts; a hand-written
OpenQASM text (qiskit reads the exported text in ``contract/test_contract_qubit_circuits.py``).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from qubit_circuit_cases import (
    GATES,
    ROTATIONS,
    oracle_unitary,
    output_state,
    random_gate,
    random_preparation,
    random_qubit_circuit,
)
from qubit_pattern_cases import every_branch

from qassian import backends, ir
from qassian.errors import InputError
from qassian.ir import Parameter, op
from qassian.mbqc import (
    OpenGraph,
    QubitCircuit,
    QubitFlow,
    circuit_of_flow,
    flow_of_pattern,
    qubit_causal_flow,
    remove_pauli_measurements,
    to_qasm3,
    transpile_qubits,
)
from qassian.mbqc.graphs import Graph
from qassian.mbqc.qubit_patterns import E, M, N

TOL = 1e-11  # round-off of a few hundred products of order-1 numbers
T = math.pi / 4
#: One gate of each kind, its qubits in no particular order.
SAMPLES = [
    *(op(name, 1) for name in ("qX", "qY", "qZ", "qH", "qS", "qSDG")), op("qX", 0, power=2),
    *(op(name, 1, theta=0.7) for name in ("qRX", "qRY", "qRZ")), *(op("qClifford", 2, index=k) for k in range(24)),
    op("qCZ", (2, 0)), op("qCX", (2, 0)), op("qCX", (0, 1)), op("qSWAP", (2, 0)), op("qRZZ", (2, 0), theta=-1.1),
    op("qCCX", (2, 0, 1)), op("qCCX", (0, 1, 2)),
]  # fmt: skip


def same_up_to_phase(U: np.ndarray, V: np.ndarray) -> bool:
    """Whether ``U = e^{iφ} V`` for two unitaries or two unit vectors: ``|tr U†V|`` is as large as it can be."""
    size = 1 if U.ndim == 1 else len(U)
    return abs(abs(np.vdot(U, V)) / size - 1) < TOL


# ----------------------------------------------------------------------------- the circuit
@pytest.mark.parametrize("gate", SAMPLES, ids=repr)
def test_each_gate_is_its_definition(gate):
    """The matrix of a one-gate circuit on three qubits is the oracle's, phase included, in the order of the gate's
    qubits."""
    c = QubitCircuit(3, [gate])
    assert np.allclose(c.unitary(), oracle_unitary(c), rtol=0, atol=TOL)


@pytest.mark.parametrize("seed", range(6))
def test_random_circuits_multiply_their_gates(seed):
    """The matrix of a random circuit of every gate is the oracle's product, and the program of the circuit applies it
    to the state prepared by the inputs."""
    rng = np.random.default_rng([85, seed])
    c = random_qubit_circuit(rng, 3, 25)
    U = oracle_unitary(c)
    assert np.allclose(c.unitary(), U, rtol=0, atol=TOL)
    prepare = random_preparation(rng, 3)
    start = backends.run(ir.Program(3, prepare), "statevector").state.vector
    program = c.to_program(prepare)
    assert [m.name for m in program.modes] == ["c0", "c1", "c2"] and list(program.ops) == [*prepare, *c.gates]
    assert np.allclose(backends.run(program, "statevector").state.vector, U @ start, rtol=0, atol=TOL)


def test_a_circuit_is_a_value():
    """Circuits are extended by ``>>`` without changing, compared by their gates, and never equal to a circuit of modes;
    parameters are listed, bound in part, and replaced by expressions."""
    t, u = Parameter("t"), Parameter("u")
    c = QubitCircuit(2, [op("qH", 0), op("qRZZ", (0, 1), theta=t - 2 * u)])
    d = c >> op("qRX", 1, theta=u)
    assert (len(c), len(d), list(d)[:2], d.num_qubits) == (2, 3, list(c.gates), 2)
    assert c != d and c == QubitCircuit(2, c.gates) and c != QubitCircuit(3, c.gates) and c != "circuit"
    assert repr(d) == "QubitCircuit(qubits=2, gates=3)" and d.parameters == {"t", "u"}
    assert d.bind(u=0.5).gates[1:] == (op("qRZZ", (0, 1), theta=t - 1), op("qRX", 1, theta=0.5))
    assert d.bind({"t": 2 * u}).parameters == {"u"}


# ----------------------------------------------------------------------------- transpilation
@pytest.mark.parametrize("gate", SAMPLES, ids=repr)
def test_each_gate_has_its_pattern(gate):
    """The pattern of one gate, on three random inputs and for three random branches, gives the oracle's output up to a
    phase, each qubit on its output node."""
    rng = np.random.default_rng(86)
    c = QubitCircuit(3, [gate])
    pattern, outputs = transpile_qubits(c)
    prepare = random_preparation(rng, 3)
    expected = oracle_unitary(c) @ backends.run(ir.Program(3, prepare), "statevector").state.vector
    for _ in range(3):
        assert same_up_to_phase(output_state(pattern, outputs, prepare, rng), expected)


@pytest.mark.parametrize("seed", range(12))
def test_every_branch_gives_the_circuit(seed):
    """On every branch of the pattern of a small random circuit, run by the pattern oracle on random inputs, the output
    is the circuit's, and all branches have the same probability ``2^−m``."""
    rng = np.random.default_rng([87, seed])
    names = tuple(x for x in GATES if x != "qCCX")  # its 14 measurements make too many branches for the oracle
    while True:  # at most 2^8 branches
        c = random_qubit_circuit(rng, 2, 5, names)
        pattern, outputs = transpile_qubits(c)
        if 2 <= len(pattern.measured) <= 8:
            break
    states = {k: rng.normal(size=2) + 1j * rng.normal(size=2) for k in range(2)}
    states = {k: v / np.linalg.norm(v) for k, v in states.items()}
    expected = (oracle_unitary(c) @ np.kron(states[0], states[1])).reshape(2, 2)
    if outputs[0] > outputs[1]:
        expected = expected.T
    for _, p, state in every_branch(pattern, states):
        assert p == pytest.approx(0.5 ** len(pattern.measured), rel=0, abs=1e-12)
        assert same_up_to_phase(state, expected.reshape(-1))


@pytest.mark.parametrize("seed", range(8))
def test_long_circuits(seed):
    """Patterns of 40 random gates on four qubits (about 100 measurements) hold at most five nodes at once and give the
    oracle's output, also in standard form with few nodes alive."""
    rng = np.random.default_rng([88, seed])
    c = random_qubit_circuit(rng, 4, 40)
    pattern, outputs = transpile_qubits(c)
    prepare = random_preparation(rng, 4)
    expected = oracle_unitary(c) @ backends.run(ir.Program(4, prepare), "statevector").state.vector
    assert pattern.max_space() <= 5
    assert same_up_to_phase(output_state(pattern, outputs, prepare, rng), expected)
    reordered = pattern.standardize().minimize_space()
    if reordered.max_space() <= 12:
        assert same_up_to_phase(output_state(reordered, outputs, prepare, rng), expected)


def test_node_counts():
    """Ancillas of each gate, counted by hand from the decompositions into J and CZ with the merging rules."""

    def ancillas(*gates: ir.Op) -> int:
        return len(transpile_qubits(QubitCircuit(3, gates)).pattern.measured)

    h, rz, rx = op("qH", 0), op("qRZ", 0, theta=0.3), op("qRX", 0, theta=0.4)
    assert [ancillas(g) for g in (h, rz, rx, op("qRY", 0, theta=0.5), op("qS", 0), op("qX", 0))] == [1, 2, 2, 4, 2, 2]
    assert ancillas() == ancillas(op("qCZ", (0, 1))) == ancillas(op("qSWAP", (0, 1))) == ancillas(op("qX", 0, power=2))
    assert ancillas() == 0 and ancillas(op("qCX", (0, 1))) == 2 and ancillas(op("qRZZ", (0, 1), theta=0.1)) == 4
    assert ancillas(op("qCCX", (0, 1, 2))) == 14
    # merging: H H = I, RZ RZ is one rotation, RZ(a) RZ(−a) = I, RZ RX RZ takes four nodes
    assert ancillas(h, h) == 0 and ancillas(rz, rz) == 2 and ancillas(rz, op("qRZ", 0, theta=-0.3)) == 0
    assert ancillas(rz, rx, rz) == ancillas(rz, rx, rz, rx) == 4 and ancillas(rz, rx, rz, rx, rz) == 6
    # RZ waits behind a CZ and merges with the next one; H does not commute with CZ
    cz = op("qCZ", (0, 1))
    assert ancillas(rz, cz, rz) == 2 and ancillas(h, cz, h) == 2 and ancillas(rz, cz, cz, op("qRZ", 0, theta=-0.3)) == 0


def test_pattern_of_one_rotation():
    """``RZ(α)`` is the two-step wire measured at ``−α`` then 0, each correction right after its measurement."""
    pattern, outputs = transpile_qubits(QubitCircuit(1, [op("qRZ", 0, theta=0.5)]))
    assert str(pattern) == "N1 E0,1 M0(XY, -0.5) X1{0} N2 E1,2 M1(XY, 0) X2{1}" and outputs == (2,)


def test_swap_moves_the_output_only():
    """A SWAP gives no command; the outputs tell where each qubit is, also between other gates."""
    pattern, outputs = transpile_qubits(QubitCircuit(2, [op("qSWAP", (0, 1))]))
    assert pattern.commands == () and outputs == (1, 0)
    _, outputs = transpile_qubits(QubitCircuit(2, [op("qH", 0), op("qSWAP", (0, 1)), op("qH", 0)]))
    assert outputs == (2, 3)  # the H still waiting on qubit 0 moves with it to qubit 1, which is emitted second


@pytest.mark.parametrize("seed", range(6))
def test_parameters_are_bound_after_transpilation(seed):
    """A circuit whose rotations all have free angles is transpiled once: the pattern bound to the numbers, and the
    pattern left by the removal of its Pauli measurements, both run the bound circuit."""
    rng = np.random.default_rng([89, seed])
    gates, values = [], {}
    for k in range(12):
        g = random_gate(rng, 3)
        if g.name in ROTATIONS:
            values[f"a{k}"] = float(rng.uniform(-3, 3))
            g = op(g.name, g.modes, theta=0.5 * Parameter(f"a{k}") + 0.2)
        gates.append(g)
    c = QubitCircuit(3, gates)
    pattern, outputs = transpile_qubits(c)
    assert pattern.parameters == c.parameters == set(values)
    prepare = random_preparation(rng, 3)
    bound = c.bind(values)
    expected = oracle_unitary(bound) @ backends.run(ir.Program(3, prepare), "statevector").state.vector
    assert same_up_to_phase(output_state(pattern.bind(values), outputs, prepare, rng), expected)
    small = remove_pauli_measurements(pattern).pattern
    assert len(small.measured) < len(pattern.measured)
    small = small.bind(values).minimize_space()
    assert same_up_to_phase(output_state(small, outputs, prepare, rng), expected)


def test_parameters_that_cancel_leave_the_pattern():
    """``RZ(t) RZ(1 − t)`` is one rotation by 1, with no parameter left and no measurement more."""
    t = Parameter("t")
    c = QubitCircuit(1, [op("qRZ", 0, theta=t), op("qRZ", 0, theta=1 - t)])
    assert transpile_qubits(c) == transpile_qubits(QubitCircuit(1, [op("qRZ", 0, theta=1.0)]))


# ----------------------------------------------------------------------------- back from a flow
@pytest.mark.parametrize("seed", range(8))
def test_the_flow_of_a_transpiled_circuit_gives_it_back(seed):
    """The pattern of a circuit has a causal flow, whose circuit starts on the inputs, ends on the outputs, has the same
    matrix up to a phase once its qubits are put where the SWAPs left them, and transpiles to no more measurements."""
    rng = np.random.default_rng([90, seed])
    c = random_qubit_circuit(rng, 3, 15)
    pattern, outputs = transpile_qubits(c)
    flow = flow_of_pattern(pattern)
    assert flow is not None and flow.is_causal
    back = circuit_of_flow(flow, pattern.measurements)
    assert back.starts == (0, 1, 2) and sorted(back.ends) == sorted(outputs)
    assert {g.name for g in back.circuit} <= {"qRZ", "qH", "qCZ"}
    axes = [back.ends.index(node) for node in outputs]
    U = back.circuit.unitary().reshape((2,) * 3 + (8,)).transpose([*axes, 3]).reshape(8, 8)
    assert same_up_to_phase(U, oracle_unitary(c))
    again = transpile_qubits(back.circuit).pattern
    assert len(again.measured) <= len(pattern.measured)


@pytest.mark.parametrize("seed", range(12))
def test_the_circuit_of_a_random_causal_flow(seed):
    """For random open graphs with a causal flow, prepared nodes and fewer inputs than outputs, the circuit started in
    ``|+⟩`` on the prepared starts gives the output of the flow's pattern, run by the pattern oracle on one branch."""
    rng = np.random.default_rng([91, seed])
    while True:
        n = 7
        edges = [(a, b) for a in range(n) for b in range(a) if rng.random() < 0.35]
        inputs = sorted(int(x) for x in rng.choice(n, size=int(rng.integers(0, 3)), replace=False))
        outputs = sorted(int(x) for x in rng.choice(n, size=3, replace=False))
        og = OpenGraph(Graph.from_edges(n, edges), inputs, outputs)
        flow = qubit_causal_flow(og)
        if flow is not None and edges:
            break
    angles = {u: ("XY", float(rng.uniform(-3, 3))) for u in og.measured}
    circuit, starts, ends = circuit_of_flow(flow, angles)
    assert sorted(ends) == outputs and starts[: len(inputs)] == tuple(inputs)
    plus = [op("qPlus", k) for k in range(len(starts))]
    state = backends.run(circuit.to_program(plus), "statevector").state.vector
    _, _, expected = next(every_branch(flow.to_pattern(angles)))
    order = [ends.index(x) for x in outputs]
    assert same_up_to_phase(state.reshape((2,) * 3).transpose(order).reshape(-1), expected)


def test_the_circuit_of_a_flow_keeps_parameters_and_refuses_the_rest():
    """Free angles go through; a measurement left out is at angle 0; a flow that is not causal is refused."""
    t = Parameter("t")
    og = OpenGraph(Graph.from_edges(3, [(0, 1), (1, 2)]), [0], [2])
    flow = QubitFlow(og, {0: {1}, 1: {2}})
    back = circuit_of_flow(flow, {0: ("XY", t)})
    assert back.circuit == QubitCircuit(1, [op("qRZ", 0, theta=-t), op("qH", 0), op("qH", 0)])
    planar = QubitFlow(OpenGraph(Graph.from_edges(2, [(0, 1)]), [], [1]), {0: {0}}, {0: "YZ"})
    with pytest.raises(InputError, match="only a causal flow"):
        circuit_of_flow(planar)


# ----------------------------------------------------------------------------- OpenQASM 3
def test_qasm_text():
    """The exported text of a circuit with every kind of statement, written by hand."""
    w, v = Parameter("w"), Parameter("v")
    c = QubitCircuit(
        3,
        [
            op("qH", 0), op("qSDG", 2), op("qX", 1, power=3), op("qZ", 1, power=0), op("qClifford", 0, index=7),
            op("qRX", 1, theta=0.1), op("qRZ", 0, theta=w), op("qRY", 0, theta=1.2 - w / 2 + v),
            op("qCX", (2, 0)), op("qRZZ", (0, 2), theta=2 * w), op("qSWAP", (0, 1)), op("qCCX", (2, 0, 1)),
            op("qClifford", 1, index=0),
        ],
    )  # fmt: skip
    assert (
        to_qasm3(c)
        == """OPENQASM 3.0;
include "stdgates.inc";
gate rzz(theta) a, b {
  cx a, b;
  rz(theta) b;
  cx a, b;
}
input float[64] v;
input float[64] w;
qubit[3] q;
h q[0];
sdg q[2];
x q[1];
id q[1];
sdg q[0];
h q[0];
sdg q[0];
rx(0.1) q[1];
rz(w) q[0];
ry(1.0*v + -0.5*w + 1.2) q[0];
cx q[2], q[0];
rzz(2.0*w) q[0], q[2];
swap q[0], q[1];
ccx q[2], q[0], q[1];
id q[1];
"""
    )


def test_qasm_reserved_names():
    """A parameter named like a gate, a keyword or the register is refused, and renaming it by ``bind`` is enough."""
    c = QubitCircuit(1, [op("qRZ", 0, theta=Parameter("t")), op("qRX", 0, theta=Parameter("input"))])
    with pytest.raises(InputError, match=r"\['input', 't'\] are already used in OpenQASM 3"):
        to_qasm3(c)
    renamed = c.bind({"t": Parameter("theta"), "input": Parameter("phi")})
    assert "rz(theta) q[0];" in to_qasm3(renamed)


# ----------------------------------------------------------------------------- errors
@pytest.mark.parametrize(
    "call, match",
    [
        (lambda: QubitCircuit(0), "num_qubits"),
        (lambda: QubitCircuit(1, [op("R", 0, theta=0.1)]), "gate 0 must be an ir.op among"),
        (lambda: QubitCircuit(1, [op("qPlus", 0)]), "gate 0 must be an ir.op among"),
        (lambda: QubitCircuit(1, [op("qH", 1)]), r"gate 0 \(qH\) acts on qubits \[1\], the circuit has 1"),
        (lambda: QubitCircuit(1, [op("qX", 0, power=ir.ref("m"))]), "depends on measurement outcomes"),
        (lambda: QubitCircuit(1, [op("qX", 0, power=Parameter("k"))]), "only the angle of a rotation"),
        (lambda: QubitCircuit(1, [op("qRZ", 0, theta=Parameter("t"))]).unitary(), r"bind the free parameters \['t'\]"),
        (lambda: QubitCircuit(1, [op("qRZ", 0, theta=Parameter("t"))]).bind(u=1.0), r"no free parameter\(s\) \['u'\]"),
        (lambda: QubitCircuit(1).to_program([op("qMeasure", 0)]), "inputs must be preparations or gates"),
    ],
)  # fmt: skip
def test_invalid(call, match):
    """A gate that is not a qubit gate, a qubit out of range, an outcome or a free parameter where none is allowed,
    and an unbound matrix raise InputError saying what was received."""
    with pytest.raises(InputError, match=match):
        call()


def test_pattern_commands_are_only_wires():
    """A transpiled pattern prepares every ancilla in ``|+⟩`` and measures only in the ``XY`` plane without domains."""
    pattern = transpile_qubits(random_qubit_circuit(np.random.default_rng(92), 3, 20)).pattern
    assert all(c == N(c.node) for c in pattern.commands if isinstance(c, N))
    assert all(c == M(c.node, "XY", c.angle) for c in pattern.commands if isinstance(c, M))
    assert sum(isinstance(c, E) for c in pattern.commands) >= len(pattern.measured)
