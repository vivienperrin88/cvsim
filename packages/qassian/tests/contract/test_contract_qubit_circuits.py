"""Contract: Q5 qubit circuits against graphix 0.4.1 and, for the OpenQASM 3 text, qiskit 2.6.3 (extra ``compare``).

Convention map (CONVENTIONS.md, "Qubit circuits"; the Q1 map of ``test_contract_qubit.py`` holds):

* gates: ``qX`` … ``qCCX`` are graphix's ``x`` … ``ccx``; angles in radians here, in units of ``π`` there; a Clifford is
  written as the gates of its word; the control of ``qCX`` and of ``cnot`` comes first;
* states: graphix's circuits and patterns start in ``|+…+⟩``, so the programs here are given ``qPlus``; qubit 0 is the
  most significant bit in both;
* qiskit: qubit 0 is the least significant bit, so its matrices are those of the circuit with the qubits reversed
  (``reverse_bits``).

Tolerances: 1e-10 for overlaps after up to about 200 operations; 1e-12 for angles read from text.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from harness import to_graphix
from qubit_circuit_cases import ROTATIONS, random_gate, random_qubit_circuit

from qassian import backends
from qassian.ir import Parameter, op
from qassian.mbqc import QubitCircuit, to_qasm3, transpile_qubits
from qassian.qubit import clifford

TOL = 1e-10
_GRAPHIX = {
    "qX": "x", "qY": "y", "qZ": "z", "qH": "h", "qS": "s", "qSDG": "sdg", "qRX": "rx", "qRY": "ry", "qRZ": "rz",
    "qCZ": "cz", "qCX": "cnot", "qSWAP": "swap", "qRZZ": "rzz", "qCCX": "ccx",
}  # fmt: skip


def graphix_circuit(circuit: QubitCircuit):
    """The same gates in a graphix ``Circuit``."""
    from graphix import Circuit

    c = Circuit(circuit.num_qubits)
    for g in circuit:
        if g.name == "qClifford":
            for letter in reversed(clifford.WORDS[g.params["index"]]):
                getattr(c, letter.lower())(g.modes[0])
        elif g.name in ROTATIONS:
            getattr(c, _GRAPHIX[g.name])(*g.modes, g.params["theta"] / math.pi)
        else:
            getattr(c, _GRAPHIX[g.name])(*g.modes)
    return c


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    return abs(np.vdot(np.asarray(a).reshape(-1), np.asarray(b).reshape(-1)))


@pytest.mark.graphix
@pytest.mark.parametrize("seed", range(8))
def test_circuits_have_the_same_output(seed):
    """A random circuit of every gate on ``|+++⟩`` gives graphix's state vector up to a phase."""
    c = random_qubit_circuit(np.random.default_rng([93, seed]), 3, 25)
    ours = backends.run(c.to_program([op("qPlus", k) for k in range(3)]), "statevector").state.vector
    theirs = graphix_circuit(c).simulate().state.psi
    assert overlap(ours, theirs) == pytest.approx(1.0, rel=0, abs=TOL)


@pytest.mark.graphix
@pytest.mark.parametrize("seed", range(6))
def test_our_pattern_in_graphix(seed):
    """The pattern transpiled here, run by graphix's own simulator on a random branch, gives the output of graphix's
    circuit, each qubit read on its output node."""
    rng = np.random.default_rng([94, seed])
    c = random_qubit_circuit(rng, 3, 12)
    pattern, outputs = transpile_qubits(c)
    state = to_graphix(pattern).simulate(rng=rng, optimized=False).psi
    axes = [sorted(outputs).index(node) for node in outputs]
    theirs = graphix_circuit(c).simulate().state.psi
    assert overlap(np.asarray(state).reshape((2,) * 3).transpose(axes), theirs) == pytest.approx(1.0, rel=0, abs=TOL)


@pytest.mark.graphix
def test_patterns_are_not_longer_than_graphix():
    """Both transpilers write J and CZ; ours merges rotations and lets RZ pass a CZ, so it never measures more nodes
    on 30 random circuits, and a CCX takes 14 ancillas against 30."""
    rng = np.random.default_rng(95)
    for _ in range(30):
        c = random_qubit_circuit(rng, 3, 10)
        assert len(transpile_qubits(c).pattern.measured) <= graphix_circuit(c).transpile().pattern.n_node - 3
    ccx = QubitCircuit(3, [op("qCCX", (0, 1, 2))])
    assert len(transpile_qubits(ccx).pattern.measured) == 14
    assert graphix_circuit(ccx).transpile().pattern.n_node - 3 == 30


# ----------------------------------------------------------------------------- OpenQASM 3
def read(text: str):
    """The exported text as a qiskit circuit."""
    from qiskit import qasm3

    return qasm3.loads(text)


def matrix(circuit) -> np.ndarray:
    """The matrix of a qiskit circuit with qubit 0 the most significant bit."""
    from qiskit.quantum_info import Operator

    return Operator(circuit.reverse_bits()).data


@pytest.mark.qiskit
@pytest.mark.parametrize("seed", range(8))
def test_qiskit_reads_the_same_circuit(seed):
    """qiskit reads the text of a random circuit of every gate as the same matrix, global phase included."""
    c = random_qubit_circuit(np.random.default_rng([96, seed]), 3, 25)
    assert np.allclose(matrix(read(to_qasm3(c))), c.unitary(), rtol=0, atol=TOL)


@pytest.mark.qiskit
def test_qiskit_reads_the_parameters():
    """Free angles and their expressions are qiskit parameters of the same names, and binding them in qiskit or here
    gives the same matrix."""
    rng = np.random.default_rng(97)
    w, theta = Parameter("w"), Parameter("theta")
    gates = []
    for angle in (w, -w / 3 + 0.1, w - 2 * theta, theta + 1e-7, 2 * theta, -theta):
        g = random_gate(rng, 3, ROTATIONS)
        gates += [op(g.name, g.modes, theta=angle), random_gate(rng, 3, ("qH", "qCX", "qCCX"))]
    c = QubitCircuit(3, gates)
    circuit = read(to_qasm3(c))
    assert {p.name for p in circuit.parameters} == {"w", "theta"} == c.parameters
    values = {"w": 0.83, "theta": -1.37}
    bound = circuit.assign_parameters({p: values[p.name] for p in circuit.parameters})
    assert np.allclose(matrix(bound), c.bind(values).unitary(), rtol=0, atol=TOL)


@pytest.mark.qiskit
@pytest.mark.graphix
def test_graphix_writes_the_same_circuit():
    """graphix's OpenQASM text of the same gates, read by qiskit, has the same matrix as ours, up to a phase."""
    from graphix.qasm3_exporter import circuit_to_qasm3

    c = random_qubit_circuit(np.random.default_rng(98), 3, 25)
    U = matrix(read(circuit_to_qasm3(graphix_circuit(c))))
    assert abs(np.vdot(U, c.unitary())) / 8 == pytest.approx(1.0, rel=0, abs=TOL)


@pytest.mark.qiskit
def test_reserved_names_are_refused_by_qiskit_too():
    """Names that the export refuses because they are gates or keywords make qiskit fail on the same text: the list is
    needed."""
    from openqasm3.parser import QASM3ParsingError
    from qiskit.qasm3 import QASM3ImporterError

    text = to_qasm3(QubitCircuit(1, [op("qRZ", 0, theta=Parameter("omega"))]))
    assert len(read(text).parameters) == 1
    for name in ("t", "q", "gate", "input", "euler"):
        with pytest.raises((QASM3ImporterError, QASM3ParsingError)):
            read(text.replace("omega", name))
