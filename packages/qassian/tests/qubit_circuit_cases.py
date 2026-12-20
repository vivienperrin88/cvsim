"""Shared cases for the qubit-circuit tests (roadmap Q5): oracle matrices of gates and circuits, random circuits."""

from __future__ import annotations

import math

import numpy as np

from qassian import backends, ir
from qassian.ir import op
from qassian.mbqc.qubit_circuits import GATES, QubitCircuit
from qassian.mbqc.qubit_patterns import QubitPattern, to_program
from qassian.qubit import clifford
from qassian.reference import qubit_dense as dense

ROTATIONS = ("qRX", "qRY", "qRZ", "qRZZ")
WIRES = {"qCZ": 2, "qCX": 2, "qSWAP": 2, "qRZZ": 2, "qCCX": 3}


def oracle_matrix(g: ir.Op) -> np.ndarray:
    """The matrix of a gate from the oracle's definitions, a Clifford from its word."""
    if g.name == "qClifford":
        m = np.eye(2, dtype=complex)
        for letter in clifford.WORDS[g.params["index"]]:
            m = m @ dense.gate(letter)
        return m
    if g.name in ("qX", "qY", "qZ") and g.params["power"] % 2 == 0:
        return dense.gate("I")
    return dense.gate(g.name[1:], **({"theta": g.params["theta"]} if g.name in ROTATIONS else {}))


def oracle_unitary(circuit: QubitCircuit) -> np.ndarray:
    """The matrix of a circuit as the product of the oracle's embedded gates."""
    U = np.eye(2**circuit.num_qubits, dtype=complex)
    for g in circuit:
        U = dense.embed(oracle_matrix(g), list(g.modes), circuit.num_qubits) @ U
    return U


def random_gate(rng: np.random.Generator, n: int, names: tuple[str, ...] = GATES) -> ir.Op:
    """A random gate of ``names`` that fits on ``n`` qubits; angles uniform in (−π, π), or a multiple of π/2 one time
    in four."""
    name = str(rng.choice([x for x in names if WIRES.get(x, 1) <= n]))
    qubits = [int(q) for q in rng.choice(n, size=WIRES.get(name, 1), replace=False)]
    if name in ROTATIONS:
        turn = float(rng.integers(-2, 3)) * math.pi / 2
        return op(name, qubits, theta=turn if rng.random() < 0.25 else float(rng.uniform(-math.pi, math.pi)))
    if name == "qClifford":
        return op(name, qubits, index=int(rng.integers(24)))
    return op(name, qubits)


def random_qubit_circuit(rng: np.random.Generator, n: int, length: int, names: tuple[str, ...] = GATES) -> QubitCircuit:
    """``length`` random gates of ``names`` on ``n`` qubits."""
    return QubitCircuit(n, [random_gate(rng, n, names) for _ in range(length)])


def random_preparation(rng: np.random.Generator, n: int) -> list[ir.Op]:
    """A random state on each of qubits ``0 … n−1``: two circuits that agree on it up to one phase are the same, but for
    a set of such states of measure zero."""
    angles = rng.uniform(0.3, 2.8, size=(n, 2))
    return [
        o
        for k, (a, b) in enumerate(angles)
        for o in (op("qPlanar", k, plane="XZ", angle=float(a)), op("qRZ", k, theta=float(b)))
    ]


def output_state(
    pattern: QubitPattern, outputs: tuple[int, ...], inputs: list[ir.Op], rng: np.random.Generator
) -> np.ndarray:
    """The output of one random branch of ``pattern``, qubit ``k`` being the one on node ``outputs[k]``."""
    vector = backends.run(to_program(pattern, inputs), "statevector", rng=rng).state.vector
    axes = [sorted(outputs).index(node) for node in outputs]
    return vector.reshape((2,) * len(outputs)).transpose(axes).reshape(-1)
