"""Shared cases for the qubit-pattern tests (roadmap Q2): a dense pattern oracle and random runnable patterns.

The oracle runs a pattern from the definitions of its commands with
:mod:`qassian.reference.qubit_dense` alone (Cliffords built from graphix's words with the oracle's own
gates), one branch at a time; it never uses the lowering or the backends under test.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from qassian.mbqc.qubit_patterns import C, E, M, N, QubitPattern, X, Z
from qassian.qubit import clifford
from qassian.reference import qubit_dense as dense

PLANES = ("XY", "YZ", "XZ")
#: The Cliffords that keep Z up to its sign: they may come before an E.
KEEP_Z = tuple(k for k in range(24) if clifford.PAULI_IMAGE[k]["Z"][1] == "Z")


def oracle_clifford(index: int) -> np.ndarray:
    """``CLIFFORDS[index]`` as the product of graphix's word, with the oracle's gates."""
    m = np.eye(2, dtype=complex)
    for letter in clifford.WORDS[index]:
        m = m @ dense.gate(letter)
    return m


def oracle_plane_state(plane: str, angle: float) -> np.ndarray:
    """The ``+1`` eigenvector of the plane observable, from ``eigh``."""
    _, vectors = np.linalg.eigh(dense.plane_observable(plane, angle))
    return vectors[:, 1]


def oracle_branch(
    pattern: QubitPattern, bits: dict[int, int], inputs: dict[int, np.ndarray] | None = None
) -> tuple[float, np.ndarray | None]:
    """Probability and normalised output state (outputs in increasing order) of one branch, from the definitions."""
    plus = oracle_plane_state("XY", 0.0)
    live = sorted(pattern.inputs)
    psi: np.ndarray | None = None
    for n in live:
        single = (inputs or {}).get(n, plus)
        psi = single.astype(complex) if psi is None else np.kron(psi, single)
    probability = 1.0

    def parity(domain: frozenset[int]) -> int:
        return sum(bits[j] for j in domain) % 2

    for c in pattern.commands:
        if isinstance(c, N):
            position = sum(x < c.node for x in live)
            single = oracle_plane_state(c.plane, c.angle)
            psi = single if psi is None else dense.prepare(psi, position, single)
            live.insert(position, c.node)
            continue
        assert psi is not None
        if isinstance(c, E):
            psi = dense.apply(psi, dense.gate("CZ"), [live.index(c.i), live.index(c.j)])
        elif isinstance(c, C):
            psi = dense.apply(psi, oracle_clifford(c.index), [live.index(c.node)])
        elif isinstance(c, (X, Z)):
            if parity(c.domain):
                psi = dense.apply(psi, dense.gate(type(c).__name__), [live.index(c.node)])
        else:
            q = live.index(c.node)
            if parity(c.s_domain):
                psi = dense.apply(psi, dense.gate("X"), [q])
            if parity(c.t_domain):
                psi = dense.apply(psi, dense.gate("Z"), [q])
            p, rest = dense.measure(psi, q, c.plane, c.angle, bits[c.node])
            probability *= p
            live.remove(c.node)
            if p < 1e-14:
                return 0.0, None
            psi = rest
    return probability, psi


def every_branch(pattern: QubitPattern, inputs: dict[int, np.ndarray] | None = None):
    """``(bits, probability, state)`` for every outcome string of ``pattern``, impossible ones included."""
    for values in itertools.product((0, 1), repeat=len(pattern.measured)):
        bits = dict(zip(pattern.measured, values, strict=True))
        yield (bits, *oracle_branch(pattern, bits, inputs))


def same_up_to_phase(a: np.ndarray | None, b: np.ndarray | None, atol: float = 1e-10) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(abs(np.vdot(a, b)) - 1.0) < atol


# ----------------------------------------------------------------------------- random patterns
def random_pattern(rng: np.random.Generator, num_inputs: int, length: int, any_clifford: bool = True) -> QubitPattern:
    """A runnable pattern of ``length`` random commands (at most 6 nodes alive), domains among earlier measurements."""
    inputs = list(range(num_inputs))
    live, measured, commands = list(inputs), [], []
    next_node = num_inputs
    choices = ("N", "E", "M", "X", "Z", "C")
    while len(commands) < length:
        kind = choices[rng.integers(len(choices))]
        if kind == "N" and len(live) < 6:
            plane, angle = PLANES[rng.integers(3)], float(rng.uniform(-math.pi, math.pi))
            commands.append(N(next_node) if rng.random() < 0.5 else N(next_node, plane, angle))
            live.append(next_node)
            next_node += 1
        elif kind == "E" and len(live) >= 2:
            i, j = rng.choice(live, 2, replace=False)
            commands.append(E(int(i), int(j)))
        elif kind == "M" and len(live) >= 2:
            node = int(rng.choice(live))
            s, t = (frozenset(int(j) for j in measured if rng.random() < 0.4) for _ in range(2))
            commands.append(M(node, PLANES[rng.integers(3)], float(rng.uniform(-math.pi, math.pi)), s, t))
            live.remove(node)
            measured.append(node)
        elif kind in ("X", "Z") and live and measured:
            domain = frozenset(int(j) for j in measured if rng.random() < 0.5)
            commands.append((X if kind == "X" else Z)(int(rng.choice(live)), domain))
        elif kind == "C" and live:
            index = int(rng.integers(24)) if any_clifford else int(rng.choice(KEEP_Z))
            commands.append(C(int(rng.choice(live)), index))
    return QubitPattern(commands, inputs)


def random_pauli_pattern(rng: np.random.Generator, num_inputs: int, num_nodes: int, num_outputs: int) -> QubitPattern:
    """A random standard pattern where about three measurements in four are Paulis: random graph, order, planes and
    domains; one node in ten is not prepared in ``|+⟩``; corrections and a Clifford on every output."""
    nodes = range(num_nodes)
    commands: list = []
    for n in nodes[num_inputs:]:
        other = N(n, PLANES[rng.integers(3)], float(rng.uniform(-3, 3)))
        commands.append(N(n) if rng.random() < 0.9 else other)
    commands += [E(a, b) for a, b in itertools.combinations(nodes, 2) if rng.random() < 0.45]
    order = [int(n) for n in rng.permutation(num_nodes)]
    measured, outputs = order[:-num_outputs], sorted(order[-num_outputs:])

    def domain(known: list[int]) -> frozenset[int]:
        return frozenset(j for j in known if rng.random() < 0.3)

    for k, n in enumerate(measured):
        pauli = float(rng.integers(-3, 5)) * math.pi / 2
        angle = pauli if rng.random() < 0.75 else float(rng.uniform(-3, 3))
        commands.append(M(n, PLANES[rng.integers(3)], angle, domain(measured[:k]), domain(measured[:k])))
    for n in outputs:
        commands += [X(n, domain(measured)), Z(n, domain(measured)), C(n, int(rng.integers(24)))]
    return QubitPattern(commands, nodes[:num_inputs])


def random_inputs(rng: np.random.Generator, pattern: QubitPattern) -> dict[int, np.ndarray]:
    """A random state on each input node."""
    states = {}
    for n in pattern.inputs:
        v = rng.normal(size=2) + 1j * rng.normal(size=2)
        states[n] = v / np.sqrt(np.vdot(v, v).real)
    return states
