"""qassian.mbqc.pauli_removal and the space of qubit patterns (Q4).

Independent references:

* **The dense pattern oracle** (``qubit_pattern_cases.py``): every branch of random patterns before and
  after the removal, with random states on the inputs. Round-off of some thirty operations: 1e-10.
* **Closed forms**: a chain measured in ``X`` and ``Y`` is a product of ``H`` and ``S H``; the three-node pattern
  whose last outcome is decided by the first; the number of nodes a chain needs.
* **Exhaustive search** over the measurement orders for the space of small patterns.
* **Flow theory**: Backens et al. (2021), Theorem 4.12: a pattern with a generalised flow loses every Pauli
  measurement that is not on an input, and what is left has one too.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from qubit_flow_cases import circuit_pattern
from qubit_pattern_cases import (
    every_branch,
    oracle_branch,
    random_inputs,
    random_pattern,
    random_pauli_pattern,
    same_up_to_phase,
)

from qassian import backends
from qassian.errors import InputError
from qassian.mbqc import Graph, OpenGraph, find_qubit_flow, remove_pauli_measurements
from qassian.mbqc.qubit_patterns import C, E, M, N, QubitPattern, X, Z, to_program
from qassian.qubit import StateVector, gates
from qassian.qubit.gates import quarter_turns

ATOL = 1e-10
QUARTER = math.pi / 2


# ----------------------------------------------------------------------------- every branch
@pytest.mark.parametrize("seed", range(40))
def test_every_branch_is_kept(seed):
    """Random patterns of 4 to 7 nodes, up to 2 inputs in random states, adaptive Pauli and other measurements: each
    branch of the new pattern gives the state of the original pattern on the branch ``original_outcomes`` names, and
    its probability is the original's divided by that of the fixed outcomes, ``2^{−k}``, the same on all branches."""
    rng = np.random.default_rng(5100 + seed)
    num_inputs = seed % 3
    pattern = random_pauli_pattern(rng, num_inputs, int(rng.integers(num_inputs + 4, 8)), 1 + seed % 2)
    states = random_inputs(rng, pattern)
    removal = remove_pauli_measurements(pattern)
    ratios = []
    for bits, probability, state in every_branch(removal.pattern, states):
        expected, original = oracle_branch(pattern, removal.original_outcomes(bits), states)
        assert same_up_to_phase(state, original, ATOL)
        if state is not None:
            ratios.append(expected / probability)
    k = round(-math.log2(ratios[0]))
    assert 0 <= k <= len(removal.outcomes) and np.allclose(ratios, 2.0**-k, rtol=1e-9, atol=0)


@pytest.mark.parametrize("seed", range(10))
def test_chosen_outcomes(seed):
    """All the choices of the removed outcomes: each one either gives the original state on its branch, or is refused
    because the branch has probability zero. The probabilities of the accepted ones add up to 1."""
    rng = np.random.default_rng(5200 + seed)
    pattern = random_pauli_pattern(rng, 0, 5, 1)
    nodes = sorted(remove_pauli_measurements(pattern).outcomes)
    total = 0.0
    for values in itertools.product((0, 1), repeat=len(nodes)):
        chosen = dict(zip(nodes, values, strict=True))
        try:
            removal = remove_pauli_measurements(pattern, chosen)
        except InputError as err:
            assert "probability 0" in str(err)
            continue
        assert removal.outcomes == chosen
        for bits, _, state in every_branch(removal.pattern):
            p, original = oracle_branch(pattern, removal.original_outcomes(bits))
            assert same_up_to_phase(state, original, ATOL)
            total += p
    assert abs(total - 1) < ATOL


# ----------------------------------------------------------------------------- closed forms
def test_a_chain_of_pauli_measurements_is_a_clifford():
    """The input 0 of a chain is measured at an angle; nodes 1 to 4 are measured in ``X`` or ``Y`` and corrected
    (``M(α)`` applies ``X^m H RZ(−α)``). What is left has two nodes and applies the same gate."""
    angles = [0.4, 0.0, -QUARTER, QUARTER, 0.0]
    commands = [N(k + 1) for k in range(5)] + [E(k, k + 1) for k in range(5)]
    for k, angle in enumerate(angles):  # X^m on the next node, Z^m on the one after: s and t domains
        commands.append(M(k, "XY", angle, {k - 1} if k > 0 else (), {k - 2} if k > 1 else ()))
    pattern = QubitPattern([*commands, X(5, {4}), Z(5, {3})], [0])
    removal = remove_pauli_measurements(pattern)
    assert removal.outcomes == {1: 0, 2: 0, 3: 0, 4: 0}
    assert removal.pattern.nodes == (0, 5) and removal.pattern.measured == (0,)
    gate = np.eye(2)
    for angle in angles:
        gate = gates.H @ gates.rz(-angle) @ gate
    state = np.array([0.6, 0.8j])
    for _, probability, output in every_branch(removal.pattern, {0: state}):
        assert abs(probability - 0.5) < ATOL and same_up_to_phase(output, gate @ state, ATOL)


def test_a_certain_outcome_of_one_is_kept():
    """``−X`` on an isolated ``|+⟩`` gives 1 with certainty, so ``Z(1, {0})`` acts and node 1 ends in ``|−⟩``.
    On the chain 0-1-2, ``X_0 X_2`` is a stabiliser: after the outcome 0 of ``X_0``, ``−X_2`` must give 1; choosing 1
    for the first leaves 0 for the second, and asking for both at 0 is refused."""
    alone = remove_pauli_measurements(QubitPattern([N(0), N(1), M(0, "XY", math.pi), Z(1, {0})]))
    assert alone.outcomes == {0: 1}
    assert same_up_to_phase(oracle_branch(alone.pattern, {})[1], np.array([1, -1]) / math.sqrt(2), ATOL)
    chain = QubitPattern(
        [N(0), N(1), N(2), E(0, 1), E(1, 2), M(0), M(2, "XY", math.pi), Z(1, {0, 2})],
    )
    assert remove_pauli_measurements(chain).outcomes == {0: 0, 2: 1}
    assert remove_pauli_measurements(chain, {0: 1}).outcomes == {0: 1, 2: 0}
    assert remove_pauli_measurements(chain, {2: 0}).outcomes == {0: 1, 2: 0}
    with pytest.raises(InputError, match="node 2: outcome 0 has probability 0"):
        remove_pauli_measurements(chain, {0: 0, 2: 0})


def test_what_cannot_be_removed_stays():
    """An input measured in a Pauli stays, and so does an ``X``-measured node whose neighbours are all inputs (it
    projects the inputs on ``Z_0 Z_1 = ±1``, which no graph rule can do in advance); so does a node not prepared in
    ``|+⟩``."""
    projection = QubitPattern([N(2), E(0, 2), E(1, 2), M(2)], [0, 1])
    assert remove_pauli_measurements(projection).pattern == projection
    measured_input = QubitPattern([N(1), E(0, 1), M(0), X(1, {0})], [0])
    assert remove_pauli_measurements(measured_input).pattern == measured_input
    tilted = QubitPattern([N(0, "XY", 0.3), N(1), E(0, 1), M(0), X(1, {0})])
    assert remove_pauli_measurements(tilted).pattern == tilted


def test_a_pattern_of_pauli_measurements_only():
    """Nothing is measured any more: the new pattern prepares the output state with edges and Cliffords only, and
    the old outcomes are read from no outcome at all."""
    ring = [E(k, (k + 1) % 5) for k in range(5)]
    pattern = QubitPattern([*(N(k) for k in range(5)), *ring, M(0, "YZ", QUARTER), M(2), M(3, "XZ", math.pi)])
    removal = remove_pauli_measurements(pattern)
    assert removal.pattern.measured == () and removal.pattern.nodes == (1, 4)
    assert same_up_to_phase(
        oracle_branch(removal.pattern, {})[1], oracle_branch(pattern, removal.original_outcomes({}))[1], ATOL
    )


# ----------------------------------------------------------------------------- flow
def test_patterns_with_a_flow_lose_every_pauli_measurement():
    """40 circuit-like patterns of 9 to 24 nodes with a g-flow (wires, edges between them, nodes measured in ``YZ``),
    half of the angles Paulis: every Pauli measurement off the inputs is removed, 0 is always possible, and what is
    left has a g-flow."""
    rng = np.random.default_rng(5300)
    removed = 0
    for k in range(40):
        pattern = circuit_pattern(rng, 1 + k % 3, int(rng.integers(5, 8)), int(rng.integers(0, 4)))
        paulis = {u for u, (_, angle) in pattern.measurements.items() if quarter_turns(angle) is not None}
        removal = remove_pauli_measurements(pattern)
        assert set(removal.outcomes) == paulis - set(pattern.inputs) and not any(removal.outcomes.values())
        planes = {u: plane for u, (plane, _) in removal.pattern.measurements.items()}
        assert find_qubit_flow(removal.pattern.open_graph(), planes) is not None
        removed += len(removal.outcomes)
    assert removed > 150


def test_a_clifford_wire_of_60_nodes_leaves_one_edge():
    """A wire of 60 nodes with one angle that is not a Pauli, in the middle: 3 nodes are left, and the state vector
    backend gives the output of the gates it stands for, whatever it samples."""
    n, angles = 60, {30: 0.7}
    commands = [N(k) for k in range(1, n)] + [E(k, k + 1) for k in range(n - 1)]
    commands += [
        M(k, "XY", angles.get(k, 0.0), {k - 1} if k > 0 else (), {k - 2} if k > 1 else ()) for k in range(n - 1)
    ]
    pattern = QubitPattern([*commands, X(n - 1, {n - 2}), Z(n - 1, {n - 3})], [0])
    removal = remove_pauli_measurements(pattern)
    assert len(removal.outcomes) == n - 3 and set(removal.pattern.measured) == {0, 30}
    expected = np.eye(2)
    for k in range(n - 1):
        expected = gates.H @ gates.rz(-angles.get(k, 0.0)) @ expected
    output = StateVector(expected @ np.array([1, 1]) / math.sqrt(2))
    small = backends.run(to_program(removal.pattern), "statevector", rng=np.random.default_rng(1))
    whole = backends.run(to_program(pattern.minimize_space()), "statevector", rng=np.random.default_rng(2))
    assert small.state.isclose(output, atol=ATOL) and whole.state.isclose(output, atol=ATOL)


# ----------------------------------------------------------------------------- errors
@pytest.mark.parametrize(
    ("outcomes", "match"),
    [
        ({1: 0}, r"node\(s\) \[1\], which are not removed"),
        ({7: 0}, r"node\(s\) \[7\], which are not removed"),
        ({0: 2}, "node 0: outcome must be 0 or 1, got 2"),
    ],
)
def test_invalid_outcomes(outcomes, match):
    """An outcome for a node that is not a Pauli measurement, for no node at all, or that is not a bit."""
    pattern = QubitPattern([N(0), N(1), N(2), E(0, 1), E(1, 2), M(0, "XZ"), M(1, "XY", 0.3)])
    with pytest.raises(InputError, match=match):
        remove_pauli_measurements(pattern, outcomes)


def test_original_outcomes_needs_every_measurement():
    """``original_outcomes`` names the nodes it expects when one is missing."""
    removal = remove_pauli_measurements(QubitPattern([N(0), N(1), E(0, 1), M(0, "XY", 0.3)]))
    with pytest.raises(InputError, match=r"for the nodes \[0\], got \[\]"):
        removal.original_outcomes({})


# ----------------------------------------------------------------------------- space
def least_space(pattern: QubitPattern) -> int:
    """The least number of live nodes over every order of the measurements that respects the domains, each node
    prepared just before it is needed: before a measurement, the inputs and the closed neighbourhoods of the
    nodes measured so far and of this one, minus those already measured; at the end, the outputs."""
    og = pattern.open_graph()
    closed = {n: {n} | {og.nodes[k] for k in og.graph.neighbours(og.nodes.index(n))} for n in og.nodes}
    domains = {c.node: c.s_domain | c.t_domain for c in pattern.commands if isinstance(c, M)}

    def largest(done: frozenset[int], alive: frozenset[int]) -> int:
        """The least over the orders that start with ``done`` and leave ``alive``."""
        if len(done) == len(domains):
            return len(pattern.outputs)
        best = len(pattern.nodes) + 1
        for m in domains.keys() - done:
            if domains[m] <= done:
                now = alive | (closed[m] - done)
                best = min(best, max(len(now), largest(done | {m}, now - {m})))
        return best

    return largest(frozenset(), frozenset(pattern.inputs))


@pytest.mark.parametrize("seed", range(12))
def test_minimize_space_is_the_same_computation(seed):
    """Random patterns: the reordered pattern has the state and probability of the original on every branch, needs no
    more nodes than it, and not fewer than the exhaustive minimum."""
    rng = np.random.default_rng(5400 + seed)
    pattern = random_pattern(rng, 1, 24, any_clifford=False) if seed % 2 else random_pauli_pattern(rng, 1, 6, 1)
    small = pattern.minimize_space()
    assert least_space(pattern.standardize()) <= small.max_space() <= pattern.max_space()
    for bits, probability, state in every_branch(pattern):
        p, other = oracle_branch(small, bits)
        assert abs(p - probability) < ATOL and same_up_to_phase(state, other, ATOL)


def test_minimize_space_of_flow_patterns_is_least():
    """Patterns of the flows of 40 random open graphs of up to 8 nodes: the greedy order is never more than one node
    above the exhaustive minimum, and reaches it on at least nine in ten."""
    rng = np.random.default_rng(5500)
    gaps = []
    while len(gaps) < 40:
        n = int(rng.integers(4, 9))
        edges = [e for e in itertools.combinations(range(n), 2) if rng.random() < 2.5 / n]
        og = OpenGraph(Graph.from_edges(n, edges), [0], [n - 2, n - 1])
        flow = find_qubit_flow(og)
        if flow is not None:
            pattern = flow.to_pattern({u: ("XY", 0.3) for u in og.measured})
            gaps.append(pattern.minimize_space().max_space() - least_space(pattern))
    assert min(gaps) >= 0 and max(gaps) <= 1 and gaps.count(0) >= 36


def test_space_of_a_chain():
    """A chain needs all its nodes in standard form and two once reordered; a pattern already at its best is returned
    as it is."""
    n = 8
    chain = QubitPattern(
        [*(N(k) for k in range(n)), *(E(k, k + 1) for k in range(n - 1)), *(M(k) for k in range(n - 1))]
    )
    assert chain.max_space() == n and chain.minimize_space().max_space() == 2
    best = chain.minimize_space()
    assert best.minimize_space() is best
    assert QubitPattern([], [0, 1]).max_space() == 2


def test_minimize_space_needs_a_standard_form():
    """A Clifford that does not keep ``Z`` before an edge is refused, as by ``standardize``."""
    with pytest.raises(InputError, match="no standard form"):
        QubitPattern([N(0), N(1), C(0, 6), E(0, 1)]).minimize_space()
