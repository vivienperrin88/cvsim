"""Contract tests: qassian's stabiliser states against graphix 0.4.1's ``GraphState`` (marker ``graphix``, Q4).

graphix stores the same kind of state, a graph with a Clifford per node, as three flags (sign, loop,
hollow) and uses other rewriting rules (M. B. Elliott, B. Eastin and C. M. Caves, 2008 and 2010), so the
two reach different graphs for the same state. The comparison is therefore between states: graphix's
graph and Cliffords are read as a qassian state, and the stabiliser groups must be equal, exactly.

Upstream issues (strict xfails here, equivalence.md "Upstream issues found"), both settled by graphix's
own state vectors:

* ``GraphState.s`` on a node marked hollow and loop with a positive sign puts ``S`` on its neighbours
  instead of ``S†``: the node carries ``H S``, ``S H S ∝ RX(−π/2)`` and ``RX(−π/2)_a |G⟩ ∝ Π_b S†_b |G*a⟩``
  (:mod:`qassian.qubit.graph_form`). ``measure_y`` and the constructor (``vops``) call it too. The comparisons below
  leave that case out (:func:`wrong_s`);
* ``GraphState`` refuses an identity among its ``vops``, also when it wrote them itself;
* ``measure_z`` ignores ``choice`` on an isolated ``|±⟩``, where both outcomes are possible (it returns the sign).

Convention mapping: none. The Cliffords have the same index (Q1), outcomes the same meaning.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from qassian.qubit import StabilizerState, StateVector, gates

pytestmark = pytest.mark.graphix

BASIS = {"X": ("XY", 0.0), "Y": ("XY", np.pi / 2), "Z": ("XZ", 0.0)}


def as_qassian(state) -> StabilizerState:
    """graphix's graph state, its nodes in increasing order, as a qassian state."""
    index = {node: k for k, node in enumerate(sorted(state.nodes))}
    cliffords = {index[node]: c.value for node, c in state.extract_vops().items()}
    edges = [(index[a], index[b]) for a, b in state.edges]
    return StabilizerState(len(index), edges, [cliffords[k] for k in range(len(index))])


def wrong_s(state, node: int) -> bool:
    """Whether ``state.s(node)`` meets the first upstream issue."""
    flags = state.nodes[node]
    return bool(flags["hollow"] and flags["loop"] and not flags["sign"] and state.degree[node])


def random_state(rng: np.random.Generator, n: int, density: float):
    """A random graph with random flags on its nodes (set directly: ``vops`` would meet :func:`wrong_s`)."""
    from graphix.graphsim import GraphState

    flags = rng.integers(2, size=(n, 3)).astype(bool)
    nodes = [(k, {"sign": a, "loop": b, "hollow": c}) for k, (a, b, c) in enumerate(flags.tolist())]
    return GraphState(nodes=nodes, edges=[e for e in itertools.combinations(range(n), 2) if rng.random() < density])


@pytest.mark.xfail(strict=True, reason="graphix 0.4.1: GraphState.s is wrong on a hollow node with a loop")
def test_graphix_phase_gate_on_a_hollow_node_with_a_loop():
    """``S`` on a node of one edge that carries ``H S``: graphix's state after it against ``S`` applied to graphix's
    state vector before it."""
    from graphix.graphsim import GraphState

    state = GraphState(nodes=[0, 1], edges=[(0, 1)])
    state.s(0)
    state.h(0)
    assert wrong_s(state, 0)
    before = StateVector(np.asarray(state.to_statevector().flatten()))
    state.s(0)
    after = StateVector(np.asarray(state.to_statevector().flatten()))
    assert after.isclose(before.apply(gates.S, [0]), atol=1e-10)


@pytest.mark.xfail(strict=True, reason="graphix 0.4.1: measure_z ignores the choice on an isolated node")
def test_graphix_choice_on_an_isolated_node():
    """``|+⟩`` measured in ``Z`` with the choice 1, which has probability 1/2."""
    from graphix.graphsim import GraphState

    assert GraphState(nodes=[0]).measure_z(0, choice=1) == 1


@pytest.mark.xfail(strict=True, raises=RuntimeError, reason="graphix 0.4.1: GraphState refuses an identity vop")
def test_graphix_reads_its_own_cliffords():
    """A graphix graph state built from the Cliffords that graphix extracted from another one."""
    from graphix.graphsim import GraphState

    state = GraphState(nodes=[0, 1], edges=[(0, 1)])
    assert as_qassian(GraphState(nodes=[0, 1], edges=[(0, 1)], vops=state.extract_vops())).isclose(as_qassian(state))


@pytest.mark.parametrize("seed", range(6))
def test_gates_match_graphix(seed):
    """Random graphs of 30 qubits with random flags, then 100 gates among ``H``, ``S``, ``Z``: the same state."""
    rng = np.random.default_rng(4800 + seed)
    theirs = random_state(rng, 30, 0.15)
    ours = as_qassian(theirs)
    for _ in range(100):
        name, q = str(rng.choice(["h", "s", "z"])), int(rng.integers(30))
        if name == "s" and wrong_s(theirs, q):
            continue
        getattr(theirs, name)(q)
        ours = ours.apply({"h": gates.H, "s": gates.S, "z": gates.Z}[name], [q])
    assert as_qassian(theirs).isclose(ours)


@pytest.mark.parametrize("seed", range(6))
def test_measurements_match_graphix(seed):
    """Random states of 30 qubits measured in random Paulis until 5 are left, with a wanted outcome each time:
    the outcome graphix returns is possible here, it is the wanted one when that is certain, and the states stay
    equal."""
    rng = np.random.default_rng(4900 + seed)
    theirs = random_state(rng, 30, 0.1)
    ours = as_qassian(theirs)
    live = list(range(30))
    while len(live) > 5:
        k = int(rng.integers(len(live)))
        pauli, wanted = str(rng.choice(list(BASIS))), int(rng.integers(2))
        if pauli == "Y" and wrong_s(theirs, live[k]):
            continue
        outcome = int(getattr(theirs, f"measure_{pauli.lower()}")(live.pop(k), choice=wanted))
        probability, _ = ours.project(k, gates.measurement_basis(*BASIS[pauli])[wanted])
        assert outcome == wanted or probability < 1  # an outcome that is certain is always returned
        probability, ours = ours.project(k, gates.measurement_basis(*BASIS[pauli])[outcome])
        assert probability > 0
        assert as_qassian(theirs).isclose(ours)
