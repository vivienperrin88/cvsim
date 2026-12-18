"""Contract tests: removal of Pauli measurements and space of qubit patterns against graphix 0.4.1 (marker
``graphix``, Q4).

graphix implements the same theorem (Backens et al. 2021, Theorem 4.12) by local complementations and
pivots chosen in another order, and may move an output to another node. The comparison is therefore on
the size of what is left and on the output state, with every outcome at 0: 1e-10, round-off of some
thirty operations. ``simulate`` must run with ``optimized=False``, as it removes Pauli measurements itself.

Upstream issue (strict xfail, equivalence.md "Upstream issues found"): graphix treats every removed
outcome as 0, also when 1 is certain, so that a deterministic pattern can change its output.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from harness import to_graphix
from qubit_flow_cases import circuit_pattern

from qassian import backends
from qassian.mbqc import remove_pauli_measurements
from qassian.mbqc.qubit_patterns import M, N, QubitPattern, Z, to_program
from qassian.qubit import StateVector

pytestmark = pytest.mark.graphix


def circuit_patterns(seed: int):
    """36 patterns with a flow on 4 to 18 nodes, half of the angles Paulis (``qubit_flow_cases.circuit_pattern``)."""
    rng = np.random.default_rng(seed)
    for k in range(36):
        yield circuit_pattern(rng, 1 + k % 3, int(rng.integers(3, 6)), int(rng.integers(0, 4)))


def zero_branch(pattern) -> StateVector:
    """The output state of a graphix pattern when every outcome is 0."""
    from graphix.branch_selector import ConstBranchSelector

    state = pattern.simulate("statevector", optimized=False, branch_selector=ConstBranchSelector(0))
    return StateVector(np.asarray(state.flatten()))


def without_paulis(pattern: QubitPattern):
    return to_graphix(pattern).infer_pauli_measurements(copy=True).remove_pauli_measurements(copy=True)


def count(pattern, kind: str) -> int:
    """The number of commands of a kind in a graphix pattern."""
    return sum(type(c).__name__ == kind for c in pattern)


@pytest.mark.filterwarnings("ignore:Non-Pauli measurement on an isolated node was removed")
def test_removal_leaves_the_same_number_of_nodes_and_the_same_state():
    """36 patterns with a flow: both packages leave the same numbers of prepared nodes and of measurements, and the
    same output state on the branch of zeros. graphix also drops a measured node that has lost all its edges;
    qassian keeps it, as its outcome is random."""
    removed = 0
    for pattern in circuit_patterns(5600):
        ours, theirs = remove_pauli_measurements(pattern).pattern, without_paulis(pattern)
        og = ours.open_graph()
        alone = sum(
            n in og.measured and n in og.prepared and not og.graph.neighbours(k) for k, n in enumerate(og.nodes)
        )
        assert len(ours.nodes) - len(ours.inputs) - alone == count(theirs, "N")
        assert len(ours.measured) - alone == count(theirs, "M")
        removed += len(pattern.measured) - len(ours.measured)
        state = backends.run(to_program(ours), "statevector", outcomes="zero").state
        assert state.isclose(zero_branch(theirs), atol=1e-10)
    assert removed > 60


def test_space_is_never_larger_than_graphix():
    """36 patterns with a flow: ``max_space`` counts the same nodes, and the greedy order needs no more of them than
    the best of graphix's heuristics."""
    for pattern in circuit_patterns(5700):
        theirs = to_graphix(pattern)
        assert theirs.max_space() == pattern.max_space()
        small = pattern.minimize_space()
        assert to_graphix(small).max_space() == small.max_space() <= theirs.minimize_space().max_space()


@pytest.mark.xfail(strict=True, reason="graphix 0.4.1: remove_pauli_measurements assumes 0 where 1 is certain")
def test_graphix_removal_keeps_a_certain_outcome():
    """``−X`` on an isolated ``|+⟩`` gives 1, so ``Z(1, {0})`` acts and the output is ``|−⟩`` on every run."""
    pattern = QubitPattern([N(0), N(1), M(0, "XY", math.pi), Z(1, {0})])
    minus = StateVector(np.array([1, -1]) / math.sqrt(2))
    assert backends.run(to_program(remove_pauli_measurements(pattern).pattern)).state.isclose(minus)
    assert zero_branch(without_paulis(pattern)).isclose(minus)
