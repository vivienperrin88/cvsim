"""Contract: Q3 qubit flows against graphix 0.4.1 (Apache-2.0, extra ``compare``).

graphix finds g-flows and Pauli flows with the algorithm of Mitosek and Backens (arXiv:2410.23439), one
matrix inversion for the whole graph; qassian searches layer by layer. Convention map:

* labels: graphix's ``Plane`` and ``Axis`` have qassian's names; its correction function is ``{u: p(u)}``, ``u``
  included when the plane asks for it, as here; layer 0 is the outputs in both;
* a correction set is not unique, so each library checks the other's flows: graphix's
  ``check_well_formed`` and qassian's ``QubitFlow`` state the conditions independently;
* the way back from a pattern: graphix's ``to_gflow`` and ``to_pauliflow`` raise ``FlowError`` where
  qassian returns ``None``. Angles are multiplied by ``1/π`` (Q2 map).

Everything compared is a set, a graph or a yes-or-no answer: no tolerance, except for the output states
(1e-10, as in ``test_contract_qubit_patterns.py``).

Upstream issues (strict xfails here, equivalence.md "Upstream issues found"):

* graphix documents its g-flow and Pauli flow as maximally delayed. The number of layers is the least, but a
  node can be in an earlier round than graphix's own correction function requires;
* ``Pattern.to_gflow`` reads the ``X`` corrections only: a pattern whose ``Z`` corrections are missing, and which
  is not deterministic, still gets a g-flow. ``to_pauliflow`` reads both.
"""

from __future__ import annotations

import numpy as np
import pytest
from flow_cases import random_open_graph
from harness import graphix_open_graph, to_graphix
from qubit_flow_cases import (
    PLANES,
    g_flow_without_cv_flow,
    line_without_its_z_correction,
    random_labels,
    random_measurements,
)

from qassian import backends
from qassian.mbqc import Graph, OpenGraph, QubitPattern, qubit_causal_flow
from qassian.mbqc import qubit_patterns as qp
from qassian.mbqc.qubit_flows import LABELS, QubitFlow, find_qubit_flow, flow_of_pattern
from qassian.qubit import StateVector

pytestmark = pytest.mark.graphix


def graphix_flow(og, labels):
    """graphix's g-flow of ``og`` when every label is a plane, its Pauli flow otherwise; ``None`` when there is none."""
    theirs = graphix_open_graph(og, labels)
    planar = set(labels.values()) <= set(PLANES)
    return theirs.to_gflow_or_none() if planar else theirs.to_pauliflow_or_none()


def to_graphix_flow(flow: QubitFlow):
    """A qassian flow as graphix's ``GFlow`` or ``PauliFlow``."""
    from graphix.flow.core import GFlow, PauliFlow

    kind = GFlow if set(flow.labels.values()) <= set(PLANES) else PauliFlow
    layers = [set(layer) for layer in flow.layers]
    return kind(graphix_open_graph(flow.open_graph, flow.labels), dict(flow.corrections), layers)


def random_case(seed: int, choices) -> tuple[OpenGraph, dict[int, str]]:
    rng = np.random.default_rng(seed)
    og = random_open_graph(rng, int(rng.integers(3, 10)), weighted=False)
    return og, random_labels(rng, og, choices)


@pytest.mark.parametrize("choices", [("XY",), PLANES, LABELS], ids=["xy", "planes", "pauli"])
@pytest.mark.parametrize("seed", range(60))
def test_flows_match_graphix(seed, choices):
    """Random open graphs of 3 to 9 nodes: a flow exists in both libraries or in neither, with the same number of
    layers; each library accepts the other's correction sets; no node is in an earlier layer than graphix's."""
    og, labels = random_case(seed, choices)
    ours, theirs = find_qubit_flow(og, labels), graphix_flow(og, labels)
    assert (ours is None) == (theirs is None)
    if ours is None or theirs is None:
        return
    to_graphix_flow(ours).check_well_formed()
    checked = QubitFlow(og, theirs.correction_function, labels)
    assert ours.depth == checked.depth == len(theirs.partial_order_layers) - 1
    for k in range(len(ours.layers)):
        delayed = {n for layer in ours.layers[: k + 1] for n in layer}
        assert delayed >= {n for layer in theirs.partial_order_layers[: k + 1] for n in layer}


@pytest.mark.parametrize("seed", range(40))
def test_causal_flows_match_graphix(seed):
    """The same causal flows: same existence, same layers, same correction function up to a choice both accept."""
    og, _ = random_case(300 + seed, ("XY",))
    ours, theirs = qubit_causal_flow(og), graphix_open_graph(og).to_causalflow_or_none()
    assert (ours is None) == (theirs is None)
    if ours is not None and theirs is not None:
        assert ours.layers == tuple(tuple(sorted(layer)) for layer in theirs.partial_order_layers)
        assert QubitFlow(og, theirs.correction_function).is_causal


@pytest.mark.parametrize("choices", [PLANES, LABELS], ids=["planes", "pauli"])
@pytest.mark.parametrize("seed", range(30))
def test_corrections_of_a_flow_match_graphix(seed, choices):
    """The same flow given to both libraries yields the same ``X`` and ``Z`` corrections
    (graphix: ``to_xzcorrections``)."""
    og, labels = random_case(400 + seed, choices)
    flow = find_qubit_flow(og, labels)
    if flow is None:
        return
    theirs = to_graphix_flow(flow).to_xzcorrections()
    for u in og.measured:
        assert flow.x_corrections(u) == theirs.x_corrections.get(u, set())
        assert flow.z_corrections(u) == theirs.z_corrections.get(u, set())


def damaged(pattern: QubitPattern, rng: np.random.Generator) -> QubitPattern:
    """``pattern`` with one of its corrections removed."""
    corrections = [k for k, c in enumerate(pattern.commands) if isinstance(c, (qp.X, qp.Z))]
    removed = int(rng.choice(corrections))
    return QubitPattern([c for k, c in enumerate(pattern.commands) if k != removed], pattern.inputs)


def random_flow(rng: np.random.Generator, choices) -> QubitFlow:
    """A flow of a random open graph of 3 to 7 nodes that corrects something."""
    while True:
        og = random_open_graph(rng, int(rng.integers(3, 8)), weighted=False)
        flow = find_qubit_flow(og, random_labels(rng, og, choices))
        if flow is not None and any(flow.x_corrections(u) | flow.z_corrections(u) for u in flow.corrections):
            return flow


@pytest.mark.parametrize("seed", range(40))
def test_g_flows_of_patterns_match_graphix(seed):
    """Patterns of random g-flows: both libraries read back the same correction sets."""
    rng = np.random.default_rng(500 + seed)
    flow = random_flow(rng, PLANES)
    pattern = flow.to_pattern(random_measurements(rng, dict(flow.labels)))
    ours, theirs = flow_of_pattern(pattern), to_graphix(pattern).to_gflow()
    assert ours is not None and ours.corrections == theirs.correction_function == flow.corrections


@pytest.mark.parametrize("seed", range(40))
def test_pauli_flows_of_patterns_match_graphix(seed):
    """Patterns of random Pauli flows, intact and with one correction removed: both libraries read a flow or neither
    does, and qassian accepts the correction sets that graphix reads."""
    from graphix.flow.exceptions import FlowError

    rng = np.random.default_rng(600 + seed)
    flow = random_flow(rng, LABELS)
    pattern = flow.to_pattern(random_measurements(rng, dict(flow.labels)))
    for case in (pattern, damaged(pattern, rng)):
        ours = flow_of_pattern(case, pauli=True)
        try:
            theirs = to_graphix(case).infer_pauli_measurements().to_pauliflow()
        except FlowError:
            assert ours is None and case is not pattern
            continue
        assert ours is not None
        QubitFlow(case.open_graph(), theirs.correction_function, ours.labels)


@pytest.mark.xfail(strict=True, reason="graphix 0.4.1: Pattern.to_gflow ignores the Z corrections")
def test_graphix_refuses_a_g_flow_when_z_corrections_are_missing():
    """The line 0-1-2 without the correction ``Z_2`` of node 0: not deterministic (``test_qubit_flows.py`` runs it on
    the dense oracle), so no flow should be read from it."""
    from graphix.flow.exceptions import FlowError

    pattern = line_without_its_z_correction()
    assert flow_of_pattern(pattern) is None
    with pytest.raises(FlowError):
        to_graphix(pattern).to_gflow()


@pytest.mark.parametrize("seed", range(10))
def test_patterns_of_graphix_flows_run_the_same_computation(seed):
    """graphix's own pattern of its g-flow (same angles) and qassian's pattern give the same output state on the branch
    of outcomes 0, and on a random branch: both are deterministic, whatever the correction sets."""
    from graphix.branch_selector import FixedBranchSelector
    from graphix.measurements import Measurement

    rng = np.random.default_rng(700 + seed)
    flow = None
    while flow is None:
        og = random_open_graph(rng, int(rng.integers(4, 8)), weighted=False)
        flow = find_qubit_flow(og, random_labels(rng, og, PLANES))
    angles = random_measurements(rng, dict(flow.labels))
    theirs = graphix_open_graph(og, flow.labels)
    measured = {u: getattr(Measurement, plane)(angle / np.pi) for u, (plane, angle) in angles.items()}
    theirs = type(theirs)(theirs.graph, theirs.input_nodes, sorted(theirs.output_nodes), measured)
    for bits in (dict.fromkeys(og.measured, 0), {u: int(rng.integers(2)) for u in og.measured}):
        psi = (
            theirs.to_gflow()
            .to_pattern()
            .simulate("statevector", optimized=False, branch_selector=FixedBranchSelector(results=bits))
        )
        outcomes = {f"m{u}": b for u, b in bits.items()}
        state = backends.run(qp.to_program(flow.to_pattern(angles)), outcomes=outcomes).state
        assert state.isclose(StateVector(np.asarray(psi.flatten())), atol=1e-10)


@pytest.mark.xfail(strict=True, reason="graphix 0.4.1: its layers are not maximally delayed")
def test_graphix_layers_are_maximally_delayed():
    """The line 3-0-1 and the pair 2-4, outputs 3 and 4: node 1 is measured before node 0, and node 2 is free, since its
    correction acts on output 4 only. Measured as late as possible it is in the last round, with node 0."""
    og = OpenGraph(Graph.from_edges(5, [(0, 1), (0, 3), (2, 4)]), [], [3, 4])
    theirs = graphix_flow(og, dict.fromkeys((0, 1, 2), "XY"))
    assert QubitFlow(og, theirs.correction_function).layers == ((3, 4), (0, 2), (1,))
    assert [sorted(layer) for layer in theirs.partial_order_layers] == [[3, 4], [0, 2], [1]]


def test_a_g_flow_without_cv_flow_in_graphix():
    """graphix finds the g-flow of the seven-node graph that has no CV flow (``test_qubit_flows.py``)."""
    flow = graphix_flow(g_flow_without_cv_flow(), dict.fromkeys((0, 4, 5, 6), "XY"))
    assert flow is not None
    flow.check_well_formed()
