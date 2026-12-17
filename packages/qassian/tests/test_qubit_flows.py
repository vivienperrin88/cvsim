"""qassian.mbqc.qubit_flows (Q3): causal flow, generalised flow and Pauli flow, to a pattern and back.

Independent references:

* **Brute force**: every order of the measured nodes and every correction set, with the conditions
  written as sets (``qubit_flow_cases.brute_force``), against the search, which solves one linear
  system per layer.
* **Determinism**: the pattern of a flow, run on every branch by the dense oracle
  (``qubit_pattern_cases.oracle_branch``), gives each branch the probability ``2^{−n}`` and the same output
  state up to a phase, and that state is ``Π ⟨+_u| E |+…+⟩`` of the branch without corrections.
* **Worked examples**: the line (``J(α) = H RZ(−α)``), Fig. 2 of Browne et al. (2007), and two graphs worked out
  by hand: a g-flow without CV flow, and the failure of the printed (P3).

Tolerances: products of at most 7 gates on at most 7 qubits, round-off ~1e-15: 1e-10 (the oracle's).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from flow_cases import proposition_25, proposition_26, random_open_graph
from qubit_flow_cases import (
    ON_AXIS,
    PLANES,
    brute_force,
    g_flow_without_cv_flow,
    line_without_its_z_correction,
    random_labels,
    random_measurements,
)
from qubit_pattern_cases import every_branch, oracle_branch, same_up_to_phase

from qassian.errors import InputError
from qassian.mbqc import Graph, OpenGraph, QubitFlow, QubitPattern, find_cv_flow, graphs
from qassian.mbqc.qubit_flows import AXES, LABELS, find_qubit_flow, flow_of_pattern, pauli_label, qubit_causal_flow
from qassian.mbqc.qubit_patterns import C, E, M, N, X, Z
from qassian.reference import qubit_dense as dense

TOL = 1e-10


def random_states(seed: int, nodes: tuple[int, ...]) -> dict[int, np.ndarray]:
    """A random pure state for each node of ``nodes`` (the inputs; on ``|+⟩`` a wrong ``X`` would not show)."""
    rng = np.random.default_rng(seed)
    vectors = {n: rng.normal(size=2) + 1j * rng.normal(size=2) for n in nodes}
    return {n: v / np.linalg.norm(v) for n, v in vectors.items()}


def deterministic(pattern: QubitPattern) -> bool:
    """Whether every branch of ``pattern``, on random input states, has the same probability and the same output state
    up to a phase."""
    branches = list(every_branch(pattern, random_states(5, pattern.inputs)))
    _, first_probability, first = branches[0]
    return all(abs(q - first_probability) < TOL and same_up_to_phase(psi, first) for _, q, psi in branches)


# ----------------------------------------------------------------------------- labels
def test_pauli_labels():
    """Multiples of π/2 lie on the axes of their plane; other angles keep the plane."""
    for axis, measurements in ON_AXIS.items():
        for plane, angle in measurements:
            observable = dense.plane_observable(plane, angle)
            assert np.allclose(np.abs(observable), np.abs(dense.gate(axis)), rtol=0, atol=1e-15)
            assert pauli_label(plane, angle) == axis
            assert pauli_label(plane, angle + 4 * math.pi) == axis
    assert [pauli_label(plane, 0.3) for plane in PLANES] == list(PLANES)
    assert pauli_label("XY", math.pi / 2 + 1e-9) == "XY"
    with pytest.raises(InputError, match="plane must be one of"):
        pauli_label("ZX", 0.0)


# ----------------------------------------------------------------------------- search
@pytest.mark.parametrize("seed", range(60))
def test_search_agrees_with_brute_force(seed):
    """Random open graphs of 2 to 5 nodes, with planes only (even seeds) or any label (odd seeds): a flow is found
    exactly when some order and some correction sets satisfy the definition."""
    rng = np.random.default_rng(seed)
    og = random_open_graph(rng, int(rng.integers(2, 6)), weighted=False)
    labels = random_labels(rng, og, LABELS if seed % 2 else PLANES)
    assert (find_qubit_flow(og, labels) is not None) == brute_force(og, labels)


@pytest.mark.parametrize("seed", range(30))
def test_layers_are_the_fewest_possible(seed):
    """A node of layer ``k`` cannot join layer ``k − 1``: no correction set corrects it when only the layers below
    ``k − 1`` are still unmeasured (enumeration)."""
    rng = np.random.default_rng(1000 + seed)
    og = random_open_graph(rng, 5, weighted=False)
    labels = random_labels(rng, og, PLANES)
    flow = find_qubit_flow(og, labels)
    if flow is None:
        return
    for k, layer in enumerate(flow.layers[2:], start=2):
        resolved = [n for lower in flow.layers[: k - 1] for n in lower]
        for u in layer:  # u alone in a layer just above the resolved nodes: not correctable
            sub = {v: labels[v] for v in og.measured if v not in resolved}
            assert not correctable_last(og, u, sub)


def correctable_last(og: OpenGraph, u: int, past: dict[int, str]) -> bool:
    """Whether some set of prepared nodes corrects ``u`` when every node of ``past`` (planes) is already measured."""
    adjacency = np.asarray(og.graph.adjacency).astype(int)
    index = {n: k for k, n in enumerate(og.nodes)}
    for size in range(1, len(og.prepared) + 1):
        for p in itertools.combinations(og.prepared, size):
            odd = {v for v in past if adjacency[index[v], [index[n] for n in p]].sum() % 2}
            own = {"XY": (False, True), "XZ": (True, True), "YZ": (True, False)}[past[u]]
            if (set(p) | odd) & set(past) <= {u} and (u in p, u in odd) == own:
                return True
    return False


def test_flow_of_the_line_is_causal():
    """The line 0-1-2-3 from input 0 to output 3: each node corrected by the next one."""
    og = OpenGraph(graphs.line(4), [0], [3])
    flow = find_qubit_flow(og)
    assert flow is not None and flow.is_causal and flow == qubit_causal_flow(og)
    assert flow.corrections == {0: {1}, 1: {2}, 2: {3}}
    assert flow.layers == ((3,), (2,), (1,), (0,)) and flow.depth == 3 and flow.order == (0, 1, 2)
    assert flow.x_corrections(0) == {1} and flow.z_corrections(0) == {2} and flow.odd(0) == {0, 2}


def test_figure_2_of_browne_et_al():
    """Inputs a, b, c (0-2), outputs d, e, f (3-5), edges ad, af, bd, be, bf, ce, cf. The g-flow of the caption,
    ``g(a) = {d}``, ``g(b) = {e}``, ``g(c) = {d, f}``, is accepted and measures a, b, c one after the other; there is no
    causal flow, as the paper says. The search finds a shorter flow: all three at once, with ``p(a) = {e, f}``
    (``Odd = {b, c} Δ {a, b, c} = {a}``) and ``p(b) = {d, e, f}``."""
    a, b, c, d, e, f = range(6)
    og = OpenGraph(Graph.from_edges(6, [(a, d), (a, f), (b, d), (b, e), (b, f), (c, e), (c, f)]), [a, b, c], [d, e, f])
    flow = QubitFlow(og, {a: {d}, b: {e}, c: {d, f}})
    assert flow.order == (a, b, c) and not flow.is_causal
    assert find_qubit_flow(og) == QubitFlow(og, {a: {e, f}, b: {d, e, f}, c: {d, f}})
    assert find_qubit_flow(og).depth == 1
    assert qubit_causal_flow(og) is None


def test_a_g_flow_without_cv_flow():
    """The graph of ``g_flow_without_cv_flow``: a g-flow of two layers; no CV flow, because the integer relation between
    the rows of its measured nodes holds with a non-zero coefficient on each. Conversely the hexagon has a CV flow and
    no g-flow (Booth and Markham 2023, Prop. 26); the paper's own example of the first case has neither."""
    og = g_flow_without_cv_flow()
    flow = find_qubit_flow(og)
    assert flow is not None and flow.layers == ((1, 2, 3), (6,), (0, 4, 5))
    assert find_cv_flow(og) is None
    rows = og.graph.adjacency[np.ix_([0, 4, 5, 6], [1, 2, 3])]
    assert np.array_equal(np.array([1, 1, -1, -2]) @ rows, [0, 0, 0])
    assert brute_force(og, dict.fromkeys(og.measured, "XY"))
    hexagon, cube = proposition_26(), proposition_25()
    assert find_qubit_flow(hexagon) is None and find_cv_flow(hexagon) is not None
    assert find_qubit_flow(cube) is None and find_cv_flow(cube) is None


def test_a_pauli_flow_without_g_flow():
    """The triangle 0-1-2 with input 0 and output 2. With both nodes in ``XY`` it has no flow: one output cannot correct
    two nodes it is joined to. Along ``X``, node 1 absorbs the ``X`` of its own stabiliser: ``p(0) = {1}`` corrects
    node 0 with ``Z`` on the output."""
    og = OpenGraph(graphs.ring(3), [0], [2])
    assert find_qubit_flow(og) is None and not brute_force(og, {0: "XY", 1: "XY"})
    flow = find_qubit_flow(og, {1: "X"})
    assert flow is not None and flow.corrections == {0: {1}, 1: {1, 2}}
    assert (flow.x_corrections(0), flow.z_corrections(0)) == (set(), {2})
    assert deterministic(flow.to_pattern({0: ("XY", 0.7)}))


# ----------------------------------------------------------------------------- to a pattern
@pytest.mark.parametrize("seed", range(80))
def test_flow_patterns_are_deterministic_and_come_back(seed):
    """Random open graphs of up to 6 nodes with a flow, at random angles: every branch of the flow's pattern has
    probability ``2^{−n}`` and the state of the branch 0…0, where no correction acts. The flow read back from the
    pattern, and from its signal-shifted form, gives the same corrections as the pattern."""
    rng = np.random.default_rng(2000 + seed)
    flow = None
    while flow is None:
        og = random_open_graph(rng, int(rng.integers(2, 7)), weighted=False)
        labels = random_labels(rng, og, LABELS if seed % 2 else PLANES)
        flow = find_qubit_flow(og, labels)
    measurements = random_measurements(rng, labels)
    pattern = flow.to_pattern(measurements)
    assert pattern.measurements == measurements and pattern.open_graph().graph.edges == og.graph.edges
    for _, probability, _ in every_branch(pattern, random_states(5, pattern.inputs)):
        assert abs(probability - 2.0 ** -len(labels)) < TOL
    assert deterministic(pattern)

    back = flow_of_pattern(pattern, pauli=bool(seed % 2))
    assert back is not None and back.labels == labels
    assert same_branches(pattern, back.to_pattern(measurements))
    shifted, _ = pattern.standardize().shift_signals()
    focused = flow_of_pattern(shifted, pauli=bool(seed % 2))
    assert focused is not None and deterministic(focused.to_pattern(measurements))


def same_branches(a: QubitPattern, b: QubitPattern) -> bool:
    """Whether two patterns give the same probability and state on every branch, for random input states (their
    measurements may be ordered differently)."""
    states = random_states(6, a.inputs)
    for bits, q, psi in every_branch(a, states):
        other_q, other_psi = oracle_branch(b, bits, states)
        if abs(q - other_q) > TOL or not same_up_to_phase(psi, other_psi):
            return False
    return True


def test_without_its_corrections_the_pattern_is_not_deterministic():
    """The same pattern with its corrections removed depends on the outcomes, and comes from no flow."""
    flow = find_qubit_flow(OpenGraph(graphs.line(3), [0], [2]))
    assert flow is not None
    pattern = flow.to_pattern({0: ("XY", 0.4), 1: ("XY", -0.9)})
    bare = QubitPattern([c for c in pattern.commands if not isinstance(c, (X, Z))], pattern.inputs)
    assert deterministic(pattern) and not deterministic(bare) and flow_of_pattern(bare) is None


@pytest.mark.parametrize("pauli", [False, True], ids=["planes", "pauli"])
@pytest.mark.parametrize("seed", range(30))
def test_a_flow_is_read_only_from_deterministic_patterns(seed, pauli):
    """The pattern of a random flow with one correction removed: if a flow is still read from it, the dense oracle
    finds it deterministic. In the planes, at angles that are not special, the removal always shows: no flow."""
    rng = np.random.default_rng(3000 + seed)
    corrections: list[int] = []
    while not corrections:
        og = random_open_graph(rng, int(rng.integers(3, 7)), weighted=False)
        labels = random_labels(rng, og, LABELS if pauli else PLANES)
        flow = find_qubit_flow(og, labels)
        if flow is None:
            continue
        pattern = flow.to_pattern(random_measurements(rng, labels))
        corrections = [k for k, c in enumerate(pattern.commands) if isinstance(c, (X, Z))]
    removed = int(rng.choice(corrections))
    damaged = QubitPattern([c for k, c in enumerate(pattern.commands) if k != removed], pattern.inputs)
    if flow_of_pattern(damaged, pauli=pauli) is not None:
        assert pauli and deterministic(damaged)
    elif not pauli:
        assert not deterministic(damaged)


def test_both_kinds_of_correction_are_read():
    """The line with its ``X`` corrections and without a ``Z`` correction is not deterministic, and has no flow."""
    pattern = line_without_its_z_correction()
    assert not deterministic(pattern) and flow_of_pattern(pattern) is None


def test_the_flow_of_a_line_is_the_hand_written_chain():
    """The pattern of the line's flow with its corrections merged is the standard form of wires corrected at once
    (written by hand in Q2, checked there against ``J(α) = H RZ(−α)``)."""
    angles = (0.3, -1.1, 2.0)
    chain = []
    for k, angle in enumerate(angles):
        chain += [N(k + 1), E(k, k + 1), M(k, "XY", angle), X(k + 1, frozenset({k}))]
    flow = find_qubit_flow(OpenGraph(graphs.line(4), [0], [3]))
    assert flow is not None
    pattern = flow.to_pattern({k: ("XY", angle) for k, angle in enumerate(angles)})
    by_hand = QubitPattern(chain, [0])
    assert str(pattern.standardize()) == str(by_hand.standardize())
    assert flow_of_pattern(by_hand) == flow


def test_default_measurements_fit_their_labels():
    """Without measurements, each node is measured at angle 0 of its plane or along its axis."""
    og = OpenGraph(Graph.from_edges(3, [(0, 2), (1, 2)]), [], [2])
    for label in LABELS:
        flow = find_qubit_flow(og, {0: label, 1: "Z"})
        if flow is not None:
            plane, angle = flow.to_pattern().measurements[0]
            assert (pauli_label(plane, angle) if label in AXES else plane) == label


# ----------------------------------------------------------------------------- the way back
def test_the_flow_of_a_pattern_with_cliffords():
    """A Hadamard before a measurement changes its plane (``XY`` at α becomes ``YZ``); the flow is read in standard
    form. Node 1, measured in ``YZ``, corrects itself: ``p(1) = {1}``."""
    pattern = QubitPattern([N(1), E(0, 1), C(1, 6), M(1, "XY", 0.4), Z(0, frozenset({1}))], [0])
    flow = flow_of_pattern(pattern)
    assert flow is not None and flow.labels == {1: "YZ"} and flow.corrections == {1: {1}}
    assert deterministic(pattern)


def test_a_correction_on_an_input_comes_from_no_flow():
    """``X`` on an input node completes no stabiliser: the pattern is not deterministic and has no flow."""
    pattern = QubitPattern([N(1), E(0, 1), M(1, "XY", 0.4), X(0, frozenset({1}))], [0])
    assert flow_of_pattern(pattern) is None and not deterministic(pattern)


def test_pauli_corrections_that_leave_no_trace_are_found():
    """The line 0-1-2-3 with 1 and 2 measured along ``X`` (a teleportation): ``p(0) = {1, 3}`` has ``Odd = {0}``,
    and its ``X`` on node 1 is absorbed. Only ``X`` on the output appears in the pattern. Read with
    planes it comes from no flow; read with ``pauli=True``, node 1 is found again."""
    og = OpenGraph(Graph.from_edges(4, [(0, 1), (1, 2), (2, 3)]), [0], [3])
    flow = find_qubit_flow(og, {1: "X", 2: "X"})
    assert flow is not None and flow.depth == 1 and flow.x_corrections(0) == {3}
    pattern = flow.to_pattern({0: ("XY", 0.7)})
    assert deterministic(pattern)
    assert flow_of_pattern(pattern) is None
    back = flow_of_pattern(pattern, pauli=True)
    assert back is not None and back.corrections[0] == flow.corrections[0] == {1, 3}


# ----------------------------------------------------------------------------- errata
def test_the_printed_condition_p3_of_browne_et_al_is_not_enough():
    """Nodes 0 (``Y``) and 1 (``XY``), both joined to the output 2, with ``p(0) = {0}``, ``p(1) = {2}``, 0 measured
    first. As printed, (P3) of Def. 5 only asks that a past ``Y`` node of ``p`` be in ``Odd(p)``: node 0 is not in
    ``p(1)``, so it asks nothing. But ``Odd(p(1)) = {0, 1}`` puts ``Z`` on node 0, which flips its outcome: the pattern
    of Theorem 4 is not deterministic. The equivalence of Simmons (2021), Def. 4.1, asks node 1 to be measured
    first; the same correction sets then give a deterministic pattern."""
    og = OpenGraph(Graph.from_edges(3, [(0, 2), (1, 2)]), [], [2])
    measurements = [M(0, "XY", math.pi / 2), Z(2, frozenset({0})), M(1, "XY", 0.7), X(2, frozenset({1}))]
    printed = QubitPattern([N(0), N(1), N(2), E(0, 2), E(1, 2), *measurements])
    assert not deterministic(printed) and flow_of_pattern(printed, pauli=True) is None
    flow = QubitFlow(og, {0: {0}, 1: {2}}, {0: "Y"})
    assert flow.layers == ((2,), (0,), (1,))
    assert deterministic(flow.to_pattern({1: ("XY", 0.7)}))


def test_a_correction_leaves_out_the_corrected_node():
    """Theorem 2 of Browne et al. writes ``Z`` on ``Odd(g(i))``, which holds ``i`` itself in ``XY``: taken literally, the
    pattern acts on a measured node and is refused; the flow's ``Z`` corrections leave ``i`` out."""
    flow = QubitFlow(OpenGraph(graphs.line(2), [0], [1]), {0: {1}})
    assert flow.odd(0) == {0} and flow.z_corrections(0) == set()
    pattern = flow.to_pattern()
    with pytest.raises(InputError, match="0"):
        QubitPattern([*pattern.commands, *(Z(v, frozenset({0})) for v in flow.odd(0))], [0])


# ----------------------------------------------------------------------------- errors
def test_wrong_correction_sets_are_refused():
    """A missing node, an input, a set that does not flip the measurement, and sets that fit no order."""
    og = OpenGraph(graphs.line(3), [0], [2])
    with pytest.raises(InputError, match=r"measured nodes \[0, 1\] exactly"):
        QubitFlow(og, {0: {1}})
    with pytest.raises(InputError, match=r"node 1 holds \[0\], inputs or unknown nodes"):
        QubitFlow(og, {0: {1}, 1: {0}})
    with pytest.raises(InputError, match="puts I on it, which does not flip every XY measurement"):
        QubitFlow(og, {0: {2}, 1: {2}})
    with pytest.raises(InputError, match="puts Z on it, which does not flip every YZ measurement"):
        QubitFlow(og, {0: {1}, 1: {2}}, {1: "YZ"})
    with pytest.raises(InputError, match="fit no measurement order"):
        QubitFlow(OpenGraph(graphs.ring(3), [], [2]), {0: {1}, 1: {0}})


def test_invalid_inputs():
    """Weights other than 1, self-loops, unknown labels and nodes, measurements that do not fit, other preparations."""
    for graph in (graphs.line(3, 0.5), Graph([[1, 1], [1, 0]]), Graph([[0, 1j], [1j, 0]])):
        og = OpenGraph(graph, [], [1])
        for call in (find_qubit_flow, qubit_causal_flow, lambda og: QubitFlow(og, {0: {1}})):
            with pytest.raises(InputError, match="edges all have weight 1"):
                call(og)
    line = OpenGraph(graphs.line(3), [0], [2])
    with pytest.raises(InputError, match=r"labels name nodes that are not measured: \[2\]"):
        find_qubit_flow(line, {2: "XY"})
    with pytest.raises(InputError, match="label of node 1 must be one of"):
        find_qubit_flow(line, {1: "ZX"})
    flow = find_qubit_flow(line, {1: "X"})
    assert flow is not None
    with pytest.raises(InputError, match="node 2 is not measured"):
        flow.to_pattern({2: ("XY", 0.0)})
    for call in (flow.odd, flow.x_corrections, flow.z_corrections):
        with pytest.raises(InputError, match="node 2 is not measured"):
            call(2)
    with pytest.raises(InputError, match=r"node 1 is labelled X, which the measurement \(XY, 0.3\) does not fit"):
        flow.to_pattern({1: ("XY", 0.3)})
    with pytest.raises(InputError, match=r"node 0 is labelled XY, which the measurement \(YZ, 0.3\) does not fit"):
        flow.to_pattern({0: ("YZ", 0.3)})
    with pytest.raises(InputError, match=r"node 1 is prepared in \(XY, 0.2\)"):
        flow_of_pattern(QubitPattern([N(1, "XY", 0.2), E(0, 1), M(0), X(1, frozenset({0}))], [0]))
