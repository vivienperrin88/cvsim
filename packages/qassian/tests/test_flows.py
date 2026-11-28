"""qassian.mbqc.flows (S16): CV flow, its search and check, causal flow, and the pattern of a flow.

Independent references:

* **The paper's numbers** (Booth and Markham, Quantum 7, 1146, 2023): the corrections of Fig. 2,
  checked by hand against the flow equations before being written here; the graph of Prop. 25
  (a g-flow but no CV flow) and the hexagon of Prop. 26 (a CV flow but no g-flow).
* **Brute force**: an open graph has a CV flow if and only if some total order of its measured nodes
  can be corrected (a total order is a partial order whose only linear extension is itself). The
  test enumerates every order and solves each equation with ``numpy.linalg.lstsq``, independently
  of the search by layers.
* **S15's hand-written gadgets**: the pattern of the flow of a line or of the CZ-gadget graph is
  the wire, the chain or the CZ gadget, written by hand and checked in S15 against a closed form
  and the Fock oracle.
* **Determinism**: the output of a flow's pattern does not depend on the outcomes in the ideal limit;
  at finite squeezing the dependence falls as ``e^{−2r}`` (the ratio at ``r`` and ``r + 1`` is
  ``e²``), while without the corrections it does not fall at all.

Tolerances: the flow equations are solved from small integer or random matrices of norm below 10:
round-off ~1e-15, so 1e-12. Backend runs as in ``test_patterns.py``: 1e-12 relative to ``e^{2r}``.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from qassian import backends, ir
from qassian.errors import InputError
from qassian.gaussian import symplectic as sy
from qassian.mbqc import Graph, OpenGraph, Pattern, gadgets, graphs, to_program
from qassian.mbqc.flows import CVFlow, causal_flow, check_order, correction_matrix, find_cv_flow
from qassian.mbqc.patterns import M, X, Z

TOL = 1e-12


# ----------------------------------------------------------------------------- the paper's graphs
def figure_2() -> OpenGraph:
    """Booth and Markham, Fig. 2: inputs a, b, c (0-2), middle d, e, f (3-5), outputs g, h, i (6-8)."""
    a, b, c, d, e, f, g, h, i = range(9)
    edges = [
        (a, d, 3), (a, e, 1), (b, e, 1), (b, f, 1), (c, d, 6), (c, f, 4),
        (d, g, 3), (d, h, 1), (e, g, 2), (e, i, 4), (f, h, 1), (f, i, 1),
    ]  # fmt: skip
    return OpenGraph(Graph.from_edges(9, edges), inputs=[a, b, c], outputs=[g, h, i])


def proposition_25() -> OpenGraph:
    """Booth and Markham, Prop. 25: the cube without one vertex; measured 0-3 (0 the centre), outputs 4-6.

    The adjacency is read from the correction matrices printed in the proof (rows: centre, then the
    three outer measured nodes; columns: the three outputs).
    """
    edges = [(0, 4), (0, 5), (0, 6), (1, 4), (1, 5), (2, 4), (2, 6), (3, 5), (3, 6)]
    return OpenGraph(Graph.from_edges(7, edges), inputs=[], outputs=[4, 5, 6])


def proposition_26() -> OpenGraph:
    """Booth and Markham, Prop. 26: the hexagon, every other node an output (1, 3, 5), no inputs."""
    return OpenGraph(graphs.ring(6), inputs=[], outputs=[1, 3, 5])


def test_figure_2_corrections_are_the_papers():
    """The search finds the two layers of Fig. 2 and the corrections printed there: ``c(1_a) = (2/9, 1/3, −1/3)``,
    ``c(1_b) = (−2/9, 2/3, 1/3)``, ``c(1_c) = (1/18, −1/6, 1/6)`` on d, e, f, and ``c(1_d) = (2/7, 1/7, −1/7)``,
    ``c(1_e) = (1/14, −3/14, 3/14)``, ``c(1_f) = (−2/7, 6/7, 1/7)`` on g, h, i. The matrices are invertible, so
    both methods give them."""
    expected = {
        0: (2 / 9, 1 / 3, -1 / 3), 1: (-2 / 9, 2 / 3, 1 / 3), 2: (1 / 18, -1 / 6, 1 / 6),
        3: (2 / 7, 1 / 7, -1 / 7), 4: (1 / 14, -3 / 14, 3 / 14), 5: (-2 / 7, 6 / 7, 1 / 7),
    }  # fmt: skip
    for method in ("l2", "l1"):
        flow = find_cv_flow(figure_2(), method)
        assert flow is not None and flow.layers == ((6, 7, 8), (3, 4, 5), (0, 1, 2)) and flow.depth == 2
        for j, values in expected.items():
            targets = (3, 4, 5) if j < 3 else (6, 7, 8)
            got = [flow.corrections[j].get(k, 0.0) for k in targets]
            assert np.allclose(got, values, rtol=0, atol=TOL), (j, got)


def test_figure_2_correction_matrix_of_layer_2():
    """The correction matrix of the past ``{a, b, c}`` is the ``A_{L2}`` printed in Fig. 2(a)."""
    matrix, rows, cols = correction_matrix(figure_2(), [0, 1, 2])
    assert rows == (0, 1, 2) and cols == (3, 4, 5, 6, 7, 8)
    assert np.array_equal(matrix, [[3, 1, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0], [6, 0, 4, 0, 0, 0]])


def test_proposition_25_has_no_cv_flow():
    """The cube without a vertex has no CV flow: neither the search nor any of the 24 orders corrects it."""
    og = proposition_25()
    assert find_cv_flow(og) is None and causal_flow(og) is None
    assert not brute_force(og)


def test_proposition_26_has_a_cv_flow_of_depth_one():
    """The hexagon has a CV flow, and it measures its three nodes at once: each corrected by ``±½`` on the three
    outputs (``c = (½, −½, ½)`` for node 0 on outputs 1, 3, 5). The paper calls its depth-2 flow unique up to
    rotations: it is not the only one (CONVENTIONS.md, errata). Measured one by one, the last node gets the
    correction of the figure, ``(−½, ½, ½)`` on outputs 1, 3, 5 (the figure labels the stabiliser it completes,
    ``X(+m/2)``, where eq. 38 applies ``X(−c m)``)."""
    og = proposition_26()
    flow = find_cv_flow(og)
    assert flow is not None and flow.layers == ((1, 3, 5), (0, 2, 4))
    assert np.allclose([flow.corrections[0][k] for k in (1, 3, 5)], [0.5, -0.5, 0.5], rtol=0, atol=TOL)
    assert causal_flow(og) is None and brute_force(og)
    one_by_one = check_order(og, [0, 2, 4])
    assert one_by_one is not None
    assert np.allclose([one_by_one.corrections[4][k] for k in (1, 3, 5)], [-0.5, 0.5, 0.5], rtol=0, atol=TOL)


# ----------------------------------------------------------------------------- brute force
def brute_force(og: OpenGraph) -> bool:
    """Whether some total order of the measured nodes satisfies Def. 6, with ``numpy.linalg.lstsq``."""
    A = og.graph.adjacency
    index = {n: k for k, n in enumerate(og.nodes)}
    for order in itertools.permutations(og.measured):
        ok = True
        for i in range(len(order)):
            past = list(order[: i + 1])
            cols = [index[n] for n in og.nodes if n not in past and n not in og.inputs]
            rows = [index[n] for n in past]
            target = np.zeros(len(rows))
            target[-1] = 1.0
            if not cols:
                ok = False
                break
            sub = A[np.ix_(rows, cols)]
            c = np.linalg.lstsq(sub, target, rcond=None)[0]
            if np.abs(sub @ c - target).max() > 1e-9:
                ok = False
                break
        if ok:
            return True
    return False


def random_open_graph(rng: np.random.Generator, n: int) -> OpenGraph:
    """A random weighted graph on ``n`` nodes (edge probability ½, weights in ±[0.5, 2]) with random inputs and
    outputs (at least one output)."""
    edges = [
        (j, k, float(rng.choice([-1, 1]) * rng.uniform(0.5, 2)))
        for j in range(n)
        for k in range(j + 1, n)
        if rng.random() < 0.5
    ]
    nodes = rng.permutation(n)
    n_out = int(rng.integers(1, n))
    outputs = sorted(int(v) for v in nodes[:n_out])
    inputs = sorted(int(v) for v in rng.choice(n, size=int(rng.integers(0, n_out + 1)), replace=False))
    return OpenGraph(Graph.from_edges(n, edges), inputs=inputs, outputs=outputs)


@pytest.mark.parametrize("seed", range(40))
def test_search_agrees_with_brute_force(seed):
    """On random open graphs of 3 to 6 nodes, the search finds a flow exactly when some total order can be
    corrected; every flow it returns satisfies the flow equations (they are checked when it is built), and so
    does the flow of every order the brute force accepts."""
    rng = np.random.default_rng(seed)
    og = random_open_graph(rng, int(rng.integers(3, 7)))
    flow = find_cv_flow(og)
    exists = brute_force(og)
    assert (flow is not None) == exists
    if exists:
        assert any(check_order(og, order) is not None for order in itertools.permutations(og.measured))


@pytest.mark.parametrize("seed", range(40))
def test_l1_and_l2_corrections(seed):
    """Both methods solve the same equations, the L2 correction has the least Euclidean norm and the L1 correction
    the least sum of absolute values, each compared with the other."""
    rng = np.random.default_rng(100 + seed)
    og = random_open_graph(rng, int(rng.integers(4, 7)))
    l2, l1 = find_cv_flow(og, "l2"), find_cv_flow(og, "l1")
    assert (l2 is None) == (l1 is None)
    if l2 is None or l1 is None:
        return
    assert l2.layers == l1.layers
    for j in og.measured:
        a, b = np.array(list(l2.corrections[j].values())), np.array(list(l1.corrections[j].values()))
        assert np.sum(a**2) <= np.sum(b**2) + 1e-12
        assert np.sum(np.abs(b)) <= np.sum(np.abs(a)) + 1e-9


def test_l1_correction_is_sparse_where_l2_is_not():
    """Node 0 joined to outputs 1 and 2 with weights 1 and 2: the minimum-norm correction is ``(1, 2)/5``, the
    least-L1 one ``(0, ½)``, both with ``(A c)_0 = 1``."""
    og = OpenGraph(Graph.from_edges(3, [(0, 1, 1.0), (0, 2, 2.0)]), inputs=[0], outputs=[1, 2])
    l2, l1 = find_cv_flow(og, "l2"), find_cv_flow(og, "l1")
    assert l2 is not None and l1 is not None
    assert np.allclose([l2.corrections[0][1], l2.corrections[0][2]], [0.2, 0.4], rtol=0, atol=TOL)
    assert l1.corrections[0] == {2: pytest.approx(0.5, abs=TOL)}


# ----------------------------------------------------------------------------- causal flow
def test_causal_flow_of_a_line_and_of_a_grid():
    """A line from input 0 to output 3 has the causal flow ``f(j) = j + 1``, corrected by ``1/w``; a causal flow is a
    CV flow (its corrections pass the check) with corrections on one node each."""
    flow = causal_flow(OpenGraph(graphs.line(4, 2.0), [0], [3]))
    assert flow is not None and flow.is_causal
    assert flow.corrections == {0: {1: 0.5}, 1: {2: 0.5}, 2: {3: 0.5}} and flow.layers == ((3,), (2,), (1,), (0,))
    grid = OpenGraph(graphs.grid(2, 3), inputs=[0, 3], outputs=[2, 5])
    g = causal_flow(grid)
    assert g is not None and g.is_causal and g.depth == 2 and find_cv_flow(grid) is not None


def test_a_cv_flow_without_causal_flow_is_not_causal():
    """The CV flow of the hexagon corrects onto three nodes: not causal."""
    flow = find_cv_flow(proposition_26())
    assert flow is not None and not flow.is_causal


# ----------------------------------------------------------------------------- flow to pattern
def same_pattern(p: Pattern, q: Pattern) -> bool:
    """Same commands up to round-off in the coefficients of the corrections."""
    if p.inputs != q.inputs or len(p.commands) != len(q.commands):
        return False
    for a, b in zip(p.commands, q.commands, strict=True):
        if type(a) is not type(b):
            return False
        for name, va in vars(a).items():
            vb = getattr(b, name)
            if isinstance(va, ir.Poly) or isinstance(vb, ir.Poly):
                if not isinstance(va, ir.Poly) or not isinstance(vb, ir.Poly) or va.refs != vb.refs:
                    return False
                if any(abs(ca - cb) > TOL for (_, ca), (_, cb) in zip(va.terms, vb.terms, strict=True)):
                    return False
            elif not math.isclose(va, vb, rel_tol=0, abs_tol=TOL):
                return False
    return True


@pytest.mark.parametrize("w", [1.0, -0.7, 1.6])
def test_the_flow_of_a_line_is_the_wire_and_the_chain(w):
    """The pattern of the flow of one edge is S15's wire; of three edges, the chain, with the measurements given."""
    one = find_cv_flow(OpenGraph(graphs.line(2, w), [0], [1]))
    assert one is not None
    assert same_pattern(one.to_pattern(1.2, {0: (0.3, -0.4)}), gadgets.wire(1.2, w, 0.3, -0.4))
    three = find_cv_flow(OpenGraph(graphs.line(4, w), [0], [3]))
    assert three is not None
    steps = [(0.1, 0.2), (-0.3, 0.0), (0.0, 0.5)]
    p = three.to_pattern(0.8, {k: s for k, s in enumerate(steps)})
    assert same_pattern(p.standardize(), gadgets.chain(0.8, steps, w).standardize())


@pytest.mark.parametrize("g", [0.7, -1.1])
def test_the_flow_of_the_cz_gadget_graph_is_the_cz_gadget(g):
    """Inputs 0, 1 wired to outputs 2, 3 joined by ``g``: the flow's pattern is S15's CZ gadget, its ``Z`` corrections
    ``−g m/w`` coming from eq. (39)."""
    og = OpenGraph(Graph.from_edges(4, [(0, 2, 1.3), (1, 3, 1.3), (2, 3, g)]), inputs=[0, 1], outputs=[2, 3])
    flow = find_cv_flow(og)
    assert flow is not None and flow.z_corrections(0) == {3: pytest.approx(g / 1.3, abs=TOL)}
    assert same_pattern(flow.to_pattern(1.0), gadgets.cz_gadget(1.0, g, 1.3))


def output_spread(pattern: Pattern, r_inputs: list[ir.Op], outcomes: list[dict[str, float]]) -> float:
    """Largest difference of the output means over the given outcomes, and of the covariances."""
    states = [backends.run(to_program(pattern, r_inputs), "gaussian", outcomes=o).state for o in outcomes]
    ref = states[0]
    return max(max(float(np.abs(s.mean - ref.mean).max()), float(np.abs(s.cov - ref.cov).max())) for s in states)


def uncorrected(pattern: Pattern) -> Pattern:
    return Pattern([c for c in pattern.commands if not isinstance(c, (X, Z))], pattern.inputs)


def random_inputs(seed: int, nodes: list[int]) -> list[ir.Op]:
    rng = np.random.default_rng(seed)
    ops = [ir.op("Symplectic", nodes, S=sy.random_symplectic(rng, len(nodes), 0.5))] if nodes else []
    return ops + [ir.op("X", n, s=float(rng.normal())) for n in nodes]


def hexagon_with_inputs() -> OpenGraph:
    """The hexagon of Prop. 26 with its measured nodes as inputs, so that ``|I| = |O|``."""
    return OpenGraph(graphs.ring(6), inputs=[0, 2, 4], outputs=[1, 3, 5])


@pytest.mark.parametrize("graph", ["figure_2", "hexagon_with_inputs"])
def test_flow_patterns_are_deterministic_in_the_ideal_limit(graph):
    """The output state of the flow's pattern for three sets of outcomes differs by an amount that falls as
    ``e^{−2r}`` (ratio ``e²`` from ``r = 4`` to ``r = 5``, within 2 %); without the corrections it does not fall (it
    stays above 0.1). Measurements carry ``α, β`` so that the corrections matter through the standard-form rules.

    The paper proves convergence when ``|I| = |O|`` (Sec. 3): with fewer inputs the output variances grow as
    ``e^{2r}`` and there is no limit state, so the hexagon of Prop. 26 is used with its measured nodes as inputs."""
    og = {"figure_2": figure_2, "hexagon_with_inputs": hexagon_with_inputs}[graph]()
    flow = find_cv_flow(og)
    assert flow is not None
    settings = {j: (0.1 * j, 0.05 * (j % 3)) for j in og.measured}
    inputs = random_inputs(3, list(og.inputs))
    rng = np.random.default_rng(7)
    outcomes = [{f"m{j}": float(rng.normal(0, 2)) for j in og.measured} for _ in range(3)]
    spread = [output_spread(flow.to_pattern(r, settings), inputs, outcomes) for r in (4.0, 5.0)]
    assert spread[0] / spread[1] == pytest.approx(math.e**2, rel=0.02)
    assert output_spread(uncorrected(flow.to_pattern(5.0, settings)), inputs, outcomes) > 0.1


# ----------------------------------------------------------------------------- checks and errors
def test_a_wrong_flow_is_rejected():
    """Building a flow checks it: outputs not first, a node missing, a correction on a measured node or an input, and
    a correction with back-action are each refused with a message naming the problem."""
    og = OpenGraph(graphs.line(3), [0], [2])
    good = {0: {1: 1.0}, 1: {2: 1.0}}
    assert CVFlow(og, [(2,), (1,), (0,)], good).order == (0, 1)
    cases = [
        ([(1,), (2,), (0,)], good, "start with the outputs"),
        ([(2,), (1, 0)], {1: {2: 1.0}}, "measured nodes"),
        ([(2,), (1,), (0,)], {0: {1: 1.0}, 1: {0: 1.0}}, "measured or inputs"),
        ([(2,), (1,), (0,)], {0: {1: 2.0}, 1: {2: 1.0}}, r"\(A c\)_0 = 2"),
        ([(2,), (0, 1)], {0: {2: 1.0}, 1: {2: 1.0}}, r"\(A c\)_"),
    ]
    for layers, corrections, match in cases:
        with pytest.raises(InputError, match=match):
            CVFlow(og, layers, corrections)


def test_invalid_inputs():
    """Complex weights, self-loops, an unknown method, an order that is not the measured nodes, a past naming an
    unknown node, and ``to_pattern`` arguments naming the wrong nodes raise InputError naming the problem."""
    og = OpenGraph(graphs.line(3), [0], [2])
    flow = find_cv_flow(og)
    assert flow is not None
    complex_graph = OpenGraph(Graph([[0, 1j], [1j, 0]]), [0], [1])
    loop = OpenGraph(Graph([[1.0, 1.0], [1.0, 0.0]]), [0], [1])
    cases = [
        (lambda: find_cv_flow(complex_graph), "real edge weights"),
        (lambda: causal_flow(loop), "self-loops"),
        (lambda: find_cv_flow(og, "l3"), "method"),
        (lambda: check_order(og, [0]), "measured nodes"),
        (lambda: check_order(og, [0, 1], "x"), "method"),
        (lambda: correction_matrix(og, [7]), "past"),
        (lambda: flow.to_pattern({1: 1.0}), "prepared nodes"),
        (lambda: flow.to_pattern(1.0, {2: (0.0, 0.0)}), "not measured"),
        (lambda: flow.z_corrections(2), "not measured"),
    ]
    for call, match in cases:
        with pytest.raises(InputError, match=match):
            call()


def test_check_order_refuses_an_order_that_cannot_be_corrected():
    """On a line read backwards (output side first) the first node measured has no node left to correct onto."""
    og = OpenGraph(graphs.line(3), [0], [2])
    assert check_order(og, [1, 0]) is None and check_order(og, [0, 1]) is not None


def test_measurements_are_the_given_ones():
    """``to_pattern`` measures each node with its ``(α, β)`` and the others with zeros; ``r`` may differ per node."""
    flow = find_cv_flow(OpenGraph(graphs.line(3), [0], [2]))
    assert flow is not None
    p = flow.to_pattern({1: 1.0, 2: 2.0}, {1: (0.5, 0.25)})
    ms = [c for c in p.commands if isinstance(c, M)]
    assert [(c.node, c.alpha, c.beta) for c in ms] == [(0, 0.0, 0.0), (1, 0.5, 0.25)]
    assert [c.r for c in p.commands if type(c).__name__ == "N"] == [1.0, 2.0]


# ----------------------------------------------------------------------------- errata of the paper
def test_the_papers_teleportation_correction_is_corrected():
    """Erratum (1): Booth and Markham print the correction ``X(−w m)`` and the output ``S(w) F U`` for the wire. With
    ``w = 2`` at ``r = 5`` their correction leaves the output mean moving with the outcome (by ``(w − 1/w) Δm``),
    eq. (30)'s ``X(−m/w)`` does not; and the output's ``q`` variance of a vacuum input is ``1/(2w²)`` (``q → −p/w``),
    not the ``w²/2`` of ``S(w)``, which stretches ``q`` by ``w``."""
    from qassian.mbqc import E, M, N, Pattern, X, outcome

    w, r = 2.0, 5.0
    printed = Pattern([N(1, r), E(0, 1, w), M(0), X(1, -w * outcome(0))], inputs=[0])
    flow = find_cv_flow(OpenGraph(graphs.line(2, w), [0], [1]))
    assert flow is not None
    corrected = flow.to_pattern(r)

    def means(p: Pattern) -> list[np.ndarray]:
        return [backends.run(to_program(p), outcomes={"m0": m}).state.mean for m in (0.0, 1.0)]

    a, b = means(printed)
    assert abs((b - a)[0] - (1 / w - w)) < 1e-3
    c, d = means(corrected)
    assert np.abs(d - c).max() < 1e-4
    out = backends.run(to_program(corrected), outcomes={"m0": 0.3}).state
    assert abs(out.cov[0, 0] - 1 / (2 * w**2)) < 1e-3


def test_the_papers_z_sum_must_leave_out_measured_nodes():
    """Erratum (2): eq. (39) sums the ``Z`` corrections over every node; the term on the measured node itself is
    ``Z_j(−m_j)``, which no pattern can apply (the node is gone): qassian leaves the measured nodes out."""
    from qassian.mbqc import M, Pattern, Z, outcome

    with pytest.raises(InputError, match="measured"):
        Pattern([M(0), Z(0, -outcome(0))], inputs=[0])
    flow = find_cv_flow(OpenGraph(graphs.line(3, 1.5), [0], [2]))
    assert flow is not None and set(flow.z_corrections(0)) == {2}
