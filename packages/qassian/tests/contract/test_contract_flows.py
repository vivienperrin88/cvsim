"""Contract: S16 CV flow against qlustrix (flows, their patterns and outputs) and graphix (causal flow, g-flow).

**qlustrix** (main commit 11fac38, GPL-3.0, run only through ``tests/reference/qlustrix_bridge.py``)
has the same search by layers (``find_cvflow``, methods ``"l2"`` and ``"l1"``), a check of a given
order (``check_flow``) and the pattern of a flow (``flow_to_pattern``). Its flow is ``(exists,
g_map, layers)`` with ``g_map[j][k]`` qassian's ``c_k`` and layer 0 the outputs, as here (measured on
the line and the hexagon before the tests were written). Compared:

* existence and layers, on random weighted open graphs;
* the L2 corrections, which are unique (the minimum-norm solution), to 1e-9: both come from a
  least-squares solve of matrices with entries in ``±[0.5, 2]``, round-off ~1e-15, but qlustrix's
  solver and ours may differ in their cut-off of small singular values, so 1e-9;
* the L1 corrections, which are not unique: their sums of ``|c_k|`` (the optimum is unique), to 1e-9;
  qlustrix's L2 flows are also built as a qassian ``CVFlow``, which verifies every equation;
* the pattern of the flow: qlustrix's commands, mapped back, and qassian's ``to_pattern`` give the
  same state for the same outcomes (qassian backend), and qlustrix's run of its pattern on a random
  Gaussian input has fidelity 1 with qassian's run for qlustrix's outcomes (TOL of
  ``test_contract_patterns.py``: 1e-10).

Upstream issues (strict xfails, equivalence.md "Upstream issues found"), both found by running the
patterns, whose output must stop depending on the outcomes as ``r`` grows:

* ``find_cvflow`` corrects onto nodes that are both inputs and outputs. An input has no stabiliser,
  so the correction does not complete one. The comparisons use open graphs whose inputs are all
  measured.
* ``flow_to_pattern`` keeps one term of a ``Z`` correction that eq. (39) sums over several correction
  nodes. The pattern comparison uses graphs where no two correction nodes of a measurement share an
  unmeasured neighbour.
* ``find_cvflow`` (both methods) can label a correction with an input measured in an earlier layer,
  the value being the one that belongs to another node: the flow equations then fail (found by
  qassian's check of qlustrix's L1 flow). The comparisons of corrections compare the L2 values where
  the labels are right on the seeds used, and the sums of ``|c_k|`` for L1.

**graphix** 0.4.1 (Apache-2.0, in the ``compare`` extra) has causal flow, g-flow and Pauli flow for
qubits on unweighted graphs. On unweighted graphs a causal flow does not depend on the field, so
qassian's ``causal_flow`` must agree with graphix's ``to_causalflow_or_none`` (existence and the
layers of the maximally delayed flow), and graphix's correction function must pass qassian's CV-flow
check with ``c = 1``. graphix's g-flow tests the paper's two examples that separate g-flow from CV
flow (Booth and Markham 2023, Props. 25 and 26): the hexagon has a CV flow and no g-flow, as the
paper says; the cube without a vertex has neither: the paper's claim that it has a g-flow is wrong
(errata in CONVENTIONS.md; a brute force over GF(2) here confirms it).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from harness import from_qlustrix_commands, qlustrix, qlustrix_open_graph

from qassian import backends, ir
from qassian.gaussian import symplectic as sy
from qassian.mbqc import CVFlow, Graph, OpenGraph, Z, causal_flow, check_order, find_cv_flow, graphs, to_program

TOL = 1e-10
SOLVE_TOL = 1e-9


def random_open_graph(rng: np.random.Generator, n: int, weighted: bool = True, disjoint: bool = False) -> OpenGraph:
    """Edge probability ½, weights in ``±[0.5, 2]`` (or 1), random outputs (at least one) and inputs, the inputs
    among the measured nodes if ``disjoint``."""
    edges = []
    for j in range(n):
        for k in range(j + 1, n):
            if rng.random() < 0.5:
                w = float(rng.choice([-1, 1]) * rng.uniform(0.5, 2)) if weighted else 1.0
                edges.append((j, k, w))
    nodes = rng.permutation(n)
    n_out = int(rng.integers(1, n))
    outputs = sorted(int(v) for v in nodes[:n_out])
    pool = [int(v) for v in nodes[n_out:]] if disjoint else list(range(n))
    size = int(rng.integers(0, min(n_out, len(pool)) + 1))
    inputs = sorted(int(v) for v in rng.choice(pool, size=size, replace=False))
    return OpenGraph(Graph.from_edges(n, edges), inputs=inputs, outputs=outputs)


def qlustrix_raw_flow(og: OpenGraph, method: str = "l2") -> tuple[list[tuple[int, ...]], dict] | None:
    """qlustrix's flow of ``og``: its layers (layer 0 first) and corrections ``{j: {k: c}}``, unchecked."""
    found = qlustrix()("find_cvflow", **qlustrix_open_graph(og), method=method)
    if found is None:
        return None
    layers = [tuple(sorted(int(n) for n in found["layers"][str(k)])) for k in range(len(found["layers"]))]
    corrections = {int(j): {int(k): c for k, c in cj.items()} for j, cj in found["corrections"].items()}
    return layers, corrections


def qlustrix_flow(og: OpenGraph, method: str = "l2") -> CVFlow | None:
    """qlustrix's flow of ``og``, built as a qassian ``CVFlow`` (which checks every equation)."""
    raw = qlustrix_raw_flow(og, method)
    return None if raw is None else CVFlow(og, *raw)


# ----------------------------------------------------------------------------- qlustrix
@pytest.mark.qlustrix
@pytest.mark.parametrize("seed", range(30))
def test_search_and_l2_corrections_match_qlustrix(seed):
    """Random weighted open graphs of 3 to 7 nodes, no input also an output (see the upstream issue below): same
    existence, same layers, same minimum-norm corrections."""
    rng = np.random.default_rng(seed)
    og = random_open_graph(rng, int(rng.integers(3, 8)), disjoint=True)
    ours, theirs = find_cv_flow(og), qlustrix_flow(og)
    assert (ours is None) == (theirs is None)
    if ours is None or theirs is None:
        return
    assert ours.layers == theirs.layers
    for j in og.measured:
        for k in set(ours.corrections[j]) | set(theirs.corrections[j]):
            a, b = ours.corrections[j].get(k, 0.0), theirs.corrections[j].get(k, 0.0)
            assert math.isclose(a, b, rel_tol=0, abs_tol=SOLVE_TOL), (j, k, a, b)


@pytest.mark.qlustrix
@pytest.mark.parametrize("seed", range(30))
def test_l1_corrections_match_qlustrix(seed):
    """The L1 flows: same layers, and the least sums of ``|c_k|`` agree (the solutions need not: the optimum of a
    linear programme can be reached at several vertices)."""
    rng = np.random.default_rng(200 + seed)
    og = random_open_graph(rng, int(rng.integers(4, 8)), disjoint=True)
    ours, theirs = find_cv_flow(og, "l1"), qlustrix_raw_flow(og, "l1")
    assert (ours is None) == (theirs is None)
    if ours is None or theirs is None:
        return
    layers, corrections = theirs
    assert ours.layers == tuple(layers)
    for j in og.measured:
        l1 = [sum(abs(c) for c in cj.values()) for cj in (ours.corrections[j], corrections[j])]
        assert math.isclose(*l1, rel_tol=0, abs_tol=SOLVE_TOL), (j, l1)


def label_issue_graph() -> OpenGraph:
    """Inputs 0 and 4, outputs 1, 2, 3 (seed 228 of the random graphs): input 0 is measured in layer 1, node 4 in
    layer 2, corrected onto node 5."""
    edges = [(0, 1, 1.25), (0, 2, 0.98), (0, 3, 1.94), (0, 4, 1.37), (0, 5, 1.36), (1, 2, 0.83), (2, 5, -1.32),
             (4, 5, -1.66)]  # fmt: skip
    return OpenGraph(Graph.from_edges(6, edges), inputs=[0, 4], outputs=[1, 2, 3])


@pytest.mark.qlustrix
@pytest.mark.parametrize("method", ["l2", "l1"])
def test_qlustrix_labels_a_correction_with_an_input(method):
    """The diagnosis of the third upstream issue: qlustrix's correction of node 4 is labelled with node 0, an input
    measured earlier, and carries the value ``1/A_45`` of qassian's correction on node 5."""
    og = label_issue_graph()
    raw = qlustrix_raw_flow(og, method)
    assert raw is not None and set(raw[1][4]) == {0}
    assert math.isclose(raw[1][4][0], 1 / -1.66, abs_tol=SOLVE_TOL)
    flow = find_cv_flow(og, method)
    assert flow is not None and flow.corrections[4] == {5: pytest.approx(1 / -1.66, abs=SOLVE_TOL)}


@pytest.mark.qlustrix
@pytest.mark.xfail(strict=True, reason="qlustrix find_cvflow labels a correction with an input node (upstream issue)")
def test_qlustrix_flow_satisfies_the_flow_equations_when_an_input_is_measured_first():
    """qlustrix's flow of the graph above, checked by qassian: ``(A c)_4 = A_40 c_0 = −0.82`` instead of 1."""
    assert qlustrix_flow(label_issue_graph()) is not None


@pytest.mark.qlustrix
@pytest.mark.parametrize("seed", range(20))
def test_check_of_an_order_matches_qlustrix(seed):
    """A random measurement order: qassian's ``check_order`` and qlustrix's ``check_flow`` agree that it can or cannot
    be corrected."""
    rng = np.random.default_rng(400 + seed)
    og = random_open_graph(rng, int(rng.integers(3, 7)), disjoint=True)
    order = [int(n) for n in rng.permutation(list(og.measured))]
    theirs = qlustrix()("check_flow", **qlustrix_open_graph(og), order=order)
    assert (check_order(og, order) is None) == (theirs is None)


def input_output_graph() -> OpenGraph:
    """Inputs 0 and 1, outputs 1 and 2: node 1 is both, node 0 the only measured node (a triangle)."""
    edges = [(0, 1, 0.68), (0, 2, -1.68), (1, 2, 0.80)]
    return OpenGraph(Graph.from_edges(3, edges), inputs=[0, 1], outputs=[1, 2])


def outcome_spread(pattern, ops) -> float:
    """Largest change of the output mean over three random sets of outcomes (seed 1, standard deviation 2)."""
    rng = np.random.default_rng(1)
    outcomes = [{f"m{j}": float(rng.normal(0, 2)) for j in pattern.measured} for _ in range(3)]
    means = [backends.run(to_program(pattern, ops), outcomes=o).state.mean for o in outcomes]
    return max(float(np.abs(m - means[0]).max()) for m in means)


@pytest.mark.qlustrix
def test_qlustrix_corrects_onto_an_input_that_is_also_an_output():
    """The diagnosis of the upstream issue: qlustrix's flow corrects node 0 partly onto node 1, an input (no
    stabiliser); qassian's flow uses only node 2, as Def. 5 of Booth and Markham requires."""
    og = input_output_graph()
    theirs = qlustrix()("find_cvflow", **qlustrix_open_graph(og), method="l2")
    assert theirs is not None and "1" in theirs["corrections"]["0"]
    ours = find_cv_flow(og)
    assert ours is not None and set(ours.corrections[0]) == {2}


@pytest.mark.qlustrix
@pytest.mark.xfail(strict=True, reason="qlustrix find_cvflow corrects onto inputs that are outputs (upstream issue)")
def test_qlustrix_flow_is_deterministic_when_an_input_is_an_output():
    """At r = 5 the output of a flow's pattern changes with the outcome by less than 1e-3 (it falls as ``e^{−2r}``:
    qassian's flow gives 1e-4); qlustrix's pattern changes by 0.7, whatever ``r``."""
    og = input_output_graph()
    ops = [ir.op("Symplectic", [0, 1], S=sy.random_symplectic(np.random.default_rng(0), 2, 0.5))]
    ours = find_cv_flow(og)
    assert ours is not None and outcome_spread(ours.to_pattern(5.0), ops) < 1e-3
    theirs = from_qlustrix_commands(qlustrix()("flow_pattern", **qlustrix_open_graph(og), r=5.0), [0, 1])
    assert outcome_spread(theirs, ops) < 1e-3


def figure_2() -> OpenGraph:
    """Booth and Markham, Fig. 2: inputs 0-2, middle nodes 3-5, outputs 6-8."""
    edges = [(0, 3, 3), (0, 4, 1), (1, 4, 1), (1, 5, 1), (2, 3, 6), (2, 5, 4),
             (3, 6, 3), (3, 7, 1), (4, 6, 2), (4, 8, 4), (5, 7, 1), (5, 8, 1)]  # fmt: skip
    return OpenGraph(Graph.from_edges(9, edges), inputs=[0, 1, 2], outputs=[6, 7, 8])


@pytest.mark.qlustrix
def test_qlustrix_keeps_one_term_of_a_summed_z_correction():
    """The diagnosis of the second upstream issue, on Fig. 2: after ``M0`` node 7 needs
    ``Z_7(−(A_73 c_3 + A_75 c_5) m_0) = Z_7(m_0/9)`` (eq. 39); qlustrix writes ``Z_7(m_0/3)``, the ``A_75 c_5`` term
    alone, while qassian writes the sum."""
    og = figure_2()
    theirs = from_qlustrix_commands(qlustrix()("flow_pattern", **qlustrix_open_graph(og), r=1.0), [0, 1, 2])
    z7 = [c.t for c in theirs.commands if isinstance(c, Z) and c.node == 7]
    m0 = ir.Ref("m0")
    assert len(z7) == 1 and math.isclose(z7[0].substitute({m0: 1.0}).constant, -(-1 / 3), abs_tol=SOLVE_TOL)
    flow = find_cv_flow(og)
    assert flow is not None and math.isclose(flow.z_corrections(0)[7], 2 / 9 - 1 / 3, abs_tol=SOLVE_TOL)


@pytest.mark.qlustrix
@pytest.mark.xfail(strict=True, reason="qlustrix flow_to_pattern keeps one term of a summed Z (upstream issue)")
def test_qlustrix_flow_pattern_is_deterministic_on_figure_2():
    """At r = 5 the output of the flow's pattern of Fig. 2 changes with the outcomes by less than 1e-2 (qassian's: 1e-3,
    falling as ``e^{−2r}``); qlustrix's changes by 7."""
    og = figure_2()
    ops = random_input(9, [0, 1, 2])[0]
    ours = find_cv_flow(og)
    assert ours is not None and outcome_spread(ours.to_pattern(5.0), ops) < 1e-2
    theirs = from_qlustrix_commands(qlustrix()("flow_pattern", **qlustrix_open_graph(og), r=5.0), [0, 1, 2])
    assert outcome_spread(theirs, ops) < 1e-2


FLOW_GRAPHS = {
    "hexagon": lambda: OpenGraph(graphs.ring(6), inputs=[0, 2, 4], outputs=[1, 3, 5]),
    "grid_2x3": lambda: OpenGraph(graphs.grid(2, 3, 0.8), inputs=[0, 3], outputs=[2, 5]),
}


def random_input(seed: int, nodes: list[int]) -> tuple[list[ir.Op], np.ndarray, np.ndarray]:
    """A random pure Gaussian input on ``nodes``: its operations (on node labels, for ``to_program``) and the
    covariance and mean qassian gives (for qlustrix)."""
    rng = np.random.default_rng(seed)
    S = sy.random_symplectic(rng, len(nodes), 0.5)
    shifts = [float(rng.normal(0, 0.5)) for _ in nodes]
    ops = [ir.op("Symplectic", nodes, S=S)] + [ir.op("X", n, s=v) for n, v in zip(nodes, shifts, strict=True)]
    local = [ir.op("Symplectic", list(range(len(nodes))), S=S)]
    local += [ir.op("X", k, s=v) for k, v in enumerate(shifts)]
    state = backends.run(ir.Program([f"n{n}" for n in nodes], local)).state
    return ops, state.cov, state.mean


@pytest.mark.qlustrix
@pytest.mark.parametrize("name", sorted(FLOW_GRAPHS))
def test_flow_patterns_match_qlustrix(name):
    """qlustrix's ``flow_to_pattern`` and qassian's ``to_pattern`` give the same state for the same outcomes (r = 1);
    qlustrix's run of its pattern on a random input has fidelity 1 with qassian's for its outcomes."""
    og = FLOW_GRAPHS[name]()
    flow = find_cv_flow(og)
    assert flow is not None
    ql = qlustrix()
    theirs = from_qlustrix_commands(ql("flow_pattern", **qlustrix_open_graph(og), r=1.0), list(og.inputs))
    ours = flow.to_pattern(1.0)
    ops, cov, mean = random_input(9, list(og.inputs))
    values = ql("run_flow_pattern", inputs=list(og.inputs), cov=cov, mean=mean, seed=9)
    outcomes = {f"m{k}": v for k, v in values.items()}
    a = backends.run(to_program(ours, ops), outcomes=outcomes).state
    b = backends.run(to_program(theirs, ops), outcomes=outcomes).state
    assert np.allclose(a.mean, b.mean, rtol=0, atol=TOL) and np.allclose(a.cov, b.cov, rtol=0, atol=TOL)
    assert abs(ql("fidelity", modes=list(og.outputs), cov=a.cov, mean=a.mean) - 1) < TOL


# ----------------------------------------------------------------------------- graphix
def graphix_open_graph(og: OpenGraph):
    """The unweighted open graph for graphix, every measurement in the XY plane."""
    import networkx as nx
    from graphix import OpenGraph as GraphixOpenGraph
    from graphix import Plane

    g = nx.Graph()
    g.add_nodes_from(og.nodes)
    g.add_edges_from((og.nodes[a], og.nodes[b]) for a, b, _ in og.graph.edges)
    measurements = {n: Plane.XY for n in og.measured}
    inputs, outputs = list(og.inputs), list(og.outputs)
    return GraphixOpenGraph(graph=g, input_nodes=inputs, output_nodes=outputs, measurements=measurements)


@pytest.mark.graphix
@pytest.mark.parametrize("seed", range(40))
def test_causal_flow_matches_graphix(seed):
    """Random unweighted open graphs of 3 to 8 nodes: graphix and qassian find a causal flow on the same graphs, with
    the same layers; graphix's correction function, with ``c = 1``, passes qassian's flow check."""
    rng = np.random.default_rng(600 + seed)
    og = random_open_graph(rng, int(rng.integers(3, 9)), weighted=False)
    ours, theirs = causal_flow(og), graphix_open_graph(og).to_causalflow_or_none()
    assert (ours is None) == (theirs is None)
    if ours is None or theirs is None:
        return
    assert ours.layers == tuple(tuple(sorted(layer)) for layer in theirs.partial_order_layers)
    corrections = {j: {k: 1.0 for k in f} for j, f in theirs.correction_function.items()}
    assert CVFlow(og, ours.layers, corrections).is_causal


def gf2_gflow_exists(og: OpenGraph) -> bool:
    """Whether some total order satisfies Prop. 10 of Booth and Markham over GF(2): every correction equation has a
    solution in ``{0, 1}`` (enumerated)."""
    A = np.asarray(og.graph.adjacency).astype(int)
    index = {n: k for k, n in enumerate(og.nodes)}
    for order in itertools.permutations(og.measured):
        good = True
        for i in range(len(order)):
            rows = [index[n] for n in order[: i + 1]]
            cols = [index[n] for n in og.nodes if n not in order[: i + 1] and n not in og.inputs]
            target = np.zeros(len(rows), dtype=int)
            target[-1] = 1
            if not any(
                np.array_equal(A[np.ix_(rows, cols)] @ np.array(bits) % 2, target)
                for bits in itertools.product([0, 1], repeat=len(cols))
            ):
                good = False
                break
        if good:
            return True
    return False


@pytest.mark.graphix
def test_the_papers_examples_of_g_flow_and_cv_flow():
    """Prop. 26: the hexagon has a CV flow but no g-flow (graphix and the brute force agree with the paper). Prop. 25:
    the cube without a vertex has no CV flow, and no g-flow either (graphix and the brute force), against the paper,
    whose proof corrects the third outer node onto one output whose neighbourhood holds an earlier node."""
    hexagon = OpenGraph(graphs.ring(6), inputs=[], outputs=[1, 3, 5])
    assert find_cv_flow(hexagon) is not None
    assert graphix_open_graph(hexagon).to_gflow_or_none() is None and not gf2_gflow_exists(hexagon)
    edges = [(0, 4), (0, 5), (0, 6), (1, 4), (1, 5), (2, 4), (2, 6), (3, 5), (3, 6)]
    cube = OpenGraph(Graph.from_edges(7, edges), inputs=[], outputs=[4, 5, 6])
    assert find_cv_flow(cube) is None
    assert graphix_open_graph(cube).to_gflow_or_none() is None and not gf2_gflow_exists(cube)
