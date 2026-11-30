"""qassian.mbqc.precontraction (S17): non-adaptive homodyne nodes measured on the resource first.

Independent references:

* **The original pattern**: for the same outcomes of every measurement, the pre-contracted program
  (reduced resource prepared directly, the rest of the pattern after it) and the original program give
  the same output state. Both are run on the Gaussian backend; they share no step but the final
  measurements. Round-off on matrices of norm up to ``e^{2r}``: 1e-11 relative to that scale.
* **Homodyne conditioning by the backend**: the resource alone (its ``N``, its ``E`` among prepared
  nodes, the removed nodes' settings and ``p`` measurements) is run on the Gaussian backend with fixed
  outcomes; the state left on the remaining nodes must have the covariance of the Gaussian graph
  ``Z'`` (from the graph rules of S14) and the mean ``gain · (m − α)``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qassian import backends, ir
from qassian.errors import InputError
from qassian.mbqc import M, OpenGraph, Pattern, find_cv_flow, gadgets, graph_states, graphs, outcome, to_program
from qassian.mbqc.patterns import E, N, X
from qassian.mbqc.precontraction import precontract, removable

TOL = 1e-11


def shifted_chain(r: float) -> Pattern:
    """A five-step chain in standard form after signal shifting: every measurement has fixed settings."""
    steps = [(0.2, 0.1), (0.3, -0.2), (0.1, 0.4), (0.0, 0.3), (-0.2, 0.1)]
    return gadgets.chain(r, steps, 1.1).standardize().shift_signals()[0]


def shifted_ladder(r: float) -> Pattern:
    """The flow pattern of a ``2 x 5`` ladder, inputs on the left, standardised and signal-shifted."""
    flow = find_cv_flow(OpenGraph(graphs.grid(2, 5, 0.9), inputs=[0, 5], outputs=[4, 9]))
    assert flow is not None
    settings = {j: (0.05 * j, 0.1 - 0.02 * j) for j in flow.open_graph.measured}
    return flow.to_pattern(r, settings).standardize().shift_signals()[0]


CASES = {"chain": shifted_chain, "ladder": shifted_ladder}


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("r", [0.6, 2.0])
def test_same_output_for_the_same_outcomes(name, r):
    """The original program and the pre-contracted one give the same state for the same (random) outcomes."""
    pattern = CASES[name](r)
    pc = precontract(pattern)
    assert pc.removed and len(pc.resource_nodes) < len([c for c in pattern.commands if isinstance(c, N)])
    rng = np.random.default_rng(int(10 * r))
    outcomes = {f"m{j}": float(rng.normal(0, 2)) for j in pattern.measured}
    inputs = [ir.op("Squeezed", n, r=0.3, phi=0.2 * n) for n in pattern.inputs]
    a = backends.run(to_program(pattern, inputs), outcomes=outcomes).state
    rest = {k: v for k, v in outcomes.items() if int(k[1:]) not in pc.removed}
    b = backends.run(pc.to_program(inputs, outcomes), outcomes=rest).state
    scale = math.exp(2 * r)
    assert np.allclose(a.mean, b.mean, rtol=0, atol=TOL * scale)
    assert np.allclose(a.cov, b.cov, rtol=0, atol=TOL * scale)


def test_reduced_resource_is_the_backends_conditional_state():
    """The resource of the chain alone, run with fixed outcomes on its removed nodes: the remaining nodes hold the
    graph state of ``Z'`` displaced by ``gain · (m − α)``."""
    pattern = shifted_chain(1.0)
    pc = precontract(pattern)
    prepared = sorted(c.node for c in pattern.commands if isinstance(c, N))
    settings = {c.node: c for c in pattern.commands if isinstance(c, M)}
    resource = Pattern(
        [c for c in pattern.commands if isinstance(c, N) or (isinstance(c, E) and c.i in prepared and c.j in prepared)]
        + [settings[n] for n in pc.removed]
    )
    outcomes = {f"m{n}": 0.4 * k - 0.3 for k, n in enumerate(pc.removed)}
    result = backends.run(to_program(resource), outcomes=outcomes)
    keep = [result.modes.index(resource.nodes.index(n)) for n in pc.resource_nodes]
    left = result.state.reduce(keep)
    assert np.allclose(left.cov, graph_states.covariance(pc.graph), rtol=0, atol=1e-10)
    m = np.array([outcomes[f"m{n}"] for n in pc.removed])
    assert np.allclose(left.mean, pc.gain @ (m - pc.offset), rtol=0, atol=1e-10)
    assert np.array_equal(pc.offset, [settings[n].alpha for n in pc.removed])


def test_which_nodes_are_removable():
    """Inputs, neighbours of inputs, adaptive and cubic measurements stay; a standard-form chain before signal shifting
    has none removable (its settings depend on outcomes), after it every node from the second on."""
    chain = gadgets.chain(1.0, [(0.2, 0.1)] * 4)
    assert removable(chain.standardize()) == ()
    assert removable(chain.standardize().shift_signals()[0]) == (2, 3)
    cubic = Pattern([N(1, 1.0), N(2, 1.0), E(0, 1), E(1, 2), M(0), X(1, -outcome(0)), M(1), M(2, 0.0, 0.0, 0.1)], [0])
    assert removable(cubic.standardize()) == ()
    no_inputs = Pattern([N(0, 1.0), N(1, 1.0), E(0, 1), M(0, 0.3)])
    assert removable(no_inputs) == (0,)


def test_precontract_a_chosen_node_and_errors():
    """Removing only some removable nodes is allowed; a pattern not in standard form, a node that cannot be removed and
    missing outcomes raise InputError naming the problem."""
    pattern = shifted_chain(1.0)
    pc = precontract(pattern, [3])
    assert pc.removed == (3,) and 2 in pc.resource_nodes
    cases = [
        (lambda: precontract(gadgets.chain(1.0, [(0.0, 0.0)] * 3)), "standard form"),
        (lambda: precontract(pattern, [1]), "cannot be measured first"),
        (lambda: pc.to_program([], {}), "outcomes of the removed nodes"),
    ]
    for call, match in cases:
        with pytest.raises(InputError, match=match):
            call()


def test_everything_removable_leaves_no_resource():
    """A pattern whose prepared nodes are all removed keeps only its inputs; the resource operations are empty."""
    p = Pattern([N(1, 1.0), E(1, 2, 0.5), M(1, 0.2)], inputs=[2])
    assert removable(p) == ()
    p2 = Pattern([N(1, 1.0), M(1, 0.2)], inputs=[0])
    pc = precontract(p2)
    assert pc.removed == (1,) and pc.resource_nodes == () and pc.resource_ops({"m1": 0.3}) == []
    assert pc.pattern({"m1": 0.3}).nodes == (0,)
