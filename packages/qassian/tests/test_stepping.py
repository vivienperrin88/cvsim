"""qassian.mbqc.stepping (S18): the Gaussian graph of the unmeasured nodes after each measurement.

Independent reference: the backend. The pattern's resource and its first ``k`` measurements are
lowered to a program and run on the Gaussian backend with fixed outcomes; the Gaussian graph of the
state left (``graph_states.gaussian_graph``, MFvL Eq. 2.27) must be the ``k``-th step, which the
module computes instead with the graph rules of S14. Two sets of outcomes give the same graphs (they
only move the mean). Round-off of a few matrix products and inversions: 1e-11 relative to the largest
entry of ``Z``, whose imaginary parts are ``e^{−2r}``-small.
"""

from __future__ import annotations

import numpy as np
import pytest
from flow_cases import figure_2

from qassian import backends, ir
from qassian.errors import InputError
from qassian.gaussian import GaussianState
from qassian.mbqc import Pattern, find_cv_flow, gadgets, graph_states, outcome, to_program
from qassian.mbqc.patterns import E, M, N, X
from qassian.mbqc.stepping import measurement_steps

TOL = 1e-11


def backend_graphs(pattern: Pattern, inputs: list[ir.Op], values: float) -> list[np.ndarray]:
    """Gaussian graph after ``k`` measurements, ``k = 0, 1, …``, from the backend with every outcome ``values``."""
    std = pattern.standardize()
    resource = [c for c in std.commands if isinstance(c, (N, E))]
    measured = [c for c in std.commands if isinstance(c, M)]
    graphs = []
    for k in range(len(measured) + 1):
        prefix = Pattern([*resource, *measured[:k]], std.inputs)
        result = backends.run(to_program(prefix, inputs), outcomes={f"m{c.node}": values for c in measured[:k]})
        graphs.append(graph_states.gaussian_graph(result.state).adjacency if k < len(std.nodes) else None)
    return graphs


def flow_pattern() -> Pattern:
    """The flow pattern of Booth and Markham's Fig. 2, measured with ``α = 0.1``, ``β = 0.05 j``."""
    return find_cv_flow(figure_2()).to_pattern(1.0, {j: (0.1, 0.05 * j) for j in range(6)})


CASES = {
    "chain": (lambda: gadgets.chain(1.0, [(0.1, 0.2), (0.0, 0.3), (0.2, -0.1)], 1.2), [0]),
    "cz_gadget": (lambda: gadgets.cz_gadget(0.8, 0.7, 1.1), [0, 1]),
    "figure_2_flow": (flow_pattern, [0, 1, 2]),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_steps_are_the_backends_conditional_graphs(name):
    """Every step's graph equals the Gaussian graph of the backend's state after that many measurements, for an input
    of squeezed modes and for two different sets of outcomes."""
    make, inputs_nodes = CASES[name]
    pattern = make()
    inputs = [ir.op("Squeezed", n, r=0.2 + 0.1 * k, phi=0.3 * k) for k, n in enumerate(inputs_nodes)]
    state = backends.run(ir.Program([f"n{n}" for n in inputs_nodes], [
        ir.op("Squeezed", k, r=0.2 + 0.1 * k, phi=0.3 * k) for k in range(len(inputs_nodes))
    ])).state  # fmt: skip
    steps = measurement_steps(pattern, state)
    for values in (0.3, -1.2):
        for step, Zb in zip(steps, backend_graphs(pattern, inputs, values), strict=True):
            Z = step.graph.adjacency
            assert np.allclose(Z, Zb, rtol=0, atol=TOL * max(1.0, np.abs(Zb).max()))
    assert [s.measured for s in steps] == [None, *pattern.standardize().measured]
    assert steps[-1].nodes == pattern.outputs


def test_the_start_is_the_canonical_graph_of_a_vacuum_input():
    """With a vacuum input, the first graph of a wire is the graph of the vacuum and of a node squeezed by ``r`` in
    ``p``, joined by ``w``: ``[[i, w], [w, i e^{−2r}]]``."""
    r, w = 0.7, 1.3
    Z = measurement_steps(gadgets.wire(r, w))[0].graph.adjacency
    assert np.allclose(Z, [[1j, w], [w, 1j * np.exp(-2 * r)]], rtol=0, atol=TOL)


def test_measuring_every_node_leaves_no_graph():
    """A pattern that measures its only node ends with no graph."""
    steps = measurement_steps(Pattern([N(0, 1.0), M(0, 0.1, 0.2)]))
    assert steps[-1].nodes == () and steps[-1].graph is None


def test_invalid_patterns_and_inputs():
    """An outcome-dependent ``β`` (from a cubic correction), a mixed input and an input of the wrong size raise
    InputError naming the problem."""
    cubic = Pattern([N(1, 1.0), N(2, 1.0), E(0, 1), E(1, 2), M(0), X(1, -outcome(0)), M(1, 0.0, 0.1, 0.2)], [0])
    with pytest.raises(InputError, match="numeric beta"):
        measurement_steps(cubic)
    with pytest.raises(InputError, match="pure"):
        measurement_steps(gadgets.wire(1.0), GaussianState.thermal(0.5))
    with pytest.raises(InputError, match="input nodes"):
        measurement_steps(gadgets.wire(1.0), GaussianState.vacuum(2))
