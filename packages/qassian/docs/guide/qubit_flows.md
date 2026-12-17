# Qubit flows

## The physics

Every measurement of a [qubit pattern](qubit_patterns.md) has a random outcome, and the state it
leaves depends on it. The pattern is deterministic when each unwanted outcome can be undone on the
qubits not yet measured. A **flow** says when this is possible on an open graph $(G, I, O)$ and gives
the corrections. It is the qubit counterpart of the [CV flow](flows.md).

**Correcting an outcome.** Each prepared node $k$ gives the graph state a stabiliser
$K_k = X_k \prod_{l \sim k} Z_l$. The product of the stabilisers of a set $p$ is, up to a sign,

$$
\prod_{k \in p} X_k \; \prod_{l \in \mathrm{Odd}(p)} Z_l ,
$$

where $\mathrm{Odd}(p)$ is the set of nodes with an odd number of neighbours in $p$. Suppose node $u$
gave 1 instead of 0. If this product puts on $u$ a Pauli that flips its measurement, and nothing on the
other nodes already measured, then applying its remaining factors undoes the difference. The
**correction set** $p(u)$ is such a set.

**Labels.** What flips a measurement, and what leaves it alone, depends on how the node is measured:

| label | on $u$ itself | allowed on a node already measured with this label |
| --- | --- | --- |
| `XY` | $Z$: $u \notin p$, $u \in \mathrm{Odd}(p)$ | nothing |
| `XZ` | $Y$: $u \in p$, $u \in \mathrm{Odd}(p)$ | nothing |
| `YZ` | $X$: $u \in p$, $u \notin \mathrm{Odd}(p)$ | nothing |
| `X` | $Z$ or $Y$: $u \in \mathrm{Odd}(p)$ | $X$ |
| `Y` | $X$ or $Z$: $u$ in exactly one of the two | $Y$ |
| `Z` | $X$ or $Y$: $u \in p$ | $Z$ |

The planes stand for any angle. An axis is a fixed Pauli measurement: it absorbs its own Pauli, which
leaves more freedom. Three kinds of flow follow:

- **causal flow**: every node in `XY`, corrected by a single neighbour, $p(u) = \{f(u)\}$;
- **generalised flow** (g-flow): labels are planes, $p(u)$ is any set (Browne, Kashefi, Mhalla and
  Perdrix, New J. Phys. 9, 250, 2007, Def. 3);
- **Pauli flow**: labels may be axes (the same paper, Def. 5, as corrected by Simmons, EPTCS 343, 50,
  2021, Def. 4.1).

**Layers.** The correction sets fix which nodes must be measured before which, hence the layers: layer 0
is the outputs, and layer $k+1$ is measured before layer $k$, as for CV flows.

**Search.** Starting from the outputs, each round puts into the next layer every remaining node that has a
correction set when all remaining nodes count as measured. The conditions are linear equations over
GF(2), the field of two elements, and only their right-hand side depends on the node: one elimination
(`qassian.core.gf2`) answers for all nodes of a round. The flow found has the fewest layers possible.

**Qubits are not modes.** The CV flow equation is $A[P,C]\,c = e_u$ over the real numbers; in the `XY` plane a
g-flow solves the same equation modulo 2. Neither implies the other. The hexagon with every other node
an output has a CV flow and no g-flow: its $3 \times 3$ matrix has determinant 2, which is 0 modulo 2. The
seven-node graph of the examples below has a g-flow and no CV flow.

## In qassian

- `qassian.mbqc.find_qubit_flow(og, labels=None)`: a flow with the fewest layers, or `None`. `labels` is
  `{node: label}`, `"XY"` for the nodes left out; with planes only the result is a g-flow, with axes a
  Pauli flow.
- `qassian.mbqc.qubit_causal_flow(og)`: a causal flow, or `None`.
- `qassian.mbqc.qubit_flows.pauli_label(plane, angle)`: the axis when the angle is a multiple of $\pi/2$,
  else the plane.
- `QubitFlow(open_graph, corrections, labels=None)`: a flow from its correction sets. Building one
  checks every condition, so a flow from a paper or another library can be verified. Views:
  `corrections`, `labels`, `layers`, `depth`, `order`, `is_causal`, `odd(u)`, `x_corrections(u)`,
  `z_corrections(u)`.
- `QubitFlow.to_pattern(measurements)`: the pattern that runs the flow, with `measurements` as
  `{node: (plane, angle)}`.
- `qassian.mbqc.flow_of_pattern(pattern, pauli=False)`: the flow whose corrections the pattern applies, or
  `None` when they come from no flow. It reads the pattern's own corrections; to search for another
  flow, call `find_qubit_flow(pattern.open_graph())`.
- `viz.draw(flow)`: the open graph by layers, with the correction arrows
  ([drawings](visualisation.md)).

## Examples

The line from input 0 to output 3 has a causal flow. Its pattern is deterministic: every branch gives
the same state.

```python
import itertools

from qassian import backends
from qassian.mbqc import OpenGraph, find_qubit_flow, graphs
from qassian.mbqc.qubit_patterns import to_program

flow = find_qubit_flow(OpenGraph(graphs.line(4), inputs=[0], outputs=[3]))
assert flow.is_causal and flow.corrections == {0: {1}, 1: {2}, 2: {3}}
assert flow.order == (0, 1, 2)
assert (flow.x_corrections(0), flow.z_corrections(0)) == ({1}, {2})

pattern = flow.to_pattern({0: ("XY", 0.3), 1: ("XY", -1.1), 2: ("XY", 2.0)})
program = to_program(pattern)
reference = backends.run(program, outcomes={"m0": 0, "m1": 0, "m2": 0}).state
for bits in itertools.product((0, 1), repeat=3):
    branch = backends.run(program, outcomes=dict(zip(("m0", "m1", "m2"), bits)))
    assert branch.state.isclose(reference)
```

The way back reads the same flow from the pattern, also after signal shifting, where the corrections
have moved. A pattern that lost a correction has no flow.

```python
from qassian.mbqc import QubitPattern, flow_of_pattern
from qassian.mbqc.qubit_patterns import Z

assert flow_of_pattern(pattern) == flow
shifted, signals = pattern.standardize().shift_signals()
assert flow_of_pattern(shifted).corrections == {0: {1, 3}, 1: {2}, 2: {3}}

broken = QubitPattern([c for c in pattern.commands if not isinstance(c, Z)], pattern.inputs)
assert flow_of_pattern(broken) is None
```

A Pauli flow where there is no g-flow: the triangle with input 0 and output 2. Measured along $X$, node 1
absorbs the $X$ of its own stabiliser, so $p(0) = \{1\}$ works although both are measured together.

```python
triangle = OpenGraph(graphs.ring(3), inputs=[0], outputs=[2])
assert find_qubit_flow(triangle) is None
pauli = find_qubit_flow(triangle, {1: "X"})
assert pauli.corrections == {0: {1}, 1: {1, 2}} and pauli.depth == 1
assert (pauli.x_corrections(0), pauli.z_corrections(0)) == (set(), {2})
```

g-flow and CV flow on the same graphs. In the second one the rows of the measured nodes 0, 4, 5 and 6 satisfy
$\mathrm{row}_0 + \mathrm{row}_4 - \mathrm{row}_5 = 2\,\mathrm{row}_6$: over the real numbers this ties all four
together and none can be corrected; modulo 2 row 6 drops out.

```python
from qassian.mbqc import Graph, find_cv_flow

hexagon = OpenGraph(graphs.ring(6), inputs=[], outputs=[1, 3, 5])
assert find_cv_flow(hexagon) is not None and find_qubit_flow(hexagon) is None

edges = [(0, 1), (0, 3), (1, 5), (2, 4), (2, 5), (3, 4), (3, 6), (4, 6)]
seven = OpenGraph(Graph.from_edges(7, edges), inputs=[], outputs=[1, 2, 3])
assert find_cv_flow(seven) is None
assert find_qubit_flow(seven).layers == ((1, 2, 3), (6,), (0, 4, 5))
```

[Which outcomes can be corrected](../tutorials/notebooks/16_which_outcomes_can_be_corrected_qubit_flows.ipynb)
follows these flows on the dense states, and shortens a pattern with a Pauli flow.

## Pitfalls

- **Layer numbers run backwards.** Layer 0 is the outputs; the highest layer is measured first.
  `QubitFlow.order` gives a measurement order.
- **Ask for the axes.** `find_qubit_flow` does not look at angles. A node at angle 0 in `XY` is treated as a
  plane unless `labels` says `"X"`; `pauli_label` makes the label from the measurement.
- **A flow with axes holds for those Pauli measurements only.** `to_pattern` refuses another angle on
  them.
- **No flow does not mean not deterministic.** At special angles, or on special input states, a
  pattern can be deterministic without a flow. A flow read by `flow_of_pattern` proves determinism;
  `None` proves nothing in general.
- **A correction set can contain its own node** (`YZ`, `XZ`, `Z`). This is the bookkeeping of the
  stabilisers, not a correction: nothing is applied to a measured node.
- **Weight 1, no self-loops.** CZ has no strength; a graph with other weights raises `InputError`.
- **A flow is not unique.** Compare existence and depth between libraries, not correction sets.

graphix finds the same flows with another algorithm (Mitosek and Backens, arXiv:2410.23439). The
comparisons, and the two issues found in graphix 0.4.1, are in `docs/design/equivalence.md`, "Q3".
