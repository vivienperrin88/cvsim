# CV flow

## The idea

Every measurement of a pattern has a random outcome $m_j$, and the state it leaves depends on
$m_j$: measuring node $j$ and getting $m_j$ leaves the state that measuring it after $Z_j(-m_j)$ and
getting 0 would leave. A pattern is *deterministic* when later operations undo that dependence, so
that its output is the same for every outcome (in the ideal limit $r \to \infty$). *Flow* says when
this is possible on a given open graph $(G, I, O)$ and gives the corrections.

In the ideal limit every non-input node $k$ of the graph state is unchanged by its stabiliser
$X_k(s) \prod_l Z_l(A_{kl} s)$ (Booth and Markham, Quantum 7, 1146, 2023, Lemma 2). Applying such
stabilisers with weights $-c_k m_j$ on the nodes $k$ that are not yet measured changes nothing on
them, and leaves the back-action $Z_l(-(A c)_l\, m_j)$ on the nodes $l$ already measured. The
correction works if that back-action is exactly the $Z_j(-m_j)$ to undo and nothing on the others:

$$
A[P, C]\; c = e_j ,
$$

where $P$ is the past of $j$ (itself and every node measured before it), $C$ the nodes neither in
the past nor inputs (an input has no stabiliser), and $A[P, C]$ the *correction matrix* (Def. 5 of
the paper). After measuring $j$ the pattern applies

$$
\prod_{k} X_k(-c_k m_j) \;\prod_{l \text{ unmeasured}} Z_l\big(-(A c)_l\, m_j\big) .
$$

An open graph has a **CV flow** (Def. 6) when its measured nodes can be ordered so that every
equation has a solution. Nodes measured at the same time form a *layer*; their equations must hold
with the whole layer in the past. qassian stores a flow by layers, numbered as by Mhalla and Perdrix
(2008), qlustrix and graphix: layer 0 is the outputs, and layer $k + 1$ is measured before layer $k$.

**Search.** Starting from the outputs, each round puts into the next layer every remaining node whose
equation has a solution with the nodes already placed (inputs excepted) as corrections and all
remaining nodes as the past (Appendix B of the paper). A node that can be corrected stays correctable
when the past shrinks and the corrections grow, so the search finds a flow whenever one exists; the
tests check this against all orders on small graphs.

**Which correction?** When the correction matrix has more columns than rank, many $c$ solve the
equation. `method="l2"` takes the one of least Euclidean norm; `method="l1"` the one of least
$\sum_k |c_k|$, which usually has fewer non-zero entries and so fewer feed-forward operations.
With as many inputs as outputs the choice does not change the computation at all: two valid
corrections differ by a shift proportional to the outcome, and since the outcome carries the
anti-squeezed noise $e^{r}$ while no coefficient depends on $r$, a pattern that converges for both
leaves no room for that shift. Their exact maps ([circuits](circuits.md)) are equal, noise included,
so L1 saves feed-forward for free. (On random graphs the search by layers even found the correction
unique whenever $|I| = |O|$; the choice appears with `check_order`.)

**Causal flow** (Def. 3) is the special case where each node $j$ is corrected on a single neighbour
$f(j)$, with $c = e_{f(j)}/A_{j f(j)}$: the wire's $X_1(-m_0/w)$. Every causal flow is a CV flow; the
converse fails (the hexagon below).

**Convergence needs as many inputs as outputs.** The paper proves that the corrected pattern tends
to a unitary as $r \to \infty$ when $|I| = |O|$. With fewer inputs the output still does not depend
on the outcomes, but it is a finitely squeezed resource whose variances grow as $e^{2r}$: there is no
limit state.

The guide book derives the equation from the stabilisers and gives the algorithm with its cost
(chapter "CV flow"); the tutorial
[Which corrections? CV flow on a graph](../tutorials/notebooks/10_which_corrections_cv_flow_on_a_graph.ipynb)
runs the flows below and their patterns.

## In qassian

- `qassian.mbqc.find_cv_flow(og, method="l2")`: a flow with the fewest layers, or `None`.
- `qassian.mbqc.check_order(og, order, method="l2")`: the flow that measures the nodes one by one in
  the given order, or `None` if some measurement cannot be corrected.
- `qassian.mbqc.causal_flow(og)`: a causal flow with the fewest layers, or `None`.
- `qassian.mbqc.CVFlow(open_graph, layers, corrections)`: a flow; building one checks every
  equation, so a flow from elsewhere (a file, another library) can be verified. Views: `layers`,
  `corrections` (`{j: {k: c_k}}`), `depth`, `order`, `is_causal`, `z_corrections(j)`.
- `CVFlow.to_pattern(r, measurements)`: the pattern `N`, `E`, then each layer's measurements
  `M(j, α_j, β_j)` followed by their corrections, ready for `to_program`.
- `qassian.mbqc.flows.correction_matrix(og, past)`: $A[P, (P \cup I)^c]$ with its row and column
  labels.

## Examples

The open graph of Fig. 2 of the paper: inputs 0–2, middle nodes 3–5, outputs 6–8. The search finds
two layers, and the corrections printed in the paper.

```python
import numpy as np

from qassian.mbqc import Graph, OpenGraph, find_cv_flow

edges = [
    (0, 3, 3),
    (0, 4, 1),
    (1, 4, 1),
    (1, 5, 1),
    (2, 3, 6),
    (2, 5, 4),
    (3, 6, 3),
    (3, 7, 1),
    (4, 6, 2),
    (4, 8, 4),
    (5, 7, 1),
    (5, 8, 1),
]
og = OpenGraph(Graph.from_edges(9, edges), inputs=[0, 1, 2], outputs=[6, 7, 8])
flow = find_cv_flow(og)
assert flow.layers == ((6, 7, 8), (3, 4, 5), (0, 1, 2))
c0 = [flow.corrections[0][k] for k in (3, 4, 5)]
assert np.allclose(c0, [2 / 9, 1 / 3, -1 / 3], rtol=0, atol=1e-12)
```

The pattern of a one-edge flow is the wire of [patterns](patterns.md), correction included.

```python
from qassian.mbqc import gadgets, graphs

wire_flow = find_cv_flow(OpenGraph(graphs.line(2, 1.3), inputs=[0], outputs=[1]))
assert wire_flow.is_causal and wire_flow.corrections == {0: {1: 1 / 1.3}}
assert str(wire_flow.to_pattern(2.0, {0: (0.3, 0.0)})) == str(gadgets.wire(2.0, 1.3, alpha=0.3))
```

The hexagon with every other node an output has no causal flow (each measured node has two output
neighbours) but a CV flow of one layer: node 0 is corrected by $\pm\tfrac12$ on the three outputs.
The cube with a missing vertex has none (Props. 25 and 26 of the paper).

```python
from qassian.mbqc import causal_flow

hexagon = OpenGraph(graphs.ring(6), inputs=[], outputs=[1, 3, 5])
assert causal_flow(hexagon) is None
flow = find_cv_flow(hexagon)
assert flow.layers == ((1, 3, 5), (0, 2, 4))
assert np.allclose([flow.corrections[0][k] for k in (1, 3, 5)], [0.5, -0.5, 0.5], rtol=0, atol=1e-12)

cube = OpenGraph(
    Graph.from_edges(7, [(0, 4), (0, 5), (0, 6), (1, 4), (1, 5), (2, 4), (2, 6), (3, 5), (3, 6)]),
    inputs=[],
    outputs=[4, 5, 6],
)
assert find_cv_flow(cube) is None
```

Two choices of correction for node 0 joined to outputs 1 and 2 with weights 1 and 2:

```python
fork = OpenGraph(Graph.from_edges(3, [(0, 1, 1.0), (0, 2, 2.0)]), inputs=[0], outputs=[1, 2])
l2 = find_cv_flow(fork, "l2").corrections[0]
l1 = find_cv_flow(fork, "l1").corrections[0]
assert np.allclose([l2[1], l2[2]], [0.2, 0.4], rtol=0, atol=1e-12)  # least Euclidean norm
assert set(l1) == {2} and abs(l1[2] - 0.5) < 1e-12  # one correction instead of two
```

## Pitfalls and comparison with other libraries

- **Layer numbers run backwards.** Layer 0 is the outputs and the highest layer is measured first,
  as in Mhalla and Perdrix, qlustrix and graphix. `CVFlow.order` gives a measurement order.
- **Nodes of one layer are measured together.** Their corrections must not act on each other, which
  is stronger than measuring them one after the other; `check_order` tests a sequential order.
- **The paper's teleportation formula.** Sec. 1.2 and Prop. 1 of Booth and Markham write the output
  $S(w) F U$ with correction $X(-wm)$; their own proof and eq. (30) give $S(1/w) F U$ and $X(-m/w)$,
  which is what qassian implements (CONVENTIONS.md, "Sources and errata").
- **Real weights, no self-loops.** The flow is defined for real weights and a zero diagonal
  (Sec. 1.3 of the paper); other graphs raise `InputError`.
- **A flow is not unique.** The hexagon has a flow of one layer and flows of three; the corrections
  depend on `method`. The paper calls the three-layer flow of the hexagon unique up to rotations: it
  is not the only flow.
- **qlustrix** has the same search (`find_cvflow`, methods `"l2"` and `"l1"`) and turns a flow into a
  pattern (`flow_to_pattern`); the contract tests compare layers, corrections and the output states
  (`docs/design/equivalence.md`, "S16").
- **graphix** has causal flow, g-flow and Pauli flow for qubits on unweighted graphs; the contract
  tests compare its causal flow with qassian's. g-flow and CV flow differ in both directions
  ([qubit flows](qubit_flows.md)): the hexagon has a CV flow and no g-flow; a graph of seven nodes has a
  g-flow and no CV flow. The cube with a missing vertex, the paper's example of the second case, has neither.
