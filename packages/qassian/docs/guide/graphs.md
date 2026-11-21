# Graphs and graph states

## The idea

A measurement-based computation starts from one entangled state, the *resource*, described by a
graph: one node per mode, one controlled-Z per edge. In continuous variables each node starts as a
mode squeezed in $p$, and an edge of weight $A_{jk}$ applies $e^{iA_{jk}q_jq_k}$. Ideally the
squeezing is infinite and the state is a joint eigenstate of the *nullifiers*

$$
\delta_j = p_j - \sum_k A_{jk}\,q_k = 0 .
$$

With finite squeezing $r$ the nullifiers fluctuate, each with variance $e^{-2r}/2$ (the vacuum has
$1/2$): this noise is what every measurement-based gate later inherits.

Menicucci, Flammia and van Loock (Phys. Rev. A 83, 042335, 2011) describe *any* Gaussian pure state
by a complex symmetric matrix, its Gaussian graph

$$
Z = V + iU, \qquad \psi_Z(q) \propto e^{\frac i2 q^T Z q}, \qquad (p - Zq)\,\psi_Z = 0,
$$

with $U$ positive definite. The real part $V$ is the cluster-state graph the state approximates;
the imaginary part is the error: $\mathrm{cov}(p - Vq) = U/2$. A canonical cluster state, squeezers
then CZ gates, has $Z = A + ie^{-2r}I$. Gaussian gates act on $Z$ by
$Z' = (C + DZ)(A + BZ)^{-1}$ for $S = \begin{pmatrix} A & B\\ C & D\end{pmatrix}$, and a homodyne
measurement of a node removes it: measuring $q$ deletes the node, measuring $p$ links its neighbours
($W - rr^T/t$ for a node of self-loop $t$ and links $r$).

CZ gates are hard to build optically. The same graph is reached, up to the finite-squeezing error,
by equal squeezers followed by one interferometer
$L = (I + iA)(I + A^2)^{-1/2}\,O$, where $O$ is any real orthogonal matrix (van Loock, Weedbrook and
Gu, Phys. Rev. A 76, 032321, 2007); then $Z = (A + i\epsilon)(I - i\epsilon A)^{-1}$ with
$\epsilon = e^{-2r}$.

The guide book derives each formula in qassian's conventions (chapter "Graph states").

## In qassian

- `qassian.mbqc.Graph`: an adjacency matrix, real (CZ weights) or complex (a Gaussian graph);
  `edges`, `neighbours(j)`, `Graph.from_edges(n, [(j, k, w), …])`. Generators in
  `qassian.mbqc.graphs`: `line`, `ring`, `star`, `complete`, `grid` (numbered row by row).
- `qassian.mbqc.graph_states`:
  `canonical_graph_state(A, r)` (squeezers $S(r, \pi)$ then $CZ(A)$) and `canonical_graph(A, r)`;
  `interferometer_graph_state(A, r, O)`, `cluster_interferometer(A, O)` and
  `interferometer_graph(A, r)`; `gaussian_graph(state)` and `graph_state(Z)` to go between a pure
  state and its $Z$; `nullifiers(A)` (the matrix $[-A\,|\,I]$), `nullifier_covariance(state, A)` and
  `approximation_error(Z)` $= \frac12\mathrm{tr}\,\mathrm{Im}\,Z$.
- `qassian.mbqc.graph_rules`: `apply_gate(Z, S, nodes)` and `homodyne(Z, node, phi)`, where `phi` is
  the angle of `measure.homodyne` ($x_\phi = \cos\phi\,q + \sin\phi\,p$).
- `qassian.mbqc.witnesses`: `witness(state, o1, o2, parties)` (negative proves that the state is not
  separable over `parties`), `bipartition_witnesses(state, A)` and `fully_inseparable(state, A)`.

## Examples

A four-node line squeezed by $r = 0.8$: its nullifiers have variance $e^{-2r}/2$ and its graph is
$A + ie^{-2r}I$.

```python
import math

import numpy as np

from qassian.gaussian import measure
from qassian.mbqc import graph_rules, graph_states, graphs, witnesses

A, r = graphs.line(4), 0.8
state = graph_states.canonical_graph_state(A, r)
C = graph_states.nullifier_covariance(state, A)
assert np.allclose(C, math.exp(-2 * r) / 2 * np.eye(4), rtol=0, atol=1e-13)

Z = graph_states.gaussian_graph(state)
assert np.allclose(Z.adjacency, A.adjacency + 1j * math.exp(-2 * r) * np.eye(4), rtol=0, atol=1e-12)
assert math.isclose(graph_states.approximation_error(Z), 2 * math.exp(-2 * r), rel_tol=1e-12)
```

The graph rules agree with the conditional state of a homodyne measurement: measuring $p$ on
node 1 links nodes 0 and 2.

```python
after = graph_rules.homodyne(Z, 1, math.pi / 2)
conditional = measure.homodyne(state, 1, math.pi / 2, outcome=0.4).state
assert np.allclose(graph_states.gaussian_graph(conditional).adjacency, after.adjacency, rtol=0, atol=1e-11)
assert after.adjacency[0, 1] != 0  # a new link between the neighbours of the measured node
```

Squeezers and one interferometer give the same graph in the limit, whatever the orthogonal matrix,
with exactly the squeezing they were given.

```python
square = graphs.ring(4)
rotation = np.eye(4)[[1, 0, 3, 2]]
made = graph_states.interferometer_graph_state(square, 1.0, rotation)
expected = graph_states.interferometer_graph(square, 1.0)
assert np.allclose(graph_states.gaussian_graph(made).adjacency, expected.adjacency, rtol=0, atol=1e-11)
```

Every bipartition of the line is certified entangled: the two nullifiers of neighbours across the
cut have total variance $e^{-2r}$, below the separable bound $2$.

```python
values = witnesses.bipartition_witnesses(state, A)
assert len(values) == 7 and all(math.isclose(v, math.exp(-2 * r) - 2, rel_tol=1e-12) for v in values.values())
assert witnesses.fully_inseparable(state, A)
```

## Pitfalls and comparison with other libraries

- **Squeezing direction.** Cluster-state nodes are squeezed in $p$: `GaussianState.squeezed(r, math.pi)`.
  `squeezed(r)` with the default angle squeezes $x$ and gives a graph $ie^{2r}$, the wrong limit.
- **Units of the witness bound.** In qassian's units (vacuum variance $1/2$) two neighbouring
  nullifiers of unit weight are entangled when their variances sum below $2$. Papers that set the
  vacuum variance to $1/4$ write the same condition "below 1". A witness proves entanglement; failing
  it proves nothing.
- **Paper conventions.** Menicucci et al.'s phase shift $S_\text{phase}(\theta)$ is qassian's
  `R(-θ)`; their $S_\text{squeeze}(r)$ squeezes $p$ and is qassian's `S(r, π)`; the matrix $L$ of
  their Appendix C is the adjoint of the matrix given to `ops.interferometer`. The homodyne angle
  needs no change (CONVENTIONS.md, "Sources and errata").
- **A real graph has no state.** `graph_state(A)` with a real `A` raises `PhysicalityError`: the
  ideal cluster state is the limit $r \to \infty$, not a normalisable state.
- **Bipartitions grow as $2^{N-1}$.** `bipartition_witnesses` checks them all; keep $N$ small.
- **Other libraries.** The Walrus and MrMustard have no Gaussian graphs, graph rules or witnesses.
  The states themselves are compared: squeezers and CZ gates against MrMustard, squeezers and the
  interferometer against The Walrus (`docs/design/equivalence.md`, "S14"). The graph rules are checked
  against qassian's homodyne conditioning and the Fock oracle; qlustrix's CV patterns come with S15.
