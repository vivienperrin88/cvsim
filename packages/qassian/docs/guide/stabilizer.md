# Stabiliser states

## The physics

A state of $n$ qubits takes $2^n$ amplitudes, unless it is special. A **stabiliser state** is fixed by $n$
commuting products of Paulis, its stabilisers. Starting from $|0\dots0\rangle$, the Clifford gates ($H$, $S$, CZ
and their products) and the measurements of Paulis only lead to such states, so a computer follows
them at a small cost for any number of qubits (the Gottesman-Knill theorem).

**Graph form.** Every stabiliser state is a graph state with a single-qubit Clifford on each qubit (Van den
Nest, Dehaene and De Moor, Phys. Rev. A 69, 022316, 2004):

$$
|\psi\rangle = \bigotimes_k C_k \, |G\rangle , \qquad |G\rangle = \prod_{(i,j) \in G} CZ_{ij} \, |{+}\dots{+}\rangle .
$$

The graph state is fixed by $K_a = X_a \prod_{b \in N(a)} Z_b$, with $N(a)$ the neighbours of $a$.

**Local complementation.** Several graphs describe the same state. Let $G*a$ be $G$ with the edges between the
neighbours of $a$ complemented: added where absent, removed where present. Up to a global phase

$$
|G\rangle = R_X(-\tfrac{\pi}{2})_a \prod_{b \in N(a)} S_b \; |G*a\rangle .
$$

This one rule gives all the others (Anders and Briegel, Phys. Rev. A 73, 022334, 2006). At most two
complementations turn any Pauli on a qubit into $\pm Z$ on the graph. Measuring $Z$ then removes the qubit and
its edges, with a $Z$ on each neighbour when the outcome is 1. A CZ between two qubits whose Cliffords keep
$Z$ adds or removes an edge.

**Outcomes.** A Pauli measurement on a stabiliser state has probability $\frac12$ for each outcome, or a certain
outcome. Nothing in between exists.

## In qassian

- `qassian.qubit.StabilizerState(num_qubits, edges=(), cliffords=None)`: the state above, with `cliffords` as
  indices into the [table of the 24 Cliffords](qubits.md). Also `zero(n)`, `plus(n)` and `single(state)`.
- The same operations as `StateVector`: `apply(gate, qubits)` for a single-qubit Clifford, `CZ`, `CX` or
  `SWAP`; `project(qubit, state)` on an eigenstate of $X$, $Y$ or $Z$; `insert(position, state)`.
- `edges`, `cliffords`, `stabilizers()` (generators such as `"+XZI"`), `local_complement(qubit)`,
  `expectation({qubit: pauli})` (exactly $-1$, 0 or 1), `isclose(other)` (exact), `to_state_vector()` (up to
  20 qubits).
- **Backend** `"stabilizer"`: qubit programs whose angles are multiples of $\pi/2$, with sampled Pauli
  measurements and corrections `qX`, `qZ`, and no limit on the number of qubits; `qRZZ` and `qCCX` are refused at any angle. `backends.run` tries the
  state vector first, so the stabiliser backend is chosen alone only for programs that hold more than 20 qubits.

## Examples

The star graph and the complete graph are the same state: complementing the star at its centre joins all
its leaves.

```python
import itertools

from qassian.qubit import StabilizerState

star = StabilizerState(4, edges=[(0, 1), (0, 2), (0, 3)])
assert star.stabilizers() == ("+XZZZ", "+ZXII", "+ZIXI", "+ZIIX")

complete = star.local_complement(0)
assert complete.edges == tuple(itertools.combinations(range(4), 2))
assert complete.isclose(star)
```

A GHZ state of 500 qubits. One $Z$ measurement decides all the others.

```python
from qassian.qubit import gates

n = 500
ghz = StabilizerState.zero(n).apply(gates.H, [0])
for k in range(n - 1):
    ghz = ghz.apply(gates.CX, [k, k + 1])
assert ghz.expectation({q: "X" for q in range(n)}) == 1
assert ghz.expectation({0: "Z"}) == 0 and ghz.expectation({0: "Z", 499: "Z"}) == 1

probability, rest = ghz.project(0, [0, 1])  # outcome |1⟩
assert probability == 0.5 and rest.expectation({498: "Z"}) == -1
```

The same as a program, with sampled outcomes: they are all equal.

```python
import numpy as np

from qassian import backends, ir
from qassian.ir import op

ops = [op("qH", 0)] + [op("qCX", (k, k + 1)) for k in range(99)]
ops += [op("qMeasure", k, plane="XZ", label=f"m{k}") for k in range(100)]
result = backends.run(ir.Program(100, ops), rng=np.random.default_rng(3))
assert result.backend == "stabilizer"
assert len({o.value for o in result.outcomes}) == 1
assert [o.density for o in result.outcomes] == [0.5] + [1.0] * 99
```

[Doing the Clifford part first](../tutorials/notebooks/17_doing_the_clifford_part_first.ipynb) starts from these
rules and uses them to shrink a pattern; the [next page](pauli_removal.md) describes that step.

## Pitfalls

- **The graph is not unique.** Two states with different `edges` and `cliffords` can be equal; compare with
  `isclose`, not field by field.
- **Clifford angles only.** One rotation by another angle and the program needs a state vector. The error names the
  operation. An angle that depends on an outcome is checked when the program runs.
- **Global phases are not kept.** Only $|\psi\rangle$ up to a phase is stored.
- **`project` takes a state, not a Pauli**: the outcome 0 of $X$ is `gates.plane_state("XY", 0.0)`.
- **Dense graphs cost more.** Memory follows the number of edges, up to $n(n-1)/2$.

graphix keeps its graph states in the same kind of form. The comparison, and three issues found in graphix
0.4.1, are in `docs/design/equivalence.md`, "Q4".
