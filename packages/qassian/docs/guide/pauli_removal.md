# Removing Pauli measurements

## The physics

In a [qubit pattern](qubit_patterns.md), a measurement whose angle is a multiple of $\pi/2$ measures a Pauli. On a
graph state this only gives another graph state, up to single-qubit Cliffords
([stabiliser states](stabilizer.md)). A classical computer can therefore do all these measurements in
advance, and the device prepares the smaller graph directly. What is left measures only the other angles: the
Clifford part of the computation is gone (Raussendorf, Browne and Briegel, Phys. Rev. A 68, 022312, 2003; Hein,
Eisert and Briegel, Phys. Rev. A 69, 062311, 2004).

**They need no correction first.** A Pauli measurement may be preceded by corrections $X^s Z^t$ that depend on
earlier outcomes. They only flip its outcome: by $s$ for $Y$ and $Z$, by $t$ for $X$ and $Y$. The flip is added
to every later use of the outcome, and the measurement no longer waits for anything.

**What can be removed.** The rules need a neighbour prepared in $|+\rangle$ or none at all. Inputs hold an
arbitrary state, so a Pauli measurement *on an input* stays, and so does an $X$ measurement whose neighbours are
all inputs. Backens, Miller-Bakewell, de Felice, Lobski and van de Wetering (Quantum 5, 421, 2021, Theorem 4.12)
prove that a pattern with a [generalised flow](qubit_flows.md) loses all the others, and keeps a flow.

**The outcome.** Doing a measurement in advance fixes its outcome. For a deterministic pattern the choice does
not matter. Most outcomes are random, and 0 is taken. Some are certain, and the certain value must be taken,
even when it is 1.

**Space.** A node is *alive* from its preparation to its measurement. A simulator or a device must hold all the
nodes alive at once, not all the nodes of the pattern; the order of the measurements decides how many.

## In qassian

- `qassian.mbqc.remove_pauli_measurements(pattern, outcomes=None)` returns a `PauliRemoval`:
  - `pattern`: what is left, in standard form; the nodes keep their numbers;
  - `outcomes`: the outcome fixed for each removed node. The argument `outcomes={node: bit}` chooses some of
    them; a value of probability zero raises `InputError`;
  - `original_outcomes(outcomes)`: the outcomes of the original pattern for a run of the new one.
- `QubitPattern.max_space()`: the largest number of nodes alive at once.
- `QubitPattern.minimize_space()`: the same computation, measured in an order that keeps few nodes alive (the
  greedy rule of the [CV patterns](patterns.md)); it returns the pattern itself when it finds nothing better.
- The qubit backends hold only the nodes alive: 20 for the state vector, 10 for the density matrix, however
  long the pattern.

## Examples

A wire of 12 nodes with two angles that are not Paulis. Four nodes are left: the input, the two angles and the
output.

```python
import math

import numpy as np

from qassian import backends
from qassian.mbqc import OpenGraph, find_qubit_flow, graphs, remove_pauli_measurements
from qassian.mbqc.qubit_patterns import to_program

wire = OpenGraph(graphs.line(12), inputs=[0], outputs=[11])
angles = {k: ("XY", math.pi / 2 if k % 3 == 1 else 0.0) for k in range(11)}
angles[4], angles[8] = ("XY", 0.7), ("XY", -0.4)
pattern = find_qubit_flow(wire).to_pattern(angles)

removal = remove_pauli_measurements(pattern)
assert removal.pattern.nodes == (0, 4, 8, 11)
assert set(removal.outcomes.values()) == {0}

rng = np.random.default_rng(1)
whole = backends.run(to_program(pattern), "statevector", rng=rng)
small = backends.run(to_program(removal.pattern), "statevector", rng=rng)
assert small.state.isclose(whole.state)
```

A certain outcome of 1: $-X$ measured on an isolated $|+\rangle$. The correction that depends on it must act.

```python
from qassian.mbqc import QubitPattern
from qassian.mbqc.qubit_patterns import C, M, N, Z
from qassian.qubit import clifford

alone = QubitPattern([N(0), N(1), M(0, "XY", math.pi), Z(1, {0})])
removal = remove_pauli_measurements(alone)
assert removal.outcomes == {0: 1}
assert removal.pattern == QubitPattern([N(1), C(1, clifford.NAMES.index("Z"))])
```

Space: a wire of 40 nodes needs two at a time, so a state vector runs it.

```python
long = find_qubit_flow(OpenGraph(graphs.line(40), [0], [39])).to_pattern({k: ("XY", 0.1 * k) for k in range(39)})
assert long.standardize().max_space() == 40
short = long.minimize_space()
assert short.max_space() == 2
assert backends.run(to_program(short), rng=np.random.default_rng(2)).backend == "statevector"
```

[Doing the Clifford part first](../tutorials/notebooks/17_doing_the_clifford_part_first.ipynb) applies both steps
to a two-qubit computation.

## Pitfalls

- **Fewer nodes can need more space.** Removing a node joins its neighbours, so the graph that is left is denser and
  can keep more nodes alive at once than the original pattern did. Compare `minimize_space().max_space()` before
  and after.
- **A pattern that is not deterministic keeps one branch**, the one of the fixed outcomes. `original_outcomes` names
  it; `outcomes` chooses another.
- **The angle decides, within $10^{-12}$.** An angle computed as a multiple of $\pi/2$ with a larger error is an
  ordinary angle.
- **`outcomes` are given before the corrections.** When domains act on a removed node, its outcome in the original
  pattern also depends on the others; `original_outcomes` adds them.
- **`minimize_space` is greedy.** It reaches the least space on most small patterns (an exhaustive search in the tests),
  not on all.

graphix 0.4.1 removes the same measurements. It assumes the outcome 0 everywhere, which gives a wrong state when 1
is certain, and it drops measured nodes left without edges. `Pattern.simulate` does this by default. The
comparison is in `docs/design/equivalence.md`, "Q4".
