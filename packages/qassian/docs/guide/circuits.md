# Circuits, transpilation and the map of a pattern

## The idea

A measurement-based computer implements a *logical* computation: Gaussian gates on a few modes.
qassian writes it as a `Circuit` (decision D20: a circuit is always the logical object, a program the
physical one), with the gate operations of the IR:

| gate | operation |
| --- | --- |
| `R(θ)`, `S(r, φ)`, `P(s)`, `F` | rotation, squeezing, shear $e^{isq^2/2}$, Fourier $R(\pi/2)$ |
| `D(α)`, `X(s)`, `Z(t)` | displacements |
| `CZ(g)`, `CX(g)` | $e^{igq_aq_b}$, $e^{-igq_ap_b}$ |
| `BS(θ, φ)` | beam splitter, transmissivity $\cos^2\theta$ |

**Transpilation** turns a circuit into a [pattern](patterns.md). Each logical mode starts on an input
node and moves along wires. Runs of single-mode gates are multiplied into one map
$x \mapsto Sx + d$, done in a few wire steps. A step of weight $w$ measured with $\beta = s/2$ maps
$x \mapsto D(w) F P(s) x = \begin{pmatrix} -s/w & -1/w \\ w & 0 \end{pmatrix} x$. One step makes
every map with $d = 0$ ($F$, $F^{-1}$); two steps make every map with $d \ne 0$, with
$w_2 = -d\,w_1$, $s_1 = c/d$, $s_2 = b\,w_1 w_2$ ($w_1 = |d|^{-1/2}$ balances the weights); when
$|d| < |c|$ a first step $F$ is taken out, so three steps at most. On a device whose edges all have
weight 1 (`unit_weights=True`) four steps are needed: a step maps $x \mapsto F P(s) x$, and because
$F^4 = 1$,

$$
F P(s_4)\,F P(s_3)\,F P(s_2)\,F P(s_1) = U(-s_4)\,L(s_3)\,U(-s_2)\,L(s_1),
$$

with $L(s)$ the shear $p \to p + sq$ and $U(x)$ the shear $q \to q + xp$. Any matrix
$\begin{pmatrix} a & b \\ c & d\end{pmatrix}$ with $c \ne 0$ is $U\!\left(\tfrac{a-1}{c}\right)
L(c)\,U\!\left(\tfrac{d-1}{c}\right)$, and the first step handles $c = 0$: four unit-weight steps make
every single-mode Gaussian unitary (Ukai et al., Phys. Rev. A 81, 032315, 2010, cited from memory).
The displacement is a pair of shifts on the output. Weighted steps need about half the ancillas, and
add less noise. A `CZ(g)` is simply the edge $E(g)$ between the two
current nodes; `CX` is `CZ` between Fourier transforms of its target; a beam splitter is three `CX`
gates, because three shears make a rotation.

**The exact map of a pattern.** Averaged over its outcomes, a Gaussian pattern is a Gaussian channel
from its inputs to its outputs,

$$
x_\text{out} = X x_\text{in} + d + \text{noise of covariance } Y,
$$

exact at any squeezing. qassian computes it by writing every quadrature as a combination of the
input quadratures and of independent vacuum variables, one pair per prepared node, and replacing each
outcome by the quadrature it measures (the deferred-measurement principle: a correction controlled
by a measured quadrature commutes with everything later). For a deterministic pattern $X$ is the
ideal map at every $r$, and $Y$ falls as $e^{-2r}$: it is the noise finite squeezing adds to the gate.
Each prepared node's share of $Y$ is booked separately, and the shares add up to $Y$ exactly: the
[noise ledger](channels.md) of a whole measurement-based computation.

**Pre-contraction.** After standardisation and signal shifting every measurement of a Gaussian
pattern has fixed settings. A measured node that is not an input and has no input neighbour can then
be measured *before* the computation, on the resource alone: the resource shrinks to a Gaussian state
of the other prepared nodes, a Gaussian graph $Z'$ with complex weights (Menicucci, Flammia and van
Loock 2011, see [graphs](graphs.md)) whose mean moves linearly with the outcomes measured in advance.
This is the CV counterpart of removing Pauli measurements from a qubit pattern.

The guide book derives both decompositions, the reductions of `CX` and `BS` and the map
(chapter "Circuits and the map of a pattern"); the tutorial
[From a circuit to a pattern](../tutorials/notebooks/11_from_a_circuit_to_a_pattern.ipynb) uses all of
them on a two-mode gate; [A first CV-MBQC program](../tutorials/notebooks/12_a_first_cv_mbqc_program.ipynb)
follows one program from the circuit to its shots, and
[Gate noise against squeezing](../tutorials/notebooks/13_gate_noise_against_squeezing_a_sweep.ipynb)
looks at the error of many random gates.

## In qassian

- `qassian.mbqc.Circuit(num_modes, gates)`, the gates made with `ir.op`; `gaussian_map()` gives
  $(S, d)$, `to_program(inputs)` the program on modes `c0, c1, …` (the reference).
- `qassian.mbqc.transpile(circuit, r)` returns `(pattern, outputs)`, `outputs[k]` the node that holds
  mode `k` at the end.
- `qassian.mbqc.gadgets.single_mode(r, S, d, unit_weights=False)`, with its steps from
  `gadgets.weighted_steps(S)` (one to three) or `gadgets.shear_steps(S)` (four, weight 1);
  `transpile(circuit, r, unit_weights=False)`.
- `qassian.mbqc.pattern_map(pattern)` and, for any program with homodyne measurements and affine
  feed-forward, `qassian.gaussian.maps.program_map(program, inputs)`: a `GaussianMap` with `X`, `Y`,
  `d`, `shares`, `apply(state)`, `channel()` and `ledger(state)`.
- `qassian.mbqc.removable(pattern)` lists the nodes that can be measured first;
  `qassian.mbqc.precontract(pattern, nodes=None)` (standard form required) returns a `Precontracted`
  with `removed`, `resource_nodes`, `graph` ($Z'$), `gain` and `offset` (the mean
  $\mu = \text{gain}\,(m - \alpha)$), `pattern(outcomes)` (the rest, with the removed outcomes
  substituted), `resource_ops(outcomes)` and `to_program(inputs, outcomes)`.

## Examples

A wire's map is the ideal map with $\tfrac12 e^{-2r}$ of noise in $p$, booked under its ancilla:

```python
import math

import numpy as np

from qassian.mbqc import gadgets, pattern_map

m = pattern_map(gadgets.wire(2.0, w=1.3))
S, d = gadgets.wire_map(1.3)
assert np.allclose(m.X, S, rtol=0, atol=1e-12)
assert np.allclose(m.Y, np.diag([0.0, math.exp(-4.0) / 2]), rtol=0, atol=1e-12)
assert [s.component for s in m.shares] == ["N1"]
```

A two-mode circuit, its pattern, and the agreement of their maps: $X$ and $d$ are exact, the noise
falls by $e^2$ per unit of squeezing.

```python
from qassian import ir
from qassian.mbqc import Circuit, transpile

circuit = Circuit(2, [ir.op("S", 0, r=0.3), ir.op("BS", (0, 1), theta=0.6), ir.op("D", 1, alpha=0.2j)])
S, d = circuit.gaussian_map()
noise = []
for r in (3.0, 4.0):
    pattern, outputs = transpile(circuit, r)
    m = pattern_map(pattern)
    rows = [m.outputs.index(n) for n in outputs]
    rows += [2 + k for k in rows]
    assert np.allclose(m.X[rows], S, rtol=0, atol=1e-11) and np.allclose(m.d[rows], d, rtol=0, atol=1e-11)
    noise.append(np.abs(m.Y).max())
assert abs(noise[0] / noise[1] - math.e**2) < 0.08
```

A five-step chain after signal shifting: the nodes away from the input are measured first, and for
the same outcomes the reduced computation gives the same output.

```python
from qassian import backends
from qassian.mbqc import precontract, to_program

chain = gadgets.chain(1.0, [(0.2, 0.1), (0.3, -0.2), (0.1, 0.4), (0.0, 0.3), (-0.2, 0.1)])
shifted, _ = chain.standardize().shift_signals()
pc = precontract(shifted)
assert pc.removed == (2, 3, 4) and pc.resource_nodes == (1, 5)
outcomes = {f"m{k}": 0.3 * k - 0.4 for k in range(5)}
inputs = [ir.op("Squeezed", 0, r=0.3)]
a = backends.run(to_program(shifted, inputs), outcomes=outcomes).state
b = backends.run(pc.to_program(inputs, outcomes), outcomes={"m0": -0.4, "m1": -0.1}).state
assert np.allclose(a.mean, b.mean, rtol=0, atol=1e-11) and np.allclose(a.cov, b.cov, rtol=0, atol=1e-11)
```

## Pitfalls and comparison with other libraries

- **Averaged, not conditional.** The map describes the output averaged over outcomes. For one fixed
  outcome the output is another Gaussian state, whose mean is off by about $m\,e^{-2r}$; since a
  typical outcome is of order $e^{r}$ (the anti-squeezed quadrature of the ancilla), one shot is off
  by $e^{-r}$ (tested against the closed form of the wire and with 4000 sampled shots).
- **Outputs are reordered.** `pattern.outputs` is sorted by node; use the `outputs` returned by
  `transpile` to find each logical mode.
- **Patterns grow fast.** Four nodes per block of single-mode gates and three CZ gates per beam
  splitter: a beam splitter with its Fourier transforms costs many nodes.
- **Pre-contraction needs the standard form**, and usually signal shifting first: before it, the
  settings of later measurements depend on outcomes and no node is removable.
- **Other libraries.** graphix transpiles [qubit circuits](qubit_circuits.md) only; qlustrix has no circuits. The Walrus
  and MrMustard have no measurement-based computation; the maps are checked against the deferred-
  measurement program on qassian's backends and the Fock oracle (`docs/design/equivalence.md`, "S17").
