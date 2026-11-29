# Measurement patterns

## The idea

A graph state is the resource of a measurement-based computation (see [graphs](graphs.md)); a
*pattern* is the computation itself: which nodes are prepared, which edges are made, which nodes
are measured and with what settings, and how later operations depend on the outcomes. qassian writes
patterns with five commands, those of the CV measurement calculus as qlustrix's documentation
writes them, each defined in qassian's conventions ($\hbar = 1$, $[q, p] = i$):

| command | operation |
| --- | --- |
| `N(j, r, θ)` | prepare node $j$ squeezed by $r$ along $x_\theta = \cos\theta\,q + \sin\theta\,p$: the state $S(r, 2\theta)\lvert 0\rangle$; $\theta = \pi/2$ (default) squeezes $p$ |
| `E(i, j, w)` | the controlled-Z $e^{i w q_i q_j}$ |
| `M(j, α, β, γ)` | apply $U = e^{i\alpha q} e^{i\beta q^2} e^{i\gamma q^3}$ to node $j$, then measure $p$; the outcome $m_j$ is the measured $p$ |
| `X(j, s)` | the shift $e^{-isp}$: $q \to q + s$ |
| `Z(j, t)` | the shift $e^{itq}$: $p \to p + t$ |

Parameters of `M`, `X` and `Z` may be polynomials of earlier outcomes, written with `outcome(j)`:
this is how corrections follow the measurements (the same expressions as [feed-forward](feedforward.md)).

**The wire.** The simplest pattern teleports one mode into another:

$$
N_1(r)\;E_{0,1}(w)\;M_0(\alpha, \beta)\;X_1(-m_0/w) .
$$

As $r \to \infty$ the ancilla becomes $\lvert p = 0\rangle$, the edge multiplies the wavefunction by
$e^{i w q_0 q_1}$, and projecting node 0 on $\langle p = m_0\rvert$ leaves node 1 in
$\tilde\varphi(m_0 - w q_1)$, the Fourier transform of $\varphi = U\psi$. The correction removes the
$m_0$: the output is $\sqrt w\,\tilde\varphi(-w q)$, that is

$$
\psi \;\mapsto\; D(w)\,F\,U(\alpha, \beta)\,\psi, \qquad
U(\alpha, \beta) = e^{i\alpha q} e^{i\beta q^2} \;(\text{first } P(2\beta), \text{ then } p \to p + \alpha),
$$

with $F = R(\pi/2)$ ($q \to -p$, $p \to q$) and $D(w)$ the scaling $q \to q/w$, $p \to wp$ (the
squeezer $S(\ln w)$ when $w > 0$, times the parity $R(\pi)$ when $w < 0$). This is the
teleportation of Gu et al. (Phys. Rev. A 79, 062318, 2009). At finite $r$ the output's $p$ gets the
ancilla noise $e^{-2r}/2$: the price of every measurement-based gate.

**Chains and two-mode gates.** Wires in a row compose their unitaries, the first step applied first.
Two wires whose outputs are joined by an edge $E_{2,3}(g)$ give a logical $CZ(g)$, provided the
corrections are moved across that edge: $X_2(s)$ before $E_{2,3}(g)$ is $E_{2,3}(g)$ then $X_2(s)$
and $Z_3(gs)$, from $E\,p_2\,E^\dagger = p_2 - g q_3$.

**Standard form.** Any runnable pattern can be rewritten as all `N`, then all `E`, then all `M`, then
the corrections left on outputs (Danos, Kashefi and Panangaden, "The measurement calculus", 2007,
for qubits; the CV rules re-derived in qassian's conventions). Three rules suffice, in time order:

$$
X_i(s)\,E_{ij}(w) \to E_{ij}(w)\,X_i(s)\,Z_j(ws), \qquad Z_i(t)\,E_{ij}(w) \to E_{ij}(w)\,Z_i(t),
$$

$$
X_i(s)\,M_i^{\alpha,\beta,\gamma} \to M_i^{\alpha + 2\beta s + 3\gamma s^2,\ \beta + 3\gamma s,\ \gamma},
\qquad Z_i(t)\,M_i^{\alpha,\beta,\gamma} \to M_i^{\alpha + t,\ \beta,\ \gamma} .
$$

The last two hold because a shift in $q$ before $U$ is $U(q + s)$ up to a phase, and measuring $p$
after $Z(t)$ is measuring $p + t$. The standard form shows the resource (the open graph: the graph of
the `E` commands, its inputs and outputs) separated from the measurements; flow (S16) works on it.

**Signal shifting.** $e^{i\alpha q}$ before a measurement of $p$ only shifts the measured value:
measuring with $\alpha + t$ and getting $m_j$ leaves the same state as measuring with $\alpha$ and
getting $m_j - t$. So the part of $\alpha$ that depends on earlier outcomes can be removed, provided
every later expression uses $m_j + t$ in place of the old outcome (the CV form of signal shifting,
Danos, Kashefi and Panangaden 2007). After standardisation every $\beta$ of a Gaussian pattern
($\gamma = 0$) is constant, so after signal shifting a Gaussian pattern measures with fixed settings:
the outcomes are needed only by the corrections on the outputs, which a device without fast
feed-forward can apply afterwards in classical processing.

**Space.** The standard form prepares every node before measuring any. Measuring a node as soon as
its neighbours exist, and preparing each node just before it is needed, keeps fewer nodes alive at
once: a chain of any length needs two. `max_space` counts the largest number of live nodes;
`minimize_space` reorders greedily (the next measurement is one that needs the fewest new nodes) and
gives the same computation.

The guide book derives each rule and the wire in qassian's conventions (chapter "Measurement
patterns").

## In qassian

- `qassian.mbqc.N`, `E`, `M`, `X`, `Z`: frozen dataclasses with the parameters above; `outcome(j)`
  is the polynomial of the outcome of node $j$ (the measurement label `m<j>`).
- `qassian.mbqc.Pattern(commands, inputs)`: validated in time order (each node prepared once, used
  only while live, outcomes referred to only after their measurement). Views: `nodes`, `measured`
  (in time order), `outputs`, `graph()`, `open_graph()`, `is_standard`; `standardize()`; `str(p)`;
  `to_json` / `from_json` (schema `qassian.pattern/1`); `shift_signals()` (the new pattern and the
  old outcomes in terms of the new); `max_space()` and `minimize_space()`.
- `qassian.mbqc.OpenGraph(graph, inputs, outputs, nodes)`: the resource with labelled nodes;
  `measured` and `prepared`.
- `qassian.mbqc.to_program(pattern, inputs)`: the ideal lowering to an `ir.Program` (decision D20):
  one mode `n<j>` per node, `N` → `Squeezed(r, 2θ)`, `E` → `CZ(w)`, `M` → `Z(α)`, `P(2β)`,
  `Homodyne(π/2)` labelled `m<j>`, `X` and `Z` → the shifts. `inputs` are preparations and gates on
  the input nodes. The program runs on any backend; `outcomes={"m0": …}` fixes outcomes.
- `qassian.mbqc.gadgets`: `wire(r, w, alpha, beta)`, `chain(r, steps, w)` and `cz_gadget(r, g, w)`;
  their ideal maps `wire_map`, `chain_map`, `cz_map` as `(S, d)`, `x → S x + d`; and
  `fidelity_to_ideal(output, inputs, (S, d))`.
- `qassian.viz.draw(pattern)`: the graph of the pattern with its inputs, outputs and measurements
  ([drawings](visualisation.md)).

## Examples

A wire with $w = 1.3$ on a squeezed coherent input: at $r = 6$ the output is the ideal
$D(w)\,F\,U(\alpha, \beta)$ of the input, to the order $e^{-2r}$.

```python
import math

import numpy as np

from qassian import backends, ir
from qassian.core import conventions as cv
from qassian.mbqc import gadgets, outcome, to_program

w, alpha, beta = 1.3, 0.3, 0.2
pattern = gadgets.wire(6.0, w, alpha, beta)
assert str(pattern) == "N1(r=6) E0,1(w=1.3) M0(alpha=0.3, beta=0.2) X1(-0.769231*m0)"

inputs = [ir.op("Squeezed", 0, r=0.4), ir.op("X", 0, s=0.5), ir.op("Z", 0, t=-0.2)]
out = backends.run(to_program(pattern, inputs), outcomes={"m0": 0.37}).state

T = cv.squeezing(math.log(w)) @ cv.fourier() @ cv.shear(2 * beta)
mean_in = np.array([0.5, -0.2])
cov_in = cv.squeezing(0.4) @ cv.squeezing(0.4).T / 2
ideal_mean = T @ mean_in + cv.squeezing(math.log(w)) @ cv.fourier() @ np.array([0.0, alpha])
assert np.allclose(out.mean, ideal_mean, rtol=0, atol=1e-5)
assert np.allclose(out.cov, T @ cov_in @ T.T, rtol=0, atol=1e-5)
```

A chain of two wires is not in standard form; its standard form moves the corrections into the
measurement of node 1 and onto the output, and gives the same state for the same outcomes.

```python
chain = gadgets.chain(3.0, [(0.2, -0.1), (0.0, 0.4)])
standard = chain.standardize()
assert not chain.is_standard and standard.is_standard
assert str(standard) == "N1(r=3) N2(r=3) E0,1 E1,2 M0(alpha=0.2, beta=-0.1) M1(alpha=-0.8*m0, beta=0.4) Z2(-m0) X2(-m1)"

values = {"m0": 0.3, "m1": -0.5}
a = backends.run(to_program(chain), outcomes=values).state
b = backends.run(to_program(standard), outcomes=values).state
assert np.allclose(a.mean, b.mean, rtol=0, atol=1e-12) and np.allclose(a.cov, b.cov, rtol=0, atol=1e-12)
```

Signal shifting turns the standard form of the chain into one with fixed measurement settings; the
second outcome of the original is the new one minus the $2\beta_1 m_0$ the $X$ correction had
brought into $\alpha$. Reordered to save space, the chain holds two nodes instead of three.

```python
from qassian.ir import Ref

shifted, shifts = standard.shift_signals()
assert str(shifted) == "N1(r=3) N2(r=3) E0,1 E1,2 M0(alpha=0.2, beta=-0.1) M1(beta=0.4) Z2(-m0) X2(0.8*m0 - m1)"
assert shifts[1].evaluate({Ref("m0"): 1.0, Ref("m1"): 0.0}) == -0.8

new = {"m0": 0.3, "m1": -0.5}
old = {"m0": 0.3, "m1": shifts[1].evaluate({Ref("m0"): 0.3, Ref("m1"): -0.5})}
c = backends.run(to_program(shifted), outcomes=new).state
d = backends.run(to_program(standard), outcomes=old).state
assert np.allclose(c.mean, d.mean, rtol=0, atol=1e-12) and np.allclose(c.cov, d.cov, rtol=0, atol=1e-12)

assert (standard.max_space(), chain.minimize_space().max_space()) == (3, 2)
```

Patterns are plain data: JSON in and out, and their open graph.

```python
from qassian.mbqc import Pattern

cz = gadgets.cz_gadget(2.0, g=0.7)
assert Pattern.from_json(cz.to_json()) == cz
og = cz.open_graph()
assert (og.inputs, og.outputs) == ((0, 1), (2, 3))
assert og.graph.adjacency[2, 3] == 0.7
```

## Pitfalls and comparison with other libraries

- **The outcome is $p$, not $q$.** `M` measures $p$ after $U$; the lowering uses the homodyne angle
  $\pi/2$. A pattern written for a library that measures $q$ needs a Fourier gate folded in.
- **`N` squeezes $x_\theta$, the gate is $S(r, 2\theta)$.** qassian's `S(r, φ)` squeezes $x_{\varphi/2}$;
  the default $\theta = \pi/2$ of `N` gives `S(r, π)`, the $p$-squeezed node of a cluster state.
- **$\beta$ is the coefficient of $q^2$ in the exponent.** $e^{i\beta q^2}$ is `P(2β)`, since
  `P(s) = exp(i s q²/2)`; it shears $p \to p + 2\beta q$.
- **Corrections divide by the weight.** A wire of weight $w$ needs $X(-m/w)$ and rescales by
  $D(w)$; a weight of zero is refused.
- **Which distance to the ideal?** The moments approach the ideal map as $e^{-2r}$. The fidelity of
  the output for one fixed outcome, a pure state, approaches 1 as $e^{-4r}$; averaged over outcomes
  the output is mixed and $1 - F$ falls as $e^{-2r}$. Say which one you quote.
- **Signal shifting changes the outcomes.** The shifted pattern's outcomes are not the original's:
  translate them with the returned `shifts` before comparing samples of the two.
- **`minimize_space` is greedy.** It finds the least `max_space` on the tests' patterns (checked by an
  exhaustive search over measurement orders) but is not guaranteed to in general.
- **Cubic measurements.** `M` with $\gamma \ne 0$ is a valid pattern (and `standardize` handles it),
  but `to_program` refuses it: a cubic phase has no Gaussian lowering until the non-Gaussian
  commands of S32.
- **qlustrix.** qlustrix (GPL-3.0) is run only as a separate process in its own environment
  (`.reference-envs/qlustrix`), as a test-time reference. Its convention map was measured
  (CONVENTIONS.md, "Patterns"): its `N(node, r, θ)` is `S(r, 2θ)` here, its `squeezing_ratio` is the
  squeezing parameter $r$, its `E(w)` is `CZ(+w)`, and a correction with domain `{j: c}` is the shift
  $-c\,m_j$. Two upstream issues were found: its MrMustard backend ignores $\alpha$, and applies
  $\beta$ as $p \to p + 4\beta q$ instead of $2\beta q$ (`docs/design/equivalence.md`, "S15").
- **Other libraries.** The Walrus and MrMustard have no patterns; their states check the lowered
  programs (`docs/design/equivalence.md`). graphix has qubit patterns only (Q2).
