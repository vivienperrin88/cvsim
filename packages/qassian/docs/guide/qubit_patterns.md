# Qubit patterns

## The physics

A qubit *pattern* is a measurement-based computation written as commands in time order on
numbered nodes (Danos, Kashefi and Panangaden, "The measurement calculus", J. ACM 54, 8, 2007).
Some nodes are inputs, which hold the state to process; the others are prepared by the pattern.
The nodes still unmeasured at the end are the outputs. qassian uses graphix's six commands, with
angles in radians:

| command | operation |
| --- | --- |
| `N(j, plane, α)` | prepare node $j$ in the $+1$ eigenstate of $\cos\alpha\,A + \sin\alpha\,B$; the default is $\lvert +\rangle$ |
| `E(i, j)` | the controlled-Z $CZ_{ij}$ |
| `M(j, plane, α, s, t)` | apply $X^{s}Z^{t}$ to node $j$, then measure $\cos\alpha\,A + \sin\alpha\,B$; outcome $m_j = 0$ for $+1$ |
| `X(j, domain)`, `Z(j, domain)` | $X^{s}$ or $Z^{s}$ on node $j$ |
| `C(j, k)` | the single-qubit Clifford of index $k$ (graphix's order: 0 is $I$, 6 is $H$) |

The planes are those of the [qubits](qubits.md) page: $(A, B) = (X, Y)$, $(Z, Y)$, $(Z, X)$ for
`XY`, `YZ`, `XZ`. A **domain** is a set of earlier measured nodes, and its value $s$ is the parity of
their outcomes, $s = \bigoplus_{k \in \text{domain}} m_k$. Domains are how a pattern adapts to its
outcomes: a measurement with $s$ and $t$ domains measures as though the byproduct $X^s Z^t$ had
been undone first.

**The wire.** Measuring an input $\psi$ in the $XY$ plane at angle $\theta$, after an edge to a
$\lvert +\rangle$ ancilla, leaves the ancilla in $X^{m_0} J(\theta)\psi$ with $J(\theta) = H R_Z(-\theta)$,
for either outcome with probability $1/2$. The correction $X^{m_0}$, written `X(1, {0})`, removes the
byproduct:

$$
N_1\;E_{0,1}\;M_0^{XY,\theta}\;X_1^{\{0\}} \;:\; \psi \mapsto H R_Z(-\theta)\,\psi .
$$

A pattern is **deterministic** when every branch with a nonzero probability gives the same output
state up to a global phase. Chains of wires compose: each byproduct either becomes part of a later
measurement's domains or a correction left on the outputs.

**Standard form.** Every pattern that has a standard form can be rewritten as all `N`, all `E`, all
`M`, then the corrections left on the outputs. Each rewriting rule moves a correction to the right,
past a later command (operators written right to left, all up to a global phase):

$$
E_{ij} X_i^{s} = X_i^{s} Z_j^{s} E_{ij}, \qquad E_{ij} Z_i^{t} = Z_i^{t} E_{ij}, \qquad
M_O\,X^{s'} Z^{t'} = M_O^{[s', t']} ,
$$

and a Clifford before a measurement changes what is measured: $M_O\,C = M_{C^\dagger O C}$, which is
again a plane measurement with the same outcome. A Clifford before an `E` passes it only when
$C Z C^\dagger = \pm Z$ (8 of the 24 Cliffords); for any other Clifford the pattern has no standard
form.

**Signal shifting.** In the $XY$ plane $Z$ anticommutes with the observable, so $Z^t$ before the
measurement only flips the outcome; in $YZ$ it is $X^s$ that does this; in $XZ$, $X^s Z^t$ measures
at $(-1)^{s+t}\alpha + s\pi$, so the flip is $X^s$ once $Z$ takes the $s$ domain too. Signal
shifting removes that domain and records it as a signal: the new outcome $m'_j$ equals the old one
plus the parity of the signal, and every later domain that holds $j$ is changed to match. The
measurements then depend on fewer outcomes, and the corrections on more.

## In qassian

- `qassian.mbqc.qubit_patterns`: the commands `N`, `E`, `M`, `X`, `Z`, `C` (frozen dataclasses; a
  domain is a `frozenset` of nodes) and `QubitPattern(commands, inputs)`. A pattern that cannot run is
  refused when it is built: a node prepared twice or used before its preparation, an operation on a
  measured node, or a domain that names a node not measured earlier.
- `pattern.measured` (in time order), `pattern.outputs` (in increasing order), `pattern.nodes`,
  `pattern.graph()` and `pattern.open_graph()`.
- `pattern.standardize()`: the standard form, with `Z`, then `X`, then `C` on the outputs. Two `E`
  commands on the same pair cancel, since $CZ^2 = I$.
- `pattern.shift_signals()` returns the new pattern and `{j: domain}`, the signal of each node whose
  outcome was relabelled.
- `to_program(pattern, inputs=())`: the qubit program that runs it. Node `j` becomes the qubit
  `n<j>` (nodes in increasing order) and its outcome the label `m<j>`. An `M` with domains becomes
  `qX(power=…)` and `qZ(power=…)`, whose powers are the sums of the domains' outcomes, then
  `qMeasure`. Input nodes start in $\lvert +\rangle$ unless an operation in `inputs` prepares them.
  The program runs on the `"statevector"` and `"density_matrix"` backends with every outcome
  policy: sampled, post-selected `{"m0": 1}`, or `"zero"`.
- An angle may hold [free parameters](qubit_circuits.md): `M(0, "XY", 2 * t)` with `t = ir.Parameter("t")`.
  `pattern.parameters` lists them, `pattern.bind(t=0.3)` replaces them; all the rewriting above keeps them.
- `pattern.to_json()` and `QubitPattern.from_json(text)` (schema `qassian.qubit-pattern/1`), and
  `str(pattern)`, graphix's notation in time order: `N1 E0,1 M0(XY, 0.3) X1{0}`.

## Examples

The wire on both branches: each has probability 1/2, and the corrected output is $H R_Z(-\theta)\psi$.

```python
from qassian import backends
from qassian.ir import op
from qassian.mbqc.qubit_patterns import E, M, N, QubitPattern, X, to_program
from qassian.qubit import StateVector, gates

theta = 0.4
wire = QubitPattern([N(1), E(0, 1), M(0, "XY", theta), X(1, {0})], inputs=[0])
assert wire.measured == (0,) and wire.outputs == (1,)

program = to_program(wire, [op("qZero", 0), op("qRY", 0, theta=0.7)])  # ψ = RY(0.7)|0⟩
psi = StateVector.zero(1).apply(gates.ry(0.7), [0])
expected = psi.apply(gates.rz(-theta), [0]).apply(gates.H, [0])  # J(θ) ψ
for m in (0, 1):
    result = backends.run(program, outcomes={"m0": m})
    assert abs(result.outcome("m0").density - 0.5) < 1e-12
    assert result.state.isclose(expected)
```

Three wires, each corrected at once, then the standard form and signal shifting. The standard form
moves the corrections into the domains of the next measurements; signal shifting removes the $t$
domain of $M_2$ ($XY$ plane) and adds node 0 to the domain of the last correction:

```python
from qassian.mbqc.qubit_patterns import E, M, N, QubitPattern, X

commands = []
for k, theta in enumerate((0.3, -1.1, 2.0)):
    commands += [N(k + 1), E(k, k + 1), M(k, "XY", theta), X(k + 1, {k})]
chain = QubitPattern(commands, inputs=[0])

std = chain.standardize()
assert std.is_standard
assert str(std) == "N1 N2 N3 E0,1 E1,2 E2,3 M0(XY, 0.3) M1(XY, -1.1)[s={0}] M2(XY, 2)[s={1}][t={0}] Z3{1} X3{2}"

shifted, signals = std.shift_signals()
assert signals == {2: frozenset({0})}  # old m2 = new m2 ⊕ m0
assert str(shifted) == "N1 N2 N3 E0,1 E1,2 E2,3 M0(XY, 0.3) M1(XY, -1.1)[s={0}] M2(XY, 2)[s={1}] Z3{1} X3{0,2}"
```

Determinism over every branch of the standard chain: the eight branches give the same state,
$J(2.0)J(-1.1)J(0.3)\lvert +\rangle$, each with probability 1/8.

```python
import itertools
import math

from qassian import backends
from qassian.mbqc.qubit_patterns import E, M, N, QubitPattern, X, to_program
from qassian.qubit import StateVector, gates

commands = []
for k, theta in enumerate((0.3, -1.1, 2.0)):
    commands += [N(k + 1), E(k, k + 1), M(k, "XY", theta), X(k + 1, {k})]
program = to_program(QubitPattern(commands, inputs=[0]).standardize())

expected = StateVector.plus(1)
for theta in (0.3, -1.1, 2.0):
    expected = expected.apply(gates.rz(-theta), [0]).apply(gates.H, [0])
for bits in itertools.product((0, 1), repeat=3):
    result = backends.run(program, "density_matrix", outcomes=dict(zip(("m0", "m1", "m2"), bits)))
    assert abs(result.log_density - 3 * math.log(0.5)) < 1e-12
    assert result.state.isclose(expected.density_matrix())
```

[The measurement calculus: a chain and a CNOT](../tutorials/notebooks/15_the_measurement_calculus_a_chain_and_a_cnot.ipynb)
writes the chain of [tutorial 14](../tutorials/notebooks/14_any_single_qubit_gate_on_a_cluster_chain.ipynb)
as a pattern, recovers its byproduct rule by standardisation and signal shifting, and checks the
CNOT pattern on every branch.

## Pitfalls

- **Inputs start in $\lvert +\rangle$**, as in graphix. Gates passed in `inputs` without a
  preparation act on $\lvert +\rangle$: start with `qZero` to act on $\lvert 0\rangle$.
- **An empty domain does nothing.** `X(j)` is $X^0 = I$; an unconditional Pauli is a Clifford,
  `C(j, 1)` for $X$.
- **Outputs are in increasing node order** in the output state. graphix lists them in the order the
  nodes were created unless it is told otherwise.
- **Standard form and signal shifting hold up to a global phase**, the same on every branch's
  output; signal shifting also **renames the outcomes**: compare a branch of the shifted pattern
  with the branch of the original whose outcomes are `m_j ⊕ parity(signals[j])`.
- **A Clifford that does not keep $Z$ before an `E`** (such as $H$) has no standard form:
  `standardize` raises `InputError` (graphix raises `NotImplementedError`).
- **Two `E` on the same pair cancel** in the standard form and the graph ($CZ^2 = I$). For CV
  patterns, edge weights add instead.
- **Angles are radians.** graphix writes them in units of $\pi$ and reduces them to $[0, 2)$ when a
  Clifford is absorbed; compare the observables, not the numbers.

Which corrections make a pattern deterministic is the subject of [qubit flows](qubit_flows.md);
[removing Pauli measurements](pauli_removal.md) makes a pattern smaller before it runs.

The comparisons with graphix (standard forms, signal shifting, output states on fixed branches)
are listed in `docs/design/equivalence.md`, "Q2".
