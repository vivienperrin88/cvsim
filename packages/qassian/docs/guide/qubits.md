# Qubits

## The physics

A qubit is a two-level system with basis states $|0\rangle$ and $|1\rangle$. A pure state of $n$ qubits is
a vector of $2^n$ amplitudes; a mixed state is a $2^n \times 2^n$ density matrix $\rho$. The Pauli
matrices $X$, $Y$, $Z$ give the Bloch vector of one qubit, $\boldsymbol r = (\langle X\rangle,
\langle Y\rangle, \langle Z\rangle)$, and every pure state is a point of the unit sphere.

Measurement-based quantum computing on qubits measures each qubit in a **plane** of the Bloch
sphere. A measurement in plane $XY$, $YZ$ or $XZ$ at angle $\alpha$ measures the observable

$$
O = \cos\alpha\, A + \sin\alpha\, B, \qquad (A, B) = (X, Y),\ (Z, Y),\ (Z, X),
$$

and reports **0 for the eigenvalue $+1$** and 1 for $-1$. For a state of Bloch vector $\boldsymbol r$
measured along the unit vector $\boldsymbol n$ of $O$, outcome 0 has probability
$(1 + \boldsymbol r\cdot\boldsymbol n)/2$. The planes are those of graphix 0.4.1 (Danos, Kashefi and
Panangaden, and older graphix, put $\cos\alpha$ on $Y$ in the $YZ$ plane and on $X$ in the $XZ$ plane).

The **Clifford gates** map Paulis to signed Paulis under conjugation; on one qubit there are 24 of them,
up to a global phase. Patterns use them as corrections and to rewrite measurements.

Noise is a **channel** $\rho \to \sum_k K_k \rho K_k^\dagger$ with $\sum_k K_k^\dagger K_k = I$:
depolarising (each Pauli with probability $p/3$, the Bloch vector shrinks by $1 - 4p/3$), dephasing
($Z$ with probability $p$, $x$ and $y$ shrink by $1 - 2p$), amplitude damping ($|1\rangle \to |0\rangle$
with probability $\gamma$).

## In qassian

- `qassian.qubit.gates`: `X`, `Y`, `Z`, `H`, `S`, `SDG`, `CZ`, `CX`, `SWAP`, `CCX`, `rx`, `ry`, `rz`, `rzz`
  ($e^{-i\theta P/2}$), `observable(plane, angle)`, `plane_state(plane, angle)`,
  `measurement_basis(plane, angle)` (the states of outcomes 0 and 1).
- `qassian.qubit.clifford`: the 24 Cliffords in **graphix's order** (`CLIFFORDS[k]`, `NAMES[k]`, the word
  `WORDS[k]` that defines it), `MULTIPLY`, `INVERSE`, `PAULI_IMAGE` ($C P C^\dagger$), `index_of(matrix)`.
- `qassian.qubit.channels`: `depolarizing(p)`, `dephasing(p)`, `amplitude_damping(gamma)`,
  `check_kraus(operators)`.
- `qassian.qubit.StateVector` and `DensityMatrix`: `apply(gate, qubits)`, `apply_kraus` (density
  matrix), `project(qubit, state)` (probability and the other qubits), `insert`, `expectation`.
- **Programs**: the IR operations named `q…` (`qZero`, `qPlus`, `qPlanar`, `qX` … `qSWAP`, `qCCX`,
  `qClifford`, `qRX`/`qRY`/`qRZ`, `qRZZ`, the Paulis `qX`/`qY`/`qZ` with a `power` (the corrections $X^s$, $Z^t$:
  the Pauli when the power is odd), `qKraus`, `qDepolarizing`, `qDephasing`, `qAmplitudeDamping`,
  `qMeasure(plane, angle)`). A program holds qubit operations or mode operations, never both. Every
  qubit starts in $|0\rangle$; a measurement consumes its qubit.
- **Backends**: `"statevector"` (up to 20 qubits held at once, no channels), `"density_matrix"` (up to 10,
  with channels) and `"stabilizer"` (any number, Clifford programs only:
  [stabiliser states](stabilizer.md)). `backends.run` takes the first that can run the program, in this order.
  Feed-forward works as for modes: a measurement's label gives its bit, and rotation and measurement
  angles may depend on earlier bits.

Qubit 0 is the most significant bit of a state vector.

## Examples

One-bit teleportation: a state $\psi$ on qubit 0, $|+\rangle$ on qubit 1, a CZ, then an $X$ measurement of
qubit 0. Qubit 1 holds $X^m H\psi$, and the conditional Pauli $X^m$ (`qX(power=m)`) removes the $X^m$: the
output is $H\psi$ exactly, phase included.

```python
import numpy as np

from qassian import backends, ir
from qassian.ir import op, ref
from qassian.qubit import StateVector, gates

psi = StateVector.zero(1).apply(gates.ry(0.7), [0])
program = ir.Program(
    2,
    [
        op("qRY", 0, theta=0.7),
        op("qPlus", 1),
        op("qCZ", (0, 1)),
        op("qMeasure", 0, plane="XY", angle=0.0, label="m"),
        op("qX", 1, power=ref("m")),
    ],
)
for m in (0, 1):
    result = backends.run(program, outcomes={"m": m})
    assert result.backend == "statevector" and abs(result.outcome("m").density - 0.5) < 1e-12
    assert np.allclose(result.state.vector, psi.apply(gates.H, [0]).vector, rtol=0, atol=1e-12)  # H ψ
```

A noisy measurement: $|+\rangle$ dephased with $p = 0.1$ and measured along $X$ gives 0 with probability
$(1 + (1 - 2p))/2 = 0.9$; the channel sends the run to the density-matrix backend.

```python
from qassian import backends, ir
from qassian.ir import op

noisy = ir.Program(1, [op("qPlus", 0), op("qDephasing", 0, p=0.1), op("qMeasure", 0, label="x")])
result = backends.run(noisy, outcomes={"x": 0})
assert result.backend == "density_matrix" and abs(result.outcome("x").density - 0.9) < 1e-12
```

The Clifford table: $H$ is Clifford 6; $H S H$ is the Clifford of index `MULTIPLY[6][MULTIPLY[4][6]]`, and it
maps $Z$ to $-Y$.

```python
from qassian.qubit import clifford, gates

k = clifford.MULTIPLY[6][clifford.MULTIPLY[4][6]]
assert k == clifford.index_of(gates.H @ gates.S @ gates.H)
assert clifford.PAULI_IMAGE[k]["Z"] == (-1, "Y")
```

[Any single-qubit gate on a cluster chain](../tutorials/notebooks/14_any_single_qubit_gate_on_a_cluster_chain.ipynb)
builds a measurement-based gate on four qubits with feed-forward and noise.
The same computation written as commands N, E, M, X, Z, with its standard form and signal shifting,
is on the [qubit patterns](qubit_patterns.md) page.

## Pitfalls

- **Angles are radians.** graphix writes them in units of $\pi$: graphix's angle $0.25$ is qassian's
  $\pi/4$.
- **The orientation of the $YZ$ and $XZ$ planes** follows graphix 0.4.1; texts that put $\cos\alpha$ on
  $Y$ (in $YZ$) or on $X$ (in $XZ$) describe the state at another angle.
- **Global phases.** Clifford matrices are the products of their words, so they can differ from
  graphix's by a phase; `StateVector.isclose` compares up to a global phase.
- **graphix's `Clifford.measure(P)` is $C^\dagger P C$**, the image under the inverse; qassian's
  `PAULI_IMAGE` is $C P C^\dagger$.
- **Preparing a qubit again** traces it out on the density matrix; the two others refuse it when the
  qubit is entangled with the others (the result would not be pure).
- **Post-selection.** An outcome of probability zero (below $10^{-14}$) cannot be post-selected.

The comparisons with graphix (Clifford tables, plane states, state vectors after random gates,
channels) are listed in `docs/design/equivalence.md`, "Q1".
