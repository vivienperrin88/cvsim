# Qubit circuits

## The physics

A *logical circuit* is a list of gates on numbered qubits. It says what to compute; a
[qubit pattern](qubit_patterns.md) is one way to do it, with a graph state and measurements. Two facts translate the
first into the second.

**Measuring a wire applies a gate.** A node measured at angle $\theta$ in the $XY$ plane hands its state to its neighbour
with $J(\theta) = H R_Z(-\theta)$ applied, up to a correction $X^m$. **An edge is a gate.** A CZ is an edge between the
nodes that hold the two qubits. Danos, Kashefi and Panangaden (Phys. Rev. A 72, 064301, 2005) show that $J$ and CZ
make every circuit:

$$H = J(0),\qquad R_Z(\alpha) = J(0)J(-\alpha),\qquad R_X(\alpha) = J(-\alpha)J(0),\qquad
\mathrm{CX} = H_b\,\mathrm{CZ}\,H_b,$$

$$R_{ZZ}(\theta) = e^{-i\theta Z\otimes Z/2} = \mathrm{CX}\,R_{Z,b}(\theta)\,\mathrm{CX}.$$

A Toffoli gate (CCX) is seven rotations by $\pm\pi/4$ and six CX; a SWAP only exchanges two names.

**Fewer nodes.** $J(a)J(0)J(b) = J(a+b)$ and $J(0)J(0) = I$ merge the successive rotations of a qubit, and $R_Z$ commutes
with CZ, so it waits behind it and may merge later.

**Back.** When a pattern has a [causal flow](qubit_flows.md), each node hands its state to one other node. These steps
draw one path per qubit, every other edge is a CZ, and the circuit is read off the graph (de Beaudrap, Phys. Rev. A 77,
022328, 2008).

**Free parameters.** An angle may be a name, or a constant plus a combination of names. Transpilation and the rewriting
of patterns only add angles, change their signs and shift them by $\pi/2$. So a circuit is transpiled once, and the
pattern is bound for every value.

## In qassian

- `qassian.mbqc.QubitCircuit(num_qubits, gates)`: gates made with `ir.op`, among `qX`, `qY`, `qZ`, `qH`, `qS`, `qSDG`,
  `qRX`, `qRY`, `qRZ`, `qClifford`, `qCZ`, `qCX`, `qSWAP`, `qRZZ`, `qCCX`. `circuit >> gate` adds one, `unitary()` gives the
  matrix, `to_program(inputs)` the gate-by-gate program on qubits `c0, c1, …`, `viz.draw(circuit)` the drawing.
- `ir.Parameter(name)` is a free angle; `2 * t - u / 2 + 0.3` is an `ir.Affine`. `parameters` lists the names and
  `bind(t=0.3)` or `bind({"t": 0.3})` replaces them, in a circuit, a pattern or a program.
- `qassian.mbqc.transpile_qubits(circuit)` returns `(pattern, outputs)`; `outputs[k]` is the node that holds qubit `k` at
  the end. Nodes `0 … n−1` are the inputs.
- `qassian.mbqc.circuit_of_flow(flow, measurements)` returns `(circuit, starts, ends)` for a causal flow.
- `qassian.mbqc.to_qasm3(circuit)` writes OpenQASM 3; free parameters become `input float[64]`.

## Examples

A circuit with a free angle, transpiled once and run at two values. Both sides start from the same prepared state.

```python
import numpy as np

from qassian import backends, ir
from qassian.ir import op
from qassian.mbqc import QubitCircuit, transpile_qubits
from qassian.mbqc.qubit_patterns import to_program

t = ir.Parameter("t")
circuit = QubitCircuit(2, [op("qH", 0), op("qCX", (0, 1)), op("qRZ", 1, theta=t), op("qRX", 0, theta=-t / 2)])
pattern, outputs = transpile_qubits(circuit)
assert pattern.parameters == {"t"} and len(pattern.measured) == 7 and outputs == (5, 8)

inputs = [op("qZero", 0), op("qPlanar", 1, plane="XZ", angle=0.4)]
rng = np.random.default_rng(1)
for value in (0.3, -1.2):
    out = backends.run(to_program(pattern.bind(t=value), inputs), "statevector", rng=rng).state
    assert out.isclose(backends.run(circuit.bind(t=value).to_program(inputs), "statevector").state)
```

The Pauli measurements are removed before the angle is known. The two inputs stay, and one node per rotation:

```python
from qassian.mbqc import remove_pauli_measurements

small = remove_pauli_measurements(pattern).pattern
assert small.measured == (0, 1, 4, 6) and small.parameters == {"t"}
out = backends.run(to_program(small.bind(t=0.3), inputs), "statevector", rng=rng).state
assert out.isclose(backends.run(circuit.bind(t=0.3).to_program(inputs), "statevector").state)
```

Back from the pattern to a circuit of $R_Z$, $H$ and CZ with the same matrix, up to a phase:

```python
from qassian.mbqc import circuit_of_flow, flow_of_pattern

back = circuit_of_flow(flow_of_pattern(pattern), pattern.measurements)
assert back.starts == (0, 1) and back.ends == outputs
U, W = circuit.bind(t=0.3).unitary(), back.circuit.bind(t=0.3).unitary()
assert abs(abs(np.trace(U.conj().T @ W)) / 4 - 1) < 1e-12
```

OpenQASM, with a new name for the parameter because `t` is a gate there:

```python
from qassian.mbqc import to_qasm3

text = to_qasm3(circuit.bind({"t": ir.Parameter("theta")}))
assert text.splitlines()[2:] == [
    "input float[64] theta;",
    "qubit[2] q;",
    "h q[0];",
    "cx q[0], q[1];",
    "rz(theta) q[1];",
    "rx(-0.5*theta) q[0];",
]
```

[One circuit, many angles](../tutorials/notebooks/18_one_circuit_many_angles.ipynb) uses all of this on a small
optimisation problem.

## Pitfalls

- **The initial states differ.** A program starts its qubits in $|0\rangle$, a pattern its inputs in $|+\rangle$. Give both
  the same `inputs`: qubit `k` of the circuit is input node `k` of the pattern, so the same list works.
- **The output order.** A pattern lists its output state in increasing node order. With a SWAP, or when the last gates are
  on other qubits, `outputs` is not increasing: reorder the axes with it.
- **The sign of $J$.** Here $J(\theta)$ is measured at $\theta$. Danos, Kashefi and Panangaden, and graphix, call it $J(-\theta)$.
- **Only a global phase is lost.** $T$ is `qRZ` with $\pi/4$, whose phase differs from $\mathrm{diag}(1, e^{i\pi/4})$.
- **A free angle is never a Pauli**, even if it is bound to $\pi/2$ later. Bind first to have such a measurement removed.
- **Merging is local.** A long alternation of $R_Z$ and $R_X$ on one qubit is not brought back to three rotations.
- **Only causal flows give a circuit.** A pattern with a generalised flow only (a node measured in $XZ$ or $YZ$, or corrected
  by several nodes) is refused.
- **`unitary()` is $2^n \times 2^n$.** Use it for checks on a few qubits.

graphix 0.4.1 transpiles the same gates with the same $J$ and CZ, without merging rotations: a CCX takes 30 ancillas there and
14 here. qiskit reads the exported OpenQASM text back to the same matrix. The comparison is in
`docs/design/equivalence.md`, "Q5".
