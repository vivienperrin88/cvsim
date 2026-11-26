"""Patterns: a wire written as commands, its standard form, its lowering and its fidelity to the ideal map."""

import math

from qassian import backends, ir
from qassian.mbqc import E, M, N, Pattern, X, gadgets, outcome, to_program

# the wire: node 0 is the input, node 1 is squeezed in p, measured node 0 drives the correction on node 1
w, alpha, beta = 1.3, 0.3, 0.2
wire = Pattern([N(1, 2.5), E(0, 1, w), M(0, alpha, beta), X(1, -outcome(0) / w)], inputs=[0])
assert wire == gadgets.wire(2.5, w, alpha, beta)
assert (wire.measured, wire.outputs) == ((0,), (1,))
assert str(wire) == "N1(r=2.5) E0,1(w=1.3) M0(alpha=0.3, beta=0.2) X1(-0.769231*m0)"

# two wires in a row: the standard form moves the first correction into the second measurement,
# alpha_1 -> alpha_1 + 2 beta_1 s with s = -m0/w, and leaves Z2(w s) = Z2(-m0) on the output
chain = gadgets.chain(2.5, [(alpha, beta), (0.0, 0.4)], w)
standard = chain.standardize()
assert not chain.is_standard and standard.is_standard
assert str(standard).endswith("M1(alpha=-0.615385*m0, beta=0.4) Z2(-m0) X2(-0.769231*m1)")

# lowering (no target): one mode per node, then any backend; the outcome is fixed here
inputs = [ir.op("Squeezed", 0, r=0.4, phi=0.6), ir.op("X", 0, s=0.5)]
program = to_program(wire, inputs)
assert [o.name for o in program.ops] == ["Squeezed", "X", "Squeezed", "CZ", "Z", "P", "Homodyne", "X"]
output = backends.run(program, outcomes={"m0": 0.37}).state
data = backends.run(ir.Program(["n0"], inputs)).state
fidelity = gadgets.fidelity_to_ideal(output, data, gadgets.wire_map(w, alpha, beta))
assert 1 - fidelity < math.exp(-4 * 2.5)  # one outcome: within e^{-4r} of the ideal map

# patterns are plain data
assert Pattern.from_json(standard.to_json()) == standard
