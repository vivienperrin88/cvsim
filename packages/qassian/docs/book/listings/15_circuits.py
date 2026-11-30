"""Circuits: a logical gate, its pattern, the exact map with its noise booked by ancilla, pre-contraction."""

import math

import numpy as np

from qassian import ir
from qassian.core import conventions as cv
from qassian.mbqc import Circuit, gadgets, pattern_map, precontract, transpile

# four wire steps make any single-mode gate: F P(s4) F P(s3) F P(s2) F P(s1)
S = cv.squeezing(0.4) @ cv.rotation(0.3)
T = np.eye(2)
for s in gadgets.shear_steps(S):
    T = cv.fourier() @ cv.shear(s) @ T
assert np.allclose(T, S, rtol=0, atol=1e-12)

# the wire's exact map: the ideal map, plus e^(-2r)/2 in p booked to its ancilla N1
r = 1.5
wire = pattern_map(gadgets.wire(r, 1.3))
assert np.allclose(wire.X, gadgets.wire_map(1.3)[0], rtol=0, atol=1e-12)
assert np.allclose(wire.Y, np.diag([0.0, math.exp(-2 * r) / 2]), rtol=0, atol=1e-12)
assert [share.component for share in wire.shares] == ["N1"]

# a squeezer and a beam splitter, transpiled: X is the gate at any r, the noise is exactly e^(-2r) times Y(0)
gate = Circuit(2, [ir.op("S", 0, r=0.4), ir.op("BS", (0, 1), theta=0.6, phi=0.2)])
pattern, outputs = transpile(gate, 2.0)
m = pattern_map(pattern)
rows = [m.outputs.index(n) for n in outputs]
rows += [2 + k for k in rows]
assert np.allclose(m.X[rows], gate.gaussian_map()[0], rtol=0, atol=1e-11)
m3 = pattern_map(transpile(gate, 3.0).pattern)
assert np.allclose(m3.Y, math.exp(-2) * m.Y, rtol=0, atol=1e-12)

# after signal shifting most ancillas can be measured before the input arrives
shifted, shifts = pattern.standardize().shift_signals()
pc = precontract(shifted)
assert len(pc.removed) + len(pc.resource_nodes) == len(pattern.nodes) - 2
