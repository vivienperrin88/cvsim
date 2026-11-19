"""Execution: the registry, shots, outcomes chosen at run time, and a shaped local oscillator."""

import math

import numpy as np

from qassian import backends, ir

# two equally squeezed modes, measured in the shaped mode b = (a0 + a1)/sqrt(2)
r = 0.4
lo = [1 / math.sqrt(2), 1 / math.sqrt(2)]
program = (
    ir.Program(2)
    >> ir.op("Squeezed", 0, r=r)
    >> ir.op("Squeezed", 1, r=r)
    >> ir.op("HomodyneLO", (0, 1), lo=lo, label="b")
)

# the registry: the first backend able to run the program is chosen
assert backends.registered()[0] == "gaussian"
assert backends.select_backend(program).name == "gaussian[qassian]"

# 4000 shots: the measured variance is that of either mode, exp(-2r)/2, within 5 standard errors
shots = backends.run(program, rng=np.random.default_rng(10), shots=4000)
draws = shots.values("b")
var = math.exp(-2 * r) / 2
assert abs(draws.var(ddof=1) / var - 1) < 5 * math.sqrt(2 / (draws.size - 1))

# outcomes chosen at run time: the zero branch, and a post-selected value
zero = backends.run(program, outcomes="zero")
assert math.isclose(zero.outcome("b").density, 1 / math.sqrt(2 * math.pi * var))
fixed = backends.run(program, outcomes={"b": 0.3})
assert fixed.outcome("b").postselected and fixed.state is None  # both modes were absorbed
