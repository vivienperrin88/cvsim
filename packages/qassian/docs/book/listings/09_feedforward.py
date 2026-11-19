"""Feed-forward: teleportation of a coherent state, with corrections that depend on the outcomes."""

import math

import numpy as np

from qassian import backends, ir
from qassian.gaussian import GaussianState

r, alpha = 0.6, 0.5 + 0.2j


def teleport(gain):
    return (
        ir.Program(["input", "alice", "bob"])
        >> ir.op("Coherent", 0, alpha=alpha)
        >> ir.op("S2", (1, 2), r=r)
        >> ir.op("BS", (0, 1), theta=math.pi / 4)
        >> ir.op("Homodyne", 1, phi=0.0, label="u")  # measures x: outcome u
        >> ir.op("Homodyne", 0, phi=math.pi / 2, label="v")  # measures p: outcome v
        >> ir.op("X", 2, s=gain * math.sqrt(2) * ir.ref("u"))  # x -> x + g sqrt(2) u
        >> ir.op("Z", 2, t=gain * math.sqrt(2) * ir.ref("v"))  # p -> p + g sqrt(2) v
    )


program = teleport(math.tanh(r))
assert program.labels == ("u", "v") and program.feedforward_is_affine
assert ir.Program.from_json(program.to_json()) == program  # schema qassian.ir/2

# gain tanh r: the output is |tanh(r) alpha> whatever the sampled outcomes
expected = GaussianState.coherent(math.tanh(r) * alpha)
rng = np.random.default_rng(9)
outcomes = set()
for _ in range(5):
    result = backends.run(program, rng=rng)
    assert result.state.isclose(expected, 1e-12)
    outcomes.add(result.outcome("u").value)
assert len(outcomes) == 5  # five different outcomes, one state

# unit gain: the output depends on the outcomes at finite squeezing
a = backends.run(teleport(1.0), rng=np.random.default_rng(1)).state
b = backends.run(teleport(1.0), rng=np.random.default_rng(2)).state
assert not np.allclose(a.mean, b.mean, rtol=0, atol=1e-12)
