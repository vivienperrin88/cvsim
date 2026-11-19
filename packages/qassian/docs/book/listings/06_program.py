"""One program, three engines: qassian Gaussian, qttlind Gaussian, dense Fock."""

import math

import numpy as np

from qassian import backends, ir

theta = ir.Parameter("theta")
template = (
    ir.Program(["signal", "probe"])
    >> ir.op("Squeezed", 0, r=0.3)
    >> ir.op("Squeezed", 1, r=0.3, phi=math.pi)
    >> ir.op("BS", (0, 1), theta=theta)
    >> ir.op("Loss", 0, eta=0.9, component="fibre", noise_kind="loss")
    >> ir.op("Homodyne", 1, phi=0.0, outcome=0.2)  # post-selected outcome
)
assert template.parameters == {"theta"} and template.is_gaussian
program = template.bind(theta=math.pi / 4)
assert ir.Program.from_json(program.to_json()) == program  # programs are data

gauss = backends.run(program, "gaussian")
other = backends.run(program, "qttlind")  # an independent Gaussian engine
fock = backends.run(program, "fock", cutoff=30)  # no phase-space shortcut at all

assert gauss.modes == (0,)  # the probe was measured and consumed
assert other.state.isclose(gauss.state, atol=1e-11)
mean, cov = fock.state.moments()
assert np.allclose(mean, gauss.state.mean, atol=1e-8, rtol=0)
assert np.allclose(cov, gauss.state.cov, atol=1e-8, rtol=0)
assert math.isclose(fock.outcomes[0].density, gauss.outcomes[0].density, rel_tol=1e-8)

# a program that only prepares, applies gates and channels also returns its noise ledger
budget = backends.run(ir.Program(1) >> ir.op("Squeezed", 0, r=0.5) >> ir.op("Loss", 0, eta=0.8, component="fibre"))
assert [row.label for row in budget.ledger.budget()] == ["signal", "fibre"]
assert gauss.ledger is None  # dropped as soon as a program measures
