"""Homodyne on one half of an EPR pair conditions the other half."""

import math

import numpy as np

from qassian.gaussian import GaussianState, measure

r, q = 0.8, 0.3
epr = GaussianState.two_mode_squeezed(r)

# ideal homodyne of x on mode 1, outcome q imposed (post-selection)
res = measure.homodyne(epr, mode=1, phi=0.0, outcome=q)
rest = res.state  # mode 0, conditioned
assert math.isclose(rest.mean[0], -math.tanh(2 * r) * q)  # this S2 anticorrelates x
assert math.isclose(rest.cov[0, 0], 1 / (2 * math.cosh(2 * r)))  # squeezed below 1/2
assert rest.is_pure()
# the density of the outcome is that of the thermal marginal of mode 1
var = math.cosh(2 * r) / 2
assert math.isclose(res.density, math.exp(-(q**2) / (2 * var)) / math.sqrt(2 * math.pi * var))

# a real detector: efficiency 0.9 and 1 % electronic noise add (1 - eta + v_el) / (2 eta)
added = measure.homodyne_noise(efficiency=0.9, electronic=0.01)
assert math.isclose(added, (1 - 0.9 + 0.01) / (2 * 0.9))
noisy = measure.homodyne(epr, mode=1, efficiency=0.9, electronic=0.01, outcome=q).state
assert math.isclose(noisy.cov[0, 0], var - (math.sinh(2 * r) / 2) ** 2 / (var + added))
assert not noisy.is_pure()

# sampling needs an explicit generator; the same seed gives the same outcome
a = measure.homodyne(epr, mode=1, rng=np.random.default_rng(1)).outcome
b = measure.homodyne(epr, mode=1, rng=np.random.default_rng(1)).outcome
assert a == b
