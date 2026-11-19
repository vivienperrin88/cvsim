"""Gaussian states: construction, units, figures of merit."""

import math

import numpy as np

from qassian.core import conventions as cv
from qassian.gaussian import GaussianChannel, GaussianState

r = 0.5
state = GaussianState.squeezed(r)  # S(r, 0)|0>: x is squeezed

# hbar = 1: the vacuum variance is 1/2, so Var x = exp(-2r)/2
assert np.allclose(np.diag(state.cov), [math.exp(-2 * r) / 2, math.exp(2 * r) / 2], rtol=0, atol=1e-12)
assert math.isclose(cv.db_from_variance(state.cov[0, 0]), -cv.db_from_r(r))  # -4.34 dB
assert state.is_pure() and math.isclose(state.mean_photons()[0], math.sinh(r) ** 2)

# 20 % loss: the state is mixed, the squeezing is reduced, the product Vx Vp exceeds 1/4
lossy = GaussianChannel.loss(0.8).apply(state)
vx, vp = np.diag(lossy.cov)
assert math.isclose(2 * vx, 0.8 * math.exp(-2 * r) + 0.2)  # shot-noise units
assert math.isclose(lossy.purity(), 1 / (2 * math.sqrt(vx * vp)))
assert lossy.symplectic_eigenvalues()[0] > 0.5

# the same state for a library that uses hbar = 2 (The Walrus, MrMustard): V -> 2V
mean2, cov2 = lossy.to_hbar(2.0)
assert np.allclose(cov2, 2 * lossy.cov, rtol=0, atol=1e-12)

# two-mode squeezed vacuum: entanglement in bits, E_N = 2r / ln 2
epr = GaussianState.two_mode_squeezed(r)
assert math.isclose(epr.log_negativity([0]), 2 * r / math.log(2))
assert math.isclose(epr.reduce([0]).entropy(), epr.reduce([1]).entropy())
