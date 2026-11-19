"""Heralded single photons from a two-mode squeezed vacuum, with a lossy detector."""

import math

import numpy as np

from qassian.gaussian import GaussianState, photon

r, cutoff = 0.5, 25
lam2 = math.tanh(r) ** 2  # the pair amplitudes are (1 - lam2)^(1/2) lam^n
epr = GaussianState.two_mode_squeezed(r)

# photon-number distribution of both modes: only the diagonal n = m is populated
p = photon.pnr_distribution(epr, [0, 1], cutoff=6)
assert np.allclose(np.diag(p), (1 - lam2) * lam2 ** np.arange(6), rtol=0, atol=1e-12)
assert math.isclose(p[1, 2], 0.0, abs_tol=1e-14)

# ideal herald on one click of mode 1: mode 0 is exactly |1>
ideal = photon.herald(epr, modes=[1], pattern=[1], cutoff=cutoff)
assert math.isclose(ideal.probability, (1 - lam2) * lam2)
assert math.isclose(ideal.dm[1, 1].real, 1.0)

# detector efficiency eta: the herald also fires on higher pairs that lost photons
eta = 0.6
real = photon.herald(epr, modes=[1], pattern=[1], cutoff=cutoff, efficiency=eta)
assert math.isclose(real.probability, eta * lam2 * (1 - lam2) / (1 - (1 - eta) * lam2) ** 2)
assert math.isclose(real.dm[1, 1].real, (1 - (1 - eta) * lam2) ** 2)  # single-photon fidelity

# threshold (click) detectors: inclusion-exclusion over vacuum probabilities
assert math.isclose(photon.click_probability(epr, [0, 0]), 1 - lam2)
assert math.isclose(photon.click_probability(epr, [1, 1]), lam2)
