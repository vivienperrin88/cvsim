"""Williamson, Bloch-Messiah and the preparation recipe of a random Gaussian state."""

import numpy as np

from qassian.core import conventions as cv
from qassian.core import linalg
from qassian.gaussian import GaussianState
from qassian.gaussian import symplectic as sy

rng = np.random.default_rng(7)
M = 3
S = sy.random_symplectic(rng, M, r_max=0.8)
nu = np.array([0.5, 0.7, 1.2])  # one pure and two thermal modes
state = GaussianState.from_symplectic(S, nu=nu)

# Williamson: V = S' diag(nu, nu) S'^T, nu ascending
w = linalg.williamson(state.cov)
assert np.allclose(w.nu, nu, rtol=0, atol=1e-12)
assert np.allclose(w.S @ np.diag(np.concatenate([w.nu, w.nu])) @ w.S.T, state.cov, rtol=0, atol=1e-12)
assert cv.is_symplectic(w.S)

# Bloch-Messiah of the symplectic factor: S' = O1 diag(exp(-r), exp(r)) O2, r descending
bm = linalg.bloch_messiah(w.S)
Z = np.diag(np.exp(np.concatenate([-bm.r, bm.r])))
assert np.allclose(bm.O1 @ Z @ bm.O2, w.S, rtol=0, atol=1e-12)
assert sy.is_passive(bm.O1) and sy.is_passive(bm.O2)
assert np.all(np.diff(bm.r) <= 0)

# the same two steps, packaged: thermal modes -> U2 -> squeezers -> U1 -> displacement
recipe = sy.preparation(state)
assert recipe.state().isclose(state, atol=1e-9)

# an interferometer as a rectangular mesh of N(N-1)/2 cells of depth N
mesh = sy.clements(recipe.U1)
assert len(mesh.cells) == M * (M - 1) // 2 and mesh.depth() == M
assert np.allclose(mesh.unitary(), recipe.U1, rtol=0, atol=1e-12)
