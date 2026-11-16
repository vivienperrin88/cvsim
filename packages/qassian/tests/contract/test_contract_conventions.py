"""Contract: qassian's conventions are qttlind's, number for number (CONVENTIONS.md, decision D4)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from harness import EXACT, ROUNDOFF, assert_same, qttlind_module, random_unitary
from hypothesis import given, settings
from hypothesis import strategies as st

from qassian.core import conventions as cv

pytestmark = pytest.mark.qttlind

angles = st.floats(-math.pi, math.pi)
params = st.floats(-2.0, 2.0)
FAST = settings(max_examples=100, deadline=None)


@pytest.fixture(scope="module")
def ps():
    return qttlind_module("gaussian.phase_space")


@pytest.fixture(scope="module")
def ops():
    return qttlind_module("gaussian.ops")


@pytest.fixture(scope="module")
def states():
    return qttlind_module("gaussian.states")


@pytest.mark.parametrize("M", [1, 2, 5])
def test_omega(ps, M):
    """The symplectic form Ω in xxpp ordering is identical to qttlind's."""
    assert_same(cv.omega(M), ps.omega(M), 0.0, "Ω")


def test_mode_indices(ps):
    """The quadrature indices of a list of modes (xxpp) are the same as qttlind's."""
    assert cv.mode_indices([2, 0], 4) == ps.mode_indices([2, 0], 4)


@pytest.mark.parametrize("M", [1, 3])
def test_complex_basis(ps, M):
    """The matrix W from quadratures to (a, a†) equals qttlind's."""
    assert_same(cv.complex_basis(M), ps.complex_basis(M), EXACT, "W")


@FAST
@given(seed=st.integers(0, 2**32 - 1), M=st.integers(1, 4))
def test_bogoliubov_to_symplectic(seed, M):
    """The real symplectic matrix built from Bogoliubov blocks (A, B) equals qttlind's, on random
    complex blocks."""
    ps = qttlind_module("gaussian.phase_space")
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M))
    B = rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M))
    assert_same(cv.symplectic_from_bogoliubov(A, B), ps.symplectic_from_bogoliubov(A, B), EXACT, "S(A, B)")


@FAST
@given(theta=angles)
def test_rotation(theta):
    """Phase-rotation matrix: same sign convention as qttlind for any angle."""
    ops = qttlind_module("gaussian.ops")
    assert_same(cv.rotation(theta), ops.rotation_matrix(theta), EXACT, "R")


@FAST
@given(r=params, phi=angles)
def test_squeezing(r, phi):
    """Single-mode squeezing matrix S(r, φ): same sign and phase convention as qttlind; tolerance
    scaled by cosh r."""
    ops = qttlind_module("gaussian.ops")
    assert_same(cv.squeezing(r, phi), ops.squeezing_matrix(r, phi), EXACT * math.cosh(r), "S")


@FAST
@given(theta=angles, phi=angles)
def test_beamsplitter(theta, phi):
    """Beam-splitter matrix BS(θ, φ): same convention as qttlind."""
    ops = qttlind_module("gaussian.ops")
    assert_same(cv.beamsplitter(theta, phi), ops.beamsplitter_matrix(theta, phi), EXACT, "BS")


@FAST
@given(r=params, phi=angles)
def test_two_mode_squeezing(r, phi):
    """Two-mode squeezing matrix S2(r, φ): same convention as qttlind; tolerance scaled by cosh r."""
    ops = qttlind_module("gaussian.ops")
    assert_same(cv.two_mode_squeezing(r, phi), ops.two_mode_squeezing_matrix(r, phi), EXACT * math.cosh(r), "S2")


@FAST
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 6))
def test_interferometer(seed, n):
    """Symplectic matrix of a random unitary interferometer: same embedding of U as qttlind."""
    ops = qttlind_module("gaussian.ops")
    U = random_unitary(np.random.default_rng(seed), n)
    assert_same(cv.interferometer(U), ops.interferometer_matrix(U), EXACT, "interferometer")


def test_fourier_is_the_inverse_of_qttlind_F(ops):
    """qassian: F = R(π/2) (MBQC literature); qttlind: F = R(−π/2) (unitary DFT of wavefunctions)."""
    assert_same(cv.fourier(), ops.rotation_matrix(math.pi / 2), EXACT, "F")
    assert_same(cv.fourier() @ ops.rotation_matrix(-math.pi / 2), np.eye(2), EXACT, "F · F_qttlind")


@FAST
@given(re=params, im=params)
def test_displacement(re, im):
    """The mean vector of D(α) on vacuum is √2 (Re α, Im α), as in qttlind."""
    ops = qttlind_module("gaussian.ops")
    states = qttlind_module("gaussian.states")
    out = ops.displace(states.GaussianState.vacuum(1), complex(re, im))
    assert_same(cv.displacement_vector(complex(re, im)), out.mean, EXACT, "D(α) mean")


@FAST
@given(r=params, phi=angles)
def test_squeezed_vacuum_covariance(r, phi):
    """S Sᵀ/2 from the squeezing matrix equals the covariance of qttlind's squeezed vacuum."""
    states = qttlind_module("gaussian.states")
    S = cv.squeezing(r, phi)
    assert_same(
        S @ S.T * cv.VACUUM_VARIANCE,
        states.GaussianState.squeezed_vacuum(r, phi).cov,
        ROUNDOFF * math.exp(2 * abs(r)),
        "V",
    )


@FAST
@given(eta=st.floats(0, 1), nbar=st.floats(0, 5), seed=st.integers(0, 2**32 - 1))
def test_loss_channel(eta, nbar, seed):
    """The (X, Y) pair of thermal loss gives the same output moments as qttlind's loss on a displaced
    squeezed state."""
    ops = qttlind_module("gaussian.ops")
    states = qttlind_module("gaussian.states")
    rng = np.random.default_rng(seed)
    st0 = ops.squeeze(states.GaussianState.coherent(complex(*rng.normal(size=2))), 0.5, 0.3)
    X, Y = cv.loss_xy(eta, nbar)
    out = ops.loss(st0, eta, 0, nbar)
    assert_same(X @ st0.mean, out.mean, ROUNDOFF, "loss mean")
    assert_same(X @ st0.cov @ X.T + Y, out.cov, ROUNDOFF * (1 + nbar), "loss cov")


@FAST
@given(phi=angles, q=st.floats(-3, 3))
def test_homodyne_angle(phi, q):
    """The homodyne quadrature x cos φ + p sin φ: the Gaussian density built from homodyne_vector equals qttlind's
    homodyne density."""
    measure = qttlind_module("gaussian.measure")
    states = qttlind_module("gaussian.states")
    st0 = states.GaussianState(np.array([0.4, -0.9]), np.array([[0.8, 0.3], [0.3, 0.6]]))
    u = cv.homodyne_vector(phi)
    mu, var = u @ st0.mean, u @ st0.cov @ u
    expected = math.exp(-((q - mu) ** 2) / (2 * var)) / math.sqrt(2 * math.pi * var)
    assert_same(expected, measure.homodyne_density(st0, q, 0, phi), ROUNDOFF, "homodyne density")


def test_db_per_neper():
    """The conversion from squeezing parameter r to decibels equals qttlind's."""
    hardware = qttlind_module("circuits.hardware")
    for r in (0.1, 1.0, 2.3):
        assert_same(cv.db_from_r(r), hardware.squeezing_db(r), EXACT, "dB")


def test_vacuum_variance():
    """The vacuum covariance is I/2 in both libraries (ħ = 1)."""
    states = qttlind_module("gaussian.states")
    assert_same(cv.VACUUM_VARIANCE * np.eye(4), states.GaussianState.vacuum(2).cov, 0.0, "vacuum")


@FAST
@given(seed=st.integers(0, 2**32 - 1), M=st.integers(1, 5))
def test_symplectic_eigenvalues(seed, M):
    """core.linalg against qttlind.gaussian.phase_space (both via i V^{1/2} Ω V^{1/2}, written independently)."""
    ps = qttlind_module("gaussian.phase_space")
    from qassian.core import linalg

    rng = np.random.default_rng(seed)
    H = rng.normal(size=(2 * M, 2 * M))
    S = linalg.expm(cv.omega(M) @ (H + H.T) / 4).real
    nu = rng.uniform(0.5, 3.0, M)
    V = S @ np.diag(np.concatenate([nu, nu])) @ S.T
    c = np.abs(S).max() ** 2
    assert_same(linalg.symplectic_eigenvalues(V), ps.symplectic_eigenvalues(V), 1e-10 * c, "ν")
    assert_same(np.sort(nu), linalg.symplectic_eigenvalues(V), 1e-10 * c, "ν vs construction")
