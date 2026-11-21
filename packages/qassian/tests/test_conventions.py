"""The conventions, implemented twice and compared.

``qassian.core.conventions`` writes each rule down; the oracle ``qassian.reference.fock_dense``
*measures* it in a truncated Fock space (gates as ``expm`` of their generators, moments as traces).
Three kinds of tests (as in qttlind):

* example tests    -- hand-checked values;
* comparison tests -- conventions vs oracle on random parameters (Hypothesis);
* property tests   -- invariants (symplecticity, round trips, inverses).

Tolerances. The oracle's only error is the Fock truncation, which the chosen cutoffs push below
1e-10 for the parameter ranges drawn here (|r| <= 0.6, |α| <= 1, ...); comparisons use
``atol = 1e-9``. Pure algebra (round trips, permutations) is compared to 1e-12 or exactly.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.linalg as sla
from hypothesis import given, settings
from hypothesis import strategies as st

from qassian.core import conventions as cv
from qassian.errors import InputError, ShapeError
from qassian.reference import fock_dense as fd

ORACLE_ATOL = 1e-9
HEAVY = settings(max_examples=12, deadline=None)  # each example is a matrix exponential
LIGHT = settings(max_examples=60, deadline=None)

angles = st.floats(-math.pi, math.pi)
small = st.floats(-0.6, 0.6)


def _random_unitary(rng: np.random.Generator, n: int) -> np.ndarray:
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


# ------------------------------------------------------------------------------- ordering and Ω
class TestOrdering:
    @pytest.mark.parametrize("M", [1, 2, 3])
    def test_omega_matches_the_commutators(self, M):
        """Ω in xxpp ordering equals the matrix of commutators [r_i, r_j]/i computed by the oracle from truncated
        operators."""
        assert np.allclose(cv.omega(M), fd.omega_from_commutators(M, 3), atol=1e-14, rtol=0)

    def test_omega_example(self):
        """For one mode Ω = [[0, 1], [−1, 0]]: the sign that fixes [x, p] = i."""
        assert np.array_equal(cv.omega(1), np.array([[0.0, 1.0], [-1.0, 0.0]]))

    def test_mode_indices(self):
        """Modes (2, 0) of three are the quadratures (x₂, x₀, p₂, p₀) = indices (2, 0, 5, 3)."""
        assert cv.mode_indices([2, 0], 3) == [2, 0, 5, 3]

    @pytest.mark.parametrize("modes", [[], [0, 0], [3], [-1]])
    def test_mode_indices_rejects(self, modes):
        """An empty list, a repeated mode and an index out of range raise InputError naming the valid range."""
        with pytest.raises(InputError, match=r"distinct integers in 0\.\.2"):
            cv.mode_indices(modes, 3)

    @pytest.mark.parametrize("M", [0, -1, 1.5, True, "2"])
    def test_number_of_modes_is_validated(self, M):
        """Zero, negative, non-integer, boolean and string numbers of modes raise InputError."""
        with pytest.raises(InputError, match="number of modes"):
            cv.omega(M)

    def test_xpxp_permutation_example(self):
        """The permutation from xxpp to xpxp, written out for two and three modes."""
        assert cv.xpxp_permutation(2) == [0, 2, 1, 3]
        assert cv.xpxp_permutation(3) == [0, 3, 1, 4, 2, 5]

    @LIGHT
    @given(M=st.integers(1, 6), seed=st.integers(0, 2**32 - 1))
    def test_xpxp_round_trip(self, M, seed):
        """Converting moments to xpxp ordering and back returns them unchanged, bit for bit."""
        rng = np.random.default_rng(seed)
        mu, V = rng.normal(size=2 * M), rng.normal(size=(2 * M, 2 * M))
        m2, V2 = cv.from_xpxp(*cv.to_xpxp(mu, V))
        assert np.array_equal(m2, mu) and np.array_equal(V2, V)

    def test_xpxp_puts_each_mode_together(self):
        """In xpxp ordering the mean reads (x₁, p₁, x₂, p₂)."""
        mu = np.array([1.0, 2.0, 10.0, 20.0])  # x1 x2 p1 p2
        assert np.array_equal(cv.to_xpxp(mu, np.eye(4))[0], [1.0, 10.0, 2.0, 20.0])

    @pytest.mark.parametrize(
        ("mean", "cov"), [(np.zeros(3), np.eye(3)), (np.zeros(2), np.eye(4)), (np.zeros(0), np.zeros((0, 0)))]
    )
    def test_moment_shapes_are_validated(self, mean, cov):
        """Odd dimensions, a mean and covariance of different sizes, and empty moments raise ShapeError."""
        with pytest.raises(ShapeError):
            cv.to_xpxp(mean, cov)

    @pytest.mark.parametrize("M", [1, 2])
    def test_complex_basis_maps_quadratures_to_ladder_operators(self, M):
        """W applied to the oracle's quadrature operators gives its a and a†, and W is unitary."""
        N = 4
        r = fd.quadratures(M, N)
        W = cv.complex_basis(M)
        a = fd.mode_operators(M, N)
        for i in range(M):
            assert np.allclose(sum(W[i, j] * r[j] for j in range(2 * M)), a[i], atol=1e-14, rtol=0)
            assert np.allclose(sum(W[M + i, j] * r[j] for j in range(2 * M)), a[i].conj().T, atol=1e-14, rtol=0)
        assert np.allclose(W.conj().T @ W, np.eye(2 * M), atol=1e-14, rtol=0)


# ------------------------------------------------------------------------------- vacuum and units
class TestUnits:
    def test_vacuum_moments(self):
        """The oracle's vacuum has zero mean and covariance I/2, and ħ = 2 × the vacuum variance."""
        mean, cov = fd.moments(fd.dm(fd.vacuum(2, 6)), 2, 6)
        assert np.allclose(mean, 0, atol=1e-14, rtol=0)
        assert np.allclose(cov, cv.VACUUM_VARIANCE * np.eye(4), atol=1e-14, rtol=0)
        assert cv.HBAR == 2 * cv.VACUUM_VARIANCE

    def test_hbar_two_vacuum_is_identity(self):
        """Converted to ħ = 2, the vacuum covariance I/2 becomes the identity."""
        _, V = cv.convert_hbar(np.zeros(2), np.eye(2) / 2, 1, 2)
        assert np.allclose(V, np.eye(2), rtol=0, atol=1e-12)

    @LIGHT
    @given(h1=st.floats(0.1, 4), h2=st.floats(0.1, 4), seed=st.integers(0, 2**32 - 1))
    def test_hbar_round_trip_and_scaling(self, h1, h2, seed):
        """Changing ħ multiplies covariances by the ratio and means by its square root; converting back restores the
        input."""
        rng = np.random.default_rng(seed)
        mu, V = rng.normal(size=4), rng.normal(size=(4, 4))
        m2, V2 = cv.convert_hbar(mu, V, h1, h2)
        assert np.allclose(V2, V * h2 / h1, rtol=1e-12)
        assert np.allclose(m2, mu * math.sqrt(h2 / h1), rtol=1e-12)
        m3, V3 = cv.convert_hbar(m2, V2, h2, h1)
        assert np.allclose(m3, mu, rtol=1e-12) and np.allclose(V3, V, rtol=1e-12)

    @pytest.mark.parametrize(("h1", "h2"), [(0, 1), (1, -2), (math.nan, 1)])
    def test_hbar_must_be_positive(self, h1, h2):
        """Zero, negative and NaN values of ħ raise InputError."""
        with pytest.raises(InputError):
            cv.convert_hbar(np.zeros(2), np.eye(2), h1, h2)

    def test_snu(self):
        """Shot-noise units: the vacuum variance 1/2 is 1 SNU, in both directions."""
        assert cv.to_snu(0.5) == 1.0 and cv.from_snu(1.0) == 0.5

    def test_db_examples(self):
        """Half the vacuum variance is −3.01 dB, r = 1 is 8.686 dB, and the constant is 20/ln 10."""
        assert cv.db_from_variance(0.25) == pytest.approx(-10 * math.log10(2), rel=1e-12)  # half the vacuum noise
        assert cv.db_from_r(1.0) == pytest.approx(8.6858896380650366, rel=1e-15)  # 20/ln 10
        assert pytest.approx(20 / math.log(10), rel=1e-12) == cv.DB_PER_NEPER

    @LIGHT
    @given(r=st.floats(-3, 3))
    def test_db_of_a_pure_squeezed_vacuum(self, r):
        """The squeezed variance e^{-2r}/2 is -db_from_r(r) dB below the vacuum."""
        assert cv.db_from_variance(math.exp(-2 * r) / 2) == pytest.approx(-cv.db_from_r(r), abs=1e-12)
        assert cv.r_from_db(cv.db_from_r(r)) == pytest.approx(r, abs=1e-14)
        assert cv.variance_from_db(cv.db_from_variance(math.exp(2 * r) / 2)) == pytest.approx(
            math.exp(2 * r) / 2, rel=1e-12
        )

    @pytest.mark.parametrize("v", [0.0, -1.0, math.nan])
    def test_db_needs_positive_variance(self, v):
        """Zero, negative and NaN variances raise InputError when converted to decibels."""
        with pytest.raises(InputError, match="> 0"):
            cv.db_from_variance(v)


# ------------------------------------------------------------------------------- gates: conventions vs oracle
def _check_gate(S, U, M, N, atol=ORACLE_ATOL):
    S_oracle, c = fd.heisenberg_map(U, M, N)
    assert np.allclose(S, S_oracle, atol=atol, rtol=0), np.abs(S - S_oracle).max()
    assert np.allclose(c, 0, atol=atol, rtol=0)
    assert cv.is_symplectic(S)


class TestGates:
    @HEAVY
    @given(theta=angles)
    def test_rotation(self, theta):
        """The rotation matrix equals the Heisenberg action of the oracle's unitary, measured on a
        truncated Fock space."""
        _check_gate(cv.rotation(theta), fd.rotation(theta, 1, 30), 1, 30)

    def test_rotation_turns_the_mean_counter_clockwise(self):
        """R(π/2) sends the mean (1, 0) to (0, 1): positive angles turn x towards p."""
        assert np.allclose(cv.rotation(math.pi / 2) @ [1.0, 0.0], [0.0, 1.0], rtol=0, atol=1e-12)

    @HEAVY
    @given(r=small, phi=angles)
    def test_squeezing(self, r, phi):
        """The squeezing matrix S(r, φ) equals the Heisenberg action of the oracle's unitary, measured on a truncated
        Fock space."""
        _check_gate(cv.squeezing(r, phi), fd.squeezing(r, phi, 1, 60), 1, 60)

    def test_squeezing_example(self):
        """S(r, 0) = diag(e^{−r}, e^{r}): positive r squeezes x."""
        assert np.allclose(cv.squeezing(0.5), np.diag([math.exp(-0.5), math.exp(0.5)]), rtol=0, atol=1e-12)

    @HEAVY
    @given(theta=angles, phi=angles)
    def test_beamsplitter(self, theta, phi):
        """The beam-splitter matrix BS(θ, φ) equals the Heisenberg action of the oracle's unitary, measured on a
        truncated Fock space."""
        _check_gate(cv.beamsplitter(theta, phi), fd.beamsplitter(theta, phi, 2, 8), 2, 8)

    def test_beamsplitter_transmissivity(self):
        """The transmissivity of BS(θ) is cos²θ."""
        S = cv.beamsplitter(0.3)
        assert S[0, 0] ** 2 == pytest.approx(math.cos(0.3) ** 2, rel=1e-12)

    @HEAVY
    @given(r=st.floats(-0.4, 0.4), phi=angles)
    def test_two_mode_squeezing(self, r, phi):
        """The two-mode squeezing matrix S2(r, φ) equals the Heisenberg action of the oracle's unitary, measured on a
        truncated Fock space."""
        _check_gate(cv.two_mode_squeezing(r, phi), fd.two_mode_squeezing(r, phi, 2, 16), 2, 16)

    @HEAVY
    @given(seed=st.integers(0, 2**32 - 1))
    def test_interferometer(self, seed):
        """The matrix of U = e^{iH} equals the Heisenberg action of exp(i a†Ha) built by the oracle, for a random
        Hermitian H."""
        rng = np.random.default_rng(seed)
        H = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        H = (H + H.conj().T) / 2
        a = fd.mode_operators(2, 8)
        gen = sum(H[j, k] * a[j].conj().T @ a[k] for j in range(2) for k in range(2))
        # U = exp(i a†Ha) gives U† a U = e^{iH} a
        _check_gate(cv.interferometer(sla.expm(1j * H)), sla.expm(1j * gen), 2, 8)

    @HEAVY
    @given(seed=st.integers(0, 2**32 - 1), M=st.integers(2, 3))
    def test_cz_graph(self, seed, M):
        """The CZ matrix of a random weighted graph on two or three modes equals the oracle's Heisenberg map of exp(i Σ
        A_jk x_j x_k / 2), with no displacement; 1e-7 bounds the oracle's error at these cutoffs (truncation and
        expm_multiply, measured up to 1.6e-8 over the Hypothesis examples)."""
        rng = np.random.default_rng(seed)
        A = rng.uniform(-0.5, 0.5, size=(M, M))
        A = (A + A.T) / 2
        # three modes need a large cutoff: U is applied to 1 + 2M vectors only (expm_multiply)
        N = 20 if M == 2 else 14
        S_oracle, c = fd.heisenberg_map_from_generator(fd.cz_generator(A, N), M, N)
        assert np.allclose(cv.cz(A), S_oracle, atol=1e-7, rtol=0), np.abs(cv.cz(A) - S_oracle).max()
        assert np.allclose(c, 0, atol=1e-8, rtol=0)

    def test_dense_and_generator_routes_agree(self):
        """The oracle's two ways to measure a Heisenberg map, from the dense unitary and from its generator, agree: a
        check of the oracle itself."""
        A = np.array([[0.1, 0.4], [0.4, -0.2]])
        S1, _ = fd.heisenberg_map(fd.cz(A, 16), 2, 16)
        S2, _ = fd.heisenberg_map_from_generator(fd.cz_generator(A, 16), 2, 16)
        assert np.allclose(S1, S2, atol=1e-8, rtol=0)

    def test_cz_two_modes_is_exp_i_g_xa_xb(self):
        """CZ(g) on two modes adds g x_b to p_a and g x_a to p_b, and equals exp(i g x_a x_b) in the oracle."""
        g = 0.7
        S = cv.cz([[0, g], [g, 0]])
        assert S[2, 1] == g and S[3, 0] == g  # p_a += g x_b, p_b += g x_a
        r = fd.quadratures(2, 20)
        _check_gate(S, sla.expm(1j * g * r[0] @ r[1]), 2, 20)

    @HEAVY
    @given(g=small)
    def test_cx(self, g):
        """The CX matrix equals the Heisenberg action of the oracle's unitary, measured on a truncated
        Fock space."""
        _check_gate(cv.cx(g), fd.cx(g, 2, 20), 2, 20)

    @HEAVY
    @given(s=small)
    def test_shear(self, s):
        """The shear (quadratic phase) matrix equals the Heisenberg action of the oracle's unitary, measured on a
        truncated Fock space."""
        _check_gate(cv.shear(s), fd.shear(s, 1, 60), 1, 60)

    def test_fourier_is_rotation_by_plus_pi_over_two(self):
        """The Fourier gate is R(+π/2): x goes to −p and p to x in the Heisenberg picture, as in the oracle."""
        F = cv.fourier()
        assert np.allclose(F, cv.rotation(math.pi / 2), atol=1e-15, rtol=0)
        _check_gate(F, fd.rotation(math.pi / 2, 1, 10), 1, 10)
        # Heisenberg picture: U† x U = −p (row 0 of S), U† p U = x
        assert np.array_equal(F[0], [0.0, -1.0]) and np.array_equal(F[1], [1.0, 0.0])

    @HEAVY
    @given(re=st.floats(-1, 1), im=st.floats(-1, 1))
    def test_displacement(self, re, im):
        """D(α) leaves the quadratures' linear part unchanged and shifts them by √2 (Re α, Im α), as measured on the
        oracle's displacement operator."""
        alpha = complex(re, im)
        S, c = fd.heisenberg_map(fd.displacement(alpha, 1, 40), 1, 40)
        assert np.allclose(S, np.eye(2), atol=ORACLE_ATOL, rtol=0)
        assert np.allclose(c, cv.displacement_vector(alpha), atol=ORACLE_ATOL, rtol=0)

    def test_displacement_of_several_modes(self):
        """The displacement vector of (1, 2i) is √2 (1, 0, 0, 2) in xxpp ordering."""
        assert np.allclose(cv.displacement_vector([1, 2j]), math.sqrt(2) * np.array([1, 0, 0, 2]), rtol=0, atol=1e-12)

    @HEAVY
    @given(s=st.floats(-1, 1), t=st.floats(-1, 1))
    def test_quadrature_shifts_match_the_oracle(self, s, t):
        """X(s) = exp(−i s p) and Z(t) = exp(i t x), built by the oracle from its quadrature operators, shift
        (x, p) by (s, t); D(alpha_from_shift(s, t)) has the same displacement vector."""
        N = 40
        x, p = fd.quadratures(1, N)
        S, c = fd.heisenberg_map(sla.expm(-1j * s * p) @ sla.expm(1j * t * x), 1, N)
        assert np.allclose(S, np.eye(2), atol=ORACLE_ATOL, rtol=0)
        assert np.allclose(c, [s, t], atol=ORACLE_ATOL, rtol=0)
        assert np.allclose(cv.displacement_vector(cv.alpha_from_shift(s, t)), [s, t], atol=1e-15, rtol=0)

    def test_shift_and_alpha_are_inverse(self):
        """shift_from_alpha inverts alpha_from_shift: α = (dx + i dp)/√2, and a heterodyne outcome α = 1 has
        quadratures (√2, 0)."""
        assert cv.alpha_from_shift(1.0, -2.0) == pytest.approx((1 - 2j) / math.sqrt(2), rel=1e-12)
        assert cv.shift_from_alpha(cv.alpha_from_shift(0.3, -0.7)) == pytest.approx((0.3, -0.7), rel=1e-12)
        assert cv.shift_from_alpha(1.0) == pytest.approx((math.sqrt(2), 0.0), rel=1e-12)

    @pytest.mark.parametrize(
        "call",
        [
            lambda: cv.alpha_from_shift(math.nan, 0.0),
            lambda: cv.alpha_from_shift(0.0, "1"),
            lambda: cv.shift_from_alpha(math.inf),
        ],
    )
    def test_shift_conversions_reject_non_finite(self, call):
        """Non-finite or non-numeric shifts and amplitudes raise InputError."""
        with pytest.raises(InputError):
            call()

    def test_heisenberg_map_rejects_non_gaussian_gates(self):
        """The oracle refuses to return a symplectic matrix for a Kerr gate and for a cubic phase gate: their action is
        not linear."""
        n = fd.mode_operators(1, 20)[0]
        kerr = sla.expm(0.3j * (n.conj().T @ n) @ (n.conj().T @ n))
        with pytest.raises(ValueError, match="not a real linear map"):
            fd.heisenberg_map(kerr, 1, 20)
        x = fd.quadratures(1, 30)[0]
        with pytest.raises(ValueError, match="not a real linear map"):  # cubic phase
            fd.heisenberg_map_from_generator(0.2j * x @ x @ x / 3, 1, 30)

    def test_a_too_small_cutoff_is_detected(self):
        """The oracle reports a cutoff too small for the squeezing instead of returning a wrong matrix."""
        with pytest.raises(ValueError, match="cutoff is too small"):
            fd.heisenberg_map(fd.squeezing(1.5, 0.0, 1, 6), 1, 6)

    def test_bogoliubov_rejects_bad_shapes(self):
        """Bogoliubov blocks of different sizes raise ShapeError."""
        with pytest.raises(ShapeError):
            cv.symplectic_from_bogoliubov(np.eye(2), np.eye(3))

    @pytest.mark.parametrize(
        "call",
        [
            lambda: cv.rotation(math.inf),
            lambda: cv.squeezing(math.nan),
            lambda: cv.beamsplitter(0.1, math.inf),
            lambda: cv.two_mode_squeezing("r"),
            lambda: cv.cx(math.nan),
            lambda: cv.shear(math.inf),
            lambda: cv.homodyne_vector(math.nan),
            lambda: cv.displacement_vector(complex(math.nan, 0)),
            lambda: cv.displacement_vector([[1, 2]]),
        ],
    )
    def test_parameters_must_be_finite(self, call):
        """Infinite, NaN, non-numeric and wrongly shaped gate parameters are refused by every gate constructor."""
        with pytest.raises((InputError, ValueError)):
            call()

    @pytest.mark.parametrize(
        ("A", "message"),
        [
            (np.array([[0, 1], [2, 0]]), "symmetric"),
            (np.array([[0, 1j], [1j, 0]]), "real weights"),
            (np.ones((2, 3)), "square"),
            (np.array([[math.inf]]), "finite"),
        ],
    )
    def test_cz_needs_real_symmetric_finite(self, A, message):
        """A non-symmetric, complex, non-square or infinite adjacency matrix raises InputError naming that problem."""
        with pytest.raises(InputError, match=message):
            cv.cz(A)

    def test_interferometer_needs_unitary(self):
        """A matrix that is not unitary raises InputError naming the requirement."""
        with pytest.raises(InputError, match="unitary"):
            cv.interferometer([[1, 1], [0, 1]])

    @LIGHT
    @given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 5))
    def test_interferometers_are_symplectic_and_orthogonal(self, seed, n):
        """The matrix of a random interferometer is symplectic and orthogonal: passive optics conserve
        photon number."""
        S = cv.interferometer(_random_unitary(np.random.default_rng(seed), n))
        assert cv.is_symplectic(S) and np.allclose(S @ S.T, np.eye(2 * n), atol=1e-12, rtol=0)

    @pytest.mark.parametrize("bad", [np.eye(3), np.ones((2, 2, 2)), np.zeros((0, 0)), 2 * np.eye(2)])
    def test_is_symplectic_negative_cases(self, bad):
        """Odd-sized, three-dimensional, empty and non-symplectic matrices are reported as not symplectic."""
        assert not cv.is_symplectic(bad)

    def test_embed(self):
        """Embedding a gate on chosen modes: the right entries are filled, the rest is the identity, the result is
        symplectic, and a size mismatch raises ShapeError."""
        S = cv.embed(cv.squeezing(0.3), [1], 3)
        assert S.shape == (6, 6) and S[1, 1] == pytest.approx(math.exp(-0.3), rel=1e-12) and S[0, 0] == 1
        assert cv.is_symplectic(cv.embed(cv.beamsplitter(0.4, 0.2), [2, 0], 3))
        with pytest.raises(ShapeError):
            cv.embed(np.eye(4), [0], 2)


# ------------------------------------------------------------------------------- states, measurements, channels
class TestSqueezedVacuum:
    @HEAVY
    @given(r=small, phi=angles)
    def test_covariance_and_squeezed_axis(self, r, phi):
        """The oracle's squeezed vacuum has covariance S Sᵀ/2, and the variance e^{−2r}/2 lies along the quadrature at
        angle φ/2."""
        N = 60
        _, V = fd.moments(fd.dm(fd.squeezing(r, phi, 1, N) @ fd.vacuum(1, N)), 1, N)
        S = cv.squeezing(r, phi)
        assert np.allclose(V, S @ S.T / 2, atol=ORACLE_ATOL, rtol=0)
        u = cv.homodyne_vector(phi / 2)
        assert u @ V @ u == pytest.approx(math.exp(-2 * r) / 2, abs=ORACLE_ATOL)


class TestHomodyne:
    @HEAVY
    @given(phi=angles, re=st.floats(-1, 1), im=st.floats(-1, 1))
    def test_density_of_x_phi(self, phi, re, im):
        """The oracle density of x_φ is Gaussian with mean u·μ and variance uᵀVu, u = homodyne_vector(φ); the truncation
        error at cutoff 60 is below 1e-10 (measured: 2.4e-7 at 40, 3.2e-9 at 50, 2.5e-11 at 60)."""
        N = 60
        state = fd.squeezing(0.3, 0.7, 1, N) @ fd.coherent([complex(re, im)], N)
        rho = fd.dm(state)
        mean, V = fd.moments(rho, 1, N)
        u = cv.homodyne_vector(phi)
        q = np.linspace(-4, 4, 9)
        mu, var = u @ mean, u @ V @ u
        expected = np.exp(-((q - mu) ** 2) / (2 * var)) / np.sqrt(2 * np.pi * var)
        assert np.allclose(fd.homodyne_density(rho, phi, q, N), expected, atol=1e-8, rtol=0)

    def test_x_phi_is_x_after_rotating_by_minus_phi(self):
        """In the oracle, the density of x_φ equals the density of x after rotating the state by −φ."""
        N, phi = 30, 0.9
        rho = fd.dm(fd.coherent([0.4 + 0.8j], N))
        R = fd.rotation(-phi, 1, N)
        q = np.linspace(-3, 3, 7)
        assert np.allclose(
            fd.homodyne_density(rho, phi, q, N), fd.homodyne_density(R @ rho @ R.conj().T, 0, q, N), rtol=0, atol=1e-12
        )

    def test_x_at_pi_over_two_is_p(self):
        """The homodyne quadrature at φ = π/2 is p."""
        assert np.allclose(cv.homodyne_vector(math.pi / 2), [0, 1], atol=1e-16, rtol=0)


class TestLoss:
    @HEAVY
    @given(eta=st.floats(0, 1))
    def test_pure_loss_matches_kraus(self, eta):
        """The (X, Y) pair of pure loss reproduces the moments of the oracle's Kraus map applied to a displaced squeezed
        state."""
        N = 40
        rho = fd.dm(fd.squeezing(0.4, 0.3, 1, N) @ fd.coherent([0.6 - 0.2j], N))
        mean, V = fd.moments(rho, 1, N)
        m2, V2 = fd.moments(fd.apply_kraus(rho, fd.loss_kraus(eta, N), 1, N), 1, N)
        X, Y = cv.loss_xy(eta)
        assert np.allclose(m2, X @ mean, atol=ORACLE_ATOL, rtol=0)
        assert np.allclose(V2, X @ V @ X.T + Y, atol=ORACLE_ATOL, rtol=0)

    def test_lindblad_loss_is_the_channel_with_eta_exp_minus_kappa_t(self):
        """In the oracle, integrating the Lindblad equation of loss for a time t equals the Kraus map
        with η = e^{−κt}."""
        N, kappa, t = 14, 0.8, 0.9
        rho = fd.dm(fd.coherent([0.7 + 0.3j], N))
        out = fd.lindblad_loss(rho, kappa, t, N)
        assert np.allclose(out, fd.apply_kraus(rho, fd.loss_kraus(math.exp(-kappa * t), N), 1, N), atol=1e-10, rtol=0)

    @pytest.mark.parametrize(("eta", "nbar"), [(0.7, 0.3), (0.2, 1.5), (1.0, 2.0)])
    def test_thermal_loss_is_a_beamsplitter_with_a_thermal_environment(self, eta, nbar):
        """Thermal loss equals a beam splitter with a thermal state on the other port, traced out in the oracle; 1e-6
        bounds the truncation (measured at n̄ = 1.5: 5.8e-6 at cutoff 30, 4.6e-8 at 40, 3.4e-10 at 50)."""
        N = 40
        sys = fd.dm(fd.coherent([0.5], N))
        p = (nbar / (1 + nbar)) ** np.arange(N) / (1 + nbar)
        env = np.diag(p / p.sum()).astype(complex)
        U = fd.beamsplitter(math.acos(math.sqrt(eta)), 0.0, 2, N)
        out = U @ np.kron(sys, env) @ U.conj().T
        reduced = np.einsum("ikjk->ij", out.reshape(N, N, N, N))
        mean, V = fd.moments(reduced, 1, N)
        X, Y = cv.loss_xy(eta, nbar)
        m0, V0 = fd.moments(sys, 1, N)
        assert np.allclose(mean, X @ m0, atol=1e-6, rtol=0)
        assert np.allclose(V, X @ V0 @ X.T + Y, atol=1e-6, rtol=0)

    @pytest.mark.parametrize(("eta", "nbar"), [(-0.1, 0), (1.1, 0), (0.5, -1), (math.nan, 0)])
    def test_rejects(self, eta, nbar):
        """A transmissivity outside [0, 1], a negative thermal occupation and NaN raise InputError."""
        with pytest.raises(InputError):
            cv.loss_xy(eta, nbar)


# ------------------------------------------------------------------------------- the oracle checks itself
class TestOracle:
    def test_coherent_ket_two_ways(self):
        """The oracle's coherent ket from its series equals its displacement operator applied to vacuum."""
        N = 30
        assert np.allclose(
            fd.coherent([0.5 - 0.3j], N), fd.displacement(0.5 - 0.3j, 1, N) @ fd.vacuum(1, N), atol=1e-10, rtol=0
        )

    def test_fock_ket(self):
        """The oracle's Fock ket |1, 2⟩ has one non-zero entry, with mode 0 most significant."""
        v = fd.fock([1, 2], 3)
        assert v[1 * 3 + 2] == 1 and np.count_nonzero(v) == 1

    def test_hermite_functions_are_orthonormal(self):
        """The oracle's Hermite functions are orthonormal on a fine grid."""
        q = np.linspace(-12, 12, 4001)
        psi = fd.hermite_functions(8, q)
        G = psi @ psi.T * (q[1] - q[0])
        assert np.allclose(G, np.eye(8), atol=1e-10, rtol=0)
        assert np.allclose(fd.hermite_functions(1, q), psi[:1], rtol=0, atol=1e-12)

    def test_wigner_of_vacuum_and_one_photon(self):
        """The oracle's Wigner function is 1/π at the origin for vacuum, −1/π for one photon, and
        e^{−x²}/π for vacuum."""
        N = 20
        assert fd.wigner(fd.dm(fd.vacuum(1, N)), 0, 0, N) == pytest.approx(1 / math.pi, rel=1e-12)
        assert fd.wigner(fd.dm(fd.fock([1], N)), 0, 0, N) == pytest.approx(-1 / math.pi, rel=1e-12)
        x = 0.7
        assert fd.wigner(fd.dm(fd.vacuum(1, N)), x, 0, N) == pytest.approx(math.exp(-(x**2)) / math.pi, abs=1e-10)
