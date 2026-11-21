"""qassian.mbqc (S14): graphs, graph states, nullifiers, graph rules and witnesses.

Independent references:

* **Fock oracle** (``qassian.reference.fock_dense``): graph states built as state vectors from the
  generators of squeezing and CZ; it settles the sign of the complex nullifier ``p − Zq`` and checks
  the covariance formula of a Gaussian graph. Cutoff 40 per mode at ``r = 0.3`` and weight 0.8: the
  residual of ``(p − Zq)ψ`` is 9e-11 (measured; 2e-7 at cutoff 30), so the tolerances are 1e-8 on
  the nullifier and 1e-8 on the moments.
* **States built gate by gate** with ``qassian.gaussian`` (squeezers, CZ, interferometer), and the
  conditional states of ``measure.homodyne`` (Gaussian conditioning, a different algorithm from the
  graph rules).
* **Closed forms** of Menicucci, Flammia and van Loock, Phys. Rev. A 83, 042335 (2011) [MFvL]:
  equations (2.29), (2.32)–(2.34), (2.41), (3.9)–(3.23), (4.9), (4.10), (4.17), (4.20)–(4.29),
  (4.41), (C15)–(C17); each reproduced here in qassian's conventions, with the paper's own phase
  convention where a test says so. The ideal limit ``r → ∞`` is checked through its rate ``e^{−2r}``.
* **Separability bound** of van Loock and Furusawa, Phys. Rev. A 67, 052315 (2003), Eqs. (18)–(21),
  converted from their ``[q, p] = i/2`` to qassian's ``[q, p] = i``; random product states never
  violate it, and every violation found is confirmed by a positive log-negativity.

Tolerances: closed forms and conditioning are short chains of floating-point operations on
matrices of norm up to ``e^{2r}``: 1e-12 relative to that scale.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from qassian.core import conventions as cv
from qassian.core import linalg as la
from qassian.errors import InputError, PhysicalityError, ShapeError
from qassian.gaussian import GaussianState, measure, ops
from qassian.gaussian import symplectic as sy
from qassian.mbqc import Graph, graph_rules, graph_states, graphs, witnesses
from qassian.reference import fock_dense as fd

SETTINGS = settings(max_examples=40, deadline=None)
TOL = 1e-12
TOL_FOCK = 1e-8


def close(a, b, scale: float = 1.0) -> bool:
    return bool(np.allclose(a, b, rtol=0, atol=TOL * max(1.0, scale)))


def random_pure_state(seed: int, M: int, r_max: float = 1.0) -> GaussianState:
    rng = np.random.default_rng(seed)
    return GaussianState.from_symplectic(sy.random_symplectic(rng, M, r_max))


def random_rotation(rng: np.random.Generator, n: int) -> np.ndarray:
    X = rng.normal(size=(n, n))
    return np.asarray(la.expm(X - X.T))


# ------------------------------------------------------------------------------- graphs
class TestGraphs:
    def test_generators_have_the_expected_edges(self):
        """Line, ring, star, complete and grid graphs have exactly the edges written by hand, with the given weight."""
        assert graphs.line(4, 0.5).edges == ((0, 1, 0.5), (1, 2, 0.5), (2, 3, 0.5))
        assert graphs.ring(4).edges == ((0, 1, 1.0), (0, 3, 1.0), (1, 2, 1.0), (2, 3, 1.0))
        assert graphs.star(4).edges == ((0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0))
        assert len(graphs.complete(5).edges) == 10
        assert graphs.grid(2, 3).edges == (
            (0, 1, 1.0), (0, 3, 1.0), (1, 2, 1.0), (1, 4, 1.0), (2, 5, 1.0), (3, 4, 1.0), (4, 5, 1.0),
        )  # fmt: skip
        assert graphs.grid(2, 3).neighbours(4) == (1, 3, 5)
        assert graphs.line(1).num_nodes == 1 and graphs.line(1).edges == ()

    def test_from_edges_with_weights_loops_and_complex_values(self):
        """Pairs get weight 1, triples their weight, a loop sets the diagonal, and a complex weight makes a Gaussian
        graph; the adjacency matrix is read-only and the graph compares by value."""
        g = Graph.from_edges(3, [(0, 1), (1, 2, -0.7), (2, 2, 0.3)])
        assert np.array_equal(g.adjacency, [[0, 1, 0], [1, 0, -0.7], [0, -0.7, 0.3]])
        assert g.is_real and g.neighbours(2) == (1,)
        assert g == Graph(g.adjacency) and g != graphs.line(3) and g != "graph"
        assert not g.adjacency.flags.writeable
        z = Graph.from_edges(2, [(0, 1, 1.0), (0, 0, 0.1j), (1, 1, 0.1j)])
        assert not z.is_real and z.edges == ((0, 1, 1 + 0j),)
        assert "complex" in repr(z) and "2 nodes" in repr(z)
        assert Graph(np.array([[0, 1 + 0j], [1, 0]])).is_real  # zero imaginary parts stay real

    @pytest.mark.parametrize(
        ("call", "error", "message"),
        [
            (lambda: Graph(np.ones((2, 3))), ShapeError, "square"),
            (lambda: Graph(np.zeros((0, 0))), ShapeError, "non-empty"),
            (lambda: Graph([[0, 1], [2, 0]]), InputError, "symmetric"),
            (lambda: Graph([[0, math.nan], [math.nan, 0]]), InputError, "finite"),
            (lambda: Graph([["a", "b"], ["b", "a"]]), InputError, "numbers"),
            (lambda: Graph.from_edges(2, [(0, 2)]), InputError, "outside"),
            (lambda: Graph.from_edges(2, [(0,)]), InputError, "edge is"),
            (lambda: Graph.from_edges(0, []), InputError, "num_nodes"),
            (lambda: graphs.ring(2), InputError, "num_nodes"),
            (lambda: graphs.grid(1, 1), InputError, "two nodes"),
            (lambda: graphs.line(3, math.inf), InputError, "weight"),
            (lambda: graphs.line(3).neighbours(3), InputError, "node"),
        ],
    )
    def test_invalid(self, call, error, message):
        """Malformed matrices, edges out of range, too-small generators, infinite weights and unknown nodes raise an
        InputError that names the problem."""
        with pytest.raises(error, match=message):
            call()


# ------------------------------------------------------------------------------- Gaussian graph Z
class TestGaussianGraph:
    @SETTINGS
    @given(seed=st.integers(0, 2**32 - 1), M=st.integers(1, 4))
    def test_round_trip_on_random_pure_states(self, seed, M):
        """For random pure states, Z = <qq>^-1 <qp> is symmetric with Im Z > 0, and the covariance rebuilt from Z by
        MFvL Eq. (2.19) equals the state's (Theorems A.1-A.2 of MFvL)."""
        s = random_pure_state(seed, M)
        Z = graph_states.gaussian_graph(s).adjacency.astype(complex)
        assert np.all(la.eigvalsh(Z.imag) > 0)
        assert close(graph_states.covariance(Z), s.cov, float(np.abs(s.cov).max()) ** 2)

    def test_simple_states(self):
        """The vacuum is iI, a mode squeezed in p by r is i e^{-2r}, one squeezed in q is i e^{2r}, and graph_state
        returns the zero-mean state of a graph."""
        assert close(graph_states.gaussian_graph(GaussianState.vacuum(2)).adjacency, 1j * np.eye(2))
        assert close(graph_states.gaussian_graph(GaussianState.squeezed(0.5, math.pi)).adjacency, [[1j * math.exp(-1)]])
        assert close(graph_states.gaussian_graph(GaussianState.squeezed(0.5)).adjacency, [[1j * math.e]], 10)
        s = graph_states.graph_state([[1j]])
        assert s.isclose(GaussianState.vacuum(1), atol=TOL)

    def test_nullifier_sign_and_moments_from_the_fock_oracle(self):
        """In a truncated Fock space, the canonical two-node cluster state satisfies (p - Zq)psi = 0 with Z = A + i
        e^{-2r} I, and not the conjugate relation; its moments equal the covariance of Z by Eq. (2.19)."""
        N, r, g = 40, 0.3, 0.8
        psi = fd.vacuum(2, N)
        for mode in range(2):
            psi = fd.squeezing(r, math.pi, 2, N, mode) @ psi
        A = np.array([[0.0, g], [g, 0.0]])
        psi = fd.cz(A, N) @ psi
        q1, q2, p1, p2 = fd.quadratures(2, N)
        Z = graph_states.canonical_graph(A, r).adjacency
        for j, p in enumerate((p1, p2)):
            good = p @ psi - Z[j, 0] * (q1 @ psi) - Z[j, 1] * (q2 @ psi)
            bad = p @ psi - np.conj(Z[j, 0]) * (q1 @ psi) - np.conj(Z[j, 1]) * (q2 @ psi)
            assert np.linalg.norm(good) < TOL_FOCK and np.linalg.norm(bad) > 0.5
        mean, cov = fd.moments(fd.dm(psi), 2, N)
        assert np.allclose(cov, graph_states.covariance(Z), rtol=0, atol=TOL_FOCK)
        assert np.allclose(mean, 0, rtol=0, atol=TOL_FOCK)

    def test_mixed_states_and_unphysical_graphs_are_refused(self):
        """A mixed state has no graph and a graph whose imaginary part is not positive definite (an ideal cluster
        state) has no state: both raise PhysicalityError."""
        with pytest.raises(PhysicalityError, match="pure"):
            graph_states.gaussian_graph(GaussianState.thermal(0.2))
        with pytest.raises(PhysicalityError, match="positive definite"):
            graph_states.covariance(graphs.line(2))
        with pytest.raises(PhysicalityError, match="positive definite"):
            graph_states.covariance([[1j, 1], [1, -1j]])


# ------------------------------------------------------------------------------- canonical cluster states
class TestCanonical:
    @pytest.mark.parametrize("r", [0.3, [0.2, 0.5, 0.9, 1.4]])
    def test_gate_by_gate_equals_the_graph(self, r):
        """Squeezers then CZ, built gate by gate, give the covariance of Z = A + i diag(e^{-2 r_j}) (MFvL Eq. 2.29),
        and the nullifiers p - Aq are uncorrelated with variances e^{-2 r_j}/2."""
        A = graphs.line(4)
        s = graph_states.canonical_graph_state(A, r)
        Z = graph_states.canonical_graph(A, r)
        assert close(s.cov, graph_states.covariance(Z), 10)
        assert close(graph_states.nullifier_covariance(s, A), np.diag(np.exp(-2 * np.broadcast_to(r, 4))) / 2)

    @SETTINGS
    @given(seed=st.integers(0, 2**32 - 1), M=st.integers(1, 4))
    def test_nullifiers_of_the_real_part_have_covariance_im_z_over_two(self, seed, M):
        """For any pure state, the nullifiers p - Re(Z) q have covariance Im(Z)/2 (MFvL Eq. 2.41), so the approximation
        error (1/2) tr Im Z is their total variance (Eq. 2.42)."""
        s = random_pure_state(seed, M)
        Z = graph_states.gaussian_graph(s).adjacency.astype(complex)
        C = graph_states.nullifier_covariance(s, Z.real)
        assert close(C, Z.imag / 2, float(np.abs(s.cov).max()) ** 2)
        assert math.isclose(graph_states.approximation_error(Z), float(np.trace(C)), rel_tol=1e-12, abs_tol=1e-14)

    def test_ideal_limit(self):
        """As r grows, Z tends to the real graph and the approximation error is N e^{-2r}/2 exactly."""
        A = graphs.grid(2, 2)
        for r in (1.0, 3.0, 6.0):
            Z = graph_states.canonical_graph(A, r)
            assert math.isclose(graph_states.approximation_error(Z), 4 * math.exp(-2 * r) / 2, rel_tol=1e-14, abs_tol=0)
            assert np.allclose(Z.adjacency.real, A.adjacency, rtol=0, atol=0)

    @pytest.mark.parametrize(
        ("call", "error", "message"),
        [
            (lambda: graph_states.canonical_graph_state([[0, 1j], [1j, 0]], 0.5), InputError, "real weights"),
            (lambda: graph_states.canonical_graph(graphs.line(3), [0.1, 0.2]), ShapeError, "one per node"),
            (lambda: graph_states.canonical_graph(graphs.line(3), math.inf), InputError, "finite"),
            (lambda: graph_states.nullifier_covariance(GaussianState.vacuum(2), graphs.line(3)), ShapeError, "modes"),
        ],
    )
    def test_invalid(self, call, error, message):
        """A complex graph, a squeezing list of the wrong length or infinite, and a state of the wrong size raise
        errors naming the problem."""
        with pytest.raises(error, match=message):
            call()


# ------------------------------------------------------------------------------- squeezers and one interferometer
class TestInterferometer:
    def test_interferometer_matrix(self, rng):
        """L = exp(i arctan A) O is unitary and equals (I + iA)(I + A^2)^{-1/2} O computed with a matrix square root."""
        A = graphs.grid(2, 3).adjacency
        O = random_rotation(rng, 6)
        L = graph_states.cluster_interferometer(A, O)
        ref = (np.eye(6) + 1j * A) @ la.inv(la.sqrtm_psd(np.eye(6) + A @ A)) @ O
        assert close(L, ref) and close(L.conj().T @ L, np.eye(6))

    def test_state_is_independent_of_o_and_has_the_closed_form_graph(self, rng):
        """Equal p-squeezers and the interferometer give Z = (A + i eps)(I - i eps A)^{-1} for every orthogonal O, and
        use exactly the squeezing they were given (Bloch-Messiah spectrum all equal to r)."""
        A, r = graphs.ring(4), 1.0
        Z = graph_states.interferometer_graph(A, r).adjacency
        for O in (None, random_rotation(rng, 4), random_rotation(rng, 4)):
            s = graph_states.interferometer_graph_state(A, r, O)
            assert close(graph_states.gaussian_graph(s).adjacency, Z, 10)
            ev = la.eigvalsh(2 * s.cov)
            assert np.allclose(np.sort(ev), np.repeat([math.exp(-2 * r), math.exp(2 * r)], 4), rtol=0, atol=1e-12)

    def test_squeezers_and_interferometer_equal_squeezers_and_cz(self):
        """Both preparations tend to the same ideal graph A, each with an error linear in e^{-2r}; and the canonical
        state is exactly squeezers and an interferometer, those of the Bloch-Messiah decomposition of its symplectic
        matrix, whose squeezing exceeds r (the CZ gates contain squeezing)."""
        A = graphs.ring(4).adjacency
        for r in (2.0, 4.0, 6.0):
            eps = math.exp(-2 * r)
            for Z in (graph_states.interferometer_graph(A, r), graph_states.canonical_graph(A, r)):
                assert np.abs(Z.adjacency - A).max() < 6 * eps
        S = cv.cz(A)
        for k in range(4):
            S = S @ sy.embed(cv.squeezing(1.0, math.pi), [k], 4)
        bm = la.bloch_messiah(S)
        state = GaussianState.from_symplectic(bm.O1 @ np.diag(np.concatenate([np.exp(-bm.r), np.exp(bm.r)])))
        assert state.isclose(graph_states.canonical_graph_state(A, 1.0), atol=1e-11)
        assert bm.r.max() > 1.0 + 0.5

    def test_invalid_rotation(self):
        """A matrix that is not real and orthogonal, or of the wrong size, is refused as O."""
        for O in (np.ones((3, 3)), np.eye(2), 1j * np.eye(3)):
            with pytest.raises(InputError, match="orthogonal"):
                graph_states.cluster_interferometer(graphs.line(3), O)


# ------------------------------------------------------------------------------- graph rules
def random_graph(seed: int, M: int) -> np.ndarray:
    return graph_states.gaussian_graph(random_pure_state(seed, M)).adjacency.astype(complex)


class TestGraphRules:
    @SETTINGS
    @given(seed=st.integers(0, 2**32 - 1), M=st.integers(1, 4))
    def test_gate_rule_against_the_covariance(self, seed, M):
        """Z' = (C + DZ)(A + BZ)^{-1} (MFvL Eq. 2.24) equals the graph of S V S^T for random states and gates."""
        rng = np.random.default_rng(seed)
        s = random_pure_state(seed, M)
        S = sy.random_symplectic(rng, M, 0.7)
        after = ops.apply_symplectic(s, S)
        Zp = graph_rules.apply_gate(graph_states.gaussian_graph(s), S).adjacency
        assert close(Zp, graph_states.gaussian_graph(after).adjacency, float(np.abs(after.cov).max()) ** 2)

    def test_local_rules_in_closed_form(self):
        """The single-node rules of MFvL Sec. III E against Eq. (2.24): shear adds g to the self-loop; squeezing in p
        (the paper's S_squeeze(r), qassian S(r, pi)) scales the loop by e^{-2r} and the links by e^{-r}; the paper's
        phase shift S_phase(theta) (qassian R(-theta)) follows Eq. (3.18); Fourier gives t -> -1/t, r -> -r/t,
        W -> W - rr^T/t (Eq. 3.20); F^2 negates the links (Eq. 3.21)."""
        Z = random_graph(5, 4)
        t, r, W = Z[0, 0], Z[1:, 0], Z[1:, 1:]

        def single(a, b, c, d):  # MFvL Eq. (3.9)
            out = np.empty_like(Z)
            out[0, 0] = (c + d * t) / (a + b * t)
            out[1:, 0] = out[0, 1:] = r / (a + b * t)
            out[1:, 1:] = W - b * np.outer(r, r) / (a + b * t)
            return out

        th, g, sq = 0.9, 0.7, 0.4
        cases = [
            (cv.shear(g), single(1, 0, g, 1)),
            (cv.squeezing(sq, math.pi), single(math.exp(sq), 0, 0, math.exp(-sq))),
            (cv.rotation(-th), single(math.cos(th), math.sin(th), -math.sin(th), math.cos(th))),
            (cv.fourier(), single(0, -1, 1, 0)),
            (cv.fourier() @ cv.fourier(), single(-1, 0, 0, -1)),
        ]
        for S, expected in cases:
            assert close(graph_rules.apply_gate(Z, S, [0]).adjacency, expected, 100)
        fourier = graph_rules.apply_gate(Z, cv.fourier(), [0]).adjacency
        assert close(fourier[0, 0], -1 / t, 100) and close(fourier[1:, 0], -r / t, 100)
        assert close(fourier[1:, 1:], W - np.outer(r, r) / t, 100)

    def test_two_node_rules_in_closed_form(self):
        """CZ(g) adds g to one edge (MFvL Eq. 3.23); a beam splitter BS(theta, 0) rotates the 2x2 block,
        T -> R T R^T, and the links, R -> R R^T (Eq. 3.11-3.12)."""
        Z = random_graph(9, 4)
        g = 0.3
        Zcz = graph_rules.apply_gate(Z, cv.cz([[0, g], [g, 0]]), [1, 2]).adjacency
        expected = Z.copy()
        expected[1, 2] += g
        expected[2, 1] += g
        assert close(Zcz, expected, 100)
        th = 0.35
        R = np.eye(4)
        R[:2, :2] = [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]
        assert close(graph_rules.apply_gate(Z, cv.beamsplitter(th, 0.0), [0, 1]).adjacency, R @ Z @ R.T, 100)

    @pytest.mark.parametrize("phi", [0.0, math.pi / 2, 0.6, -2.1])
    def test_homodyne_against_gaussian_conditioning(self, phi):
        """The graph rule for a homodyne of x_phi (rotation then deletion) equals the graph of the conditional state
        computed by measure.homodyne, for any outcome."""
        s = random_pure_state(13, 4)
        Z = graph_states.gaussian_graph(s)
        for outcome in (0.0, 1.3):
            cond = measure.homodyne(s, 2, phi, outcome=outcome).state
            assert close(graph_states.gaussian_graph(cond).adjacency, graph_rules.homodyne(Z, 2, phi).adjacency, 100)

    def test_q_deletes_and_p_is_a_schur_complement(self):
        """Measuring q deletes the node; measuring p leaves W - r r^T / t, so the neighbours become linked."""
        Z = random_graph(17, 3)
        t, r, W = Z[0, 0], Z[1:, 0], Z[1:, 1:]
        assert np.array_equal(graph_rules.homodyne(Z, 0, 0.0).adjacency, W)
        assert close(graph_rules.homodyne(Z, 0, math.pi / 2).adjacency, W - np.outer(r, r) / t, 100)

    @pytest.mark.parametrize("r", [0.5, 2.0, 5.0])
    def test_one_edge_wire(self, r):
        """Input t linked by CZ(1) to a p-squeezed node: measuring x_theta on the input leaves -1/(t + cot theta) + i
        e^{-2r}, the input after the shear P(cot theta) and the Fourier transform with an extra self-loop i e^{-2r}."""
        t, theta = 0.4 + 0.7j, 1.1
        Z = np.array([[t, 1.0], [1.0, 1j * math.exp(-2 * r)]])
        out = graph_rules.homodyne(Z, 0, theta).adjacency[0, 0]
        assert close(out, -1 / (t + 1 / math.tan(theta)) + 1j * math.exp(-2 * r))

    def test_measuring_p_shortens_a_line(self):
        """Measuring p on the middle of a canonical three-node line leaves an EPR pair, i/eps on every entry plus i eps
        on the diagonal; a Fourier transform on one node turns it into a two-node cluster of weight -1/(1 + eps^2)."""
        for r in (1.0, 3.0):
            eps = math.exp(-2 * r)
            after = graph_rules.homodyne(graph_states.canonical_graph(graphs.line(3), r), 1, math.pi / 2)
            assert close(after.adjacency, 1j / eps * np.ones((2, 2)) + 1j * eps * np.eye(2), 1 / eps)
            wire = graph_rules.apply_gate(after, cv.fourier(), [0]).adjacency
            assert close(wire[0, 1], -1 / (1 + eps**2), 1 / eps)

    @pytest.mark.parametrize(
        ("call", "error", "message"),
        [
            (lambda: graph_rules.apply_gate([[1j]], [[1, 1], [0, 2]]), InputError, "symplectic"),
            (lambda: graph_rules.apply_gate([[1j, 0], [0, 1j]], np.eye(2)), ShapeError, "nodes"),
            (lambda: graph_rules.apply_gate([[1j, 0], [0, 1j]], np.eye(4), [0, 0]), InputError, "distinct"),
            (lambda: graph_rules.apply_gate([[1j, 0], [0, 1j]], np.eye(2), [2]), InputError, "node"),
            (lambda: graph_rules.homodyne([[1j]], 0), InputError, "only node"),
            (lambda: graph_rules.homodyne([[1j, 0], [0, 1j]], 0, math.nan), InputError, "phi"),
            (lambda: graph_rules.homodyne(graphs.line(2), 0), PhysicalityError, "positive definite"),
        ],
    )
    def test_invalid(self, call, error, message):
        """A non-symplectic or wrongly sized gate, repeated or unknown nodes, a homodyne on the last node, a non-finite
        phase and an ideal graph raise errors naming the problem."""
        with pytest.raises(error, match=message):
            call()


# ------------------------------------------------------------------------------- witnesses
class TestWitnesses:
    def test_van_loock_furusawa_bound_in_qassian_units(self):
        """For u = sum h_k q_k and v = sum g_k p_k the bound is sum over parties of |sum h_k g_k|: twice van Loock and
        Furusawa's (|h_n g_n| + |h_k g_k + h_m g_m|)/2 (Eqs. 18-21), whose quadratures have [q, p] = i/2."""
        h, g = np.array([1.0, -0.5, 2.0]), np.array([0.3, 1.2, -0.4])
        u, v = np.concatenate([h, np.zeros(3)]), np.concatenate([np.zeros(3), g])
        for single, pair in (((2,), (0, 1)), ((1,), (0, 2)), ((0,), (1, 2))):
            paper = (abs(h[single[0]] * g[single[0]]) + abs(sum(h[k] * g[k] for k in pair))) / 2
            bound = witnesses.separability_bound(u, v, [list(single), list(pair)])
            assert math.isclose(bound, 2 * paper, rel_tol=1e-14)
        fully = sum(abs(h * g)) / 2  # Eq. (21)
        assert math.isclose(witnesses.separability_bound(u, v, [[0], [1], [2]]), 2 * fully, rel_tol=1e-14)

    def test_the_bound_is_tight_and_never_violated_by_product_states(self):
        """The vacuum with o1 = q1 + q2, o2 = p1 - p2 sits exactly on the bound; 500 random product states of four
        modes with random operators never go below it."""
        vac = GaussianState.vacuum(2)
        assert abs(witnesses.witness(vac, [1, 1, 0, 0], [0, 0, 1, -1], [[0], [1]])) < 1e-15
        rng = np.random.default_rng(5)
        smallest = math.inf
        for _ in range(500):
            parts = [
                GaussianState.from_symplectic(sy.random_symplectic(rng, 2, 1.0), nu=0.5 + rng.exponential(0.3, 2)),
                GaussianState.from_symplectic(sy.random_symplectic(rng, 2, 1.0)),
            ]
            product = GaussianState.product(*parts)
            o1, o2 = rng.normal(size=8), rng.normal(size=8)
            smallest = min(smallest, witnesses.witness(product, o1, o2, [[0, 1], [2, 3]]))
        assert smallest >= -1e-12

    def test_cluster_states_are_fully_inseparable(self):
        """A canonical four-node line violates the bound on every bipartition by e^{-2r} - 2, and the log-negativity
        of every bipartition is positive (an independent test of entanglement)."""
        A, r = graphs.line(4), 0.4
        s = graph_states.canonical_graph_state(A, r)
        found = witnesses.bipartition_witnesses(s, A)
        assert len(found) == 7
        for side, value in found.items():
            assert math.isclose(value, math.exp(-2 * r) - 2, rel_tol=1e-12)
            assert s.log_negativity(list(side)) > 0
        assert witnesses.fully_inseparable(s, A)

    def test_witnesses_are_sufficient_only(self):
        """After 80 % loss the pair test gives no verdict while the log-negativity is still positive; a graph with
        two separate edges has a cut no edge crosses, so full inseparability is not claimed, and that cut is indeed
        not entangled."""
        A = graphs.line(4)
        s = graph_states.canonical_graph_state(A, 0.4)
        lossy = GaussianState(s.mean, 0.2 * s.cov + 0.8 * 0.5 * np.eye(8))
        K = graph_states.nullifiers(A)
        assert witnesses.witness(lossy, K[0], K[1], [[0], [1, 2, 3]]) > 0
        assert lossy.log_negativity([0]) > 0
        pairs = Graph.from_edges(4, [(0, 1), (2, 3)])
        sp = graph_states.canonical_graph_state(pairs, 0.4)
        assert not witnesses.fully_inseparable(sp, pairs)
        assert witnesses.bipartition_witnesses(sp, pairs)[(0, 1)] == math.inf
        assert sp.log_negativity([0, 1]) < 1e-12  # zero up to round-off

    @pytest.mark.parametrize(
        ("call", "error", "message"),
        [
            (lambda: witnesses.separability_bound([1, 0], [0, 1], [[0]]), InputError, "at least two"),
            (lambda: witnesses.separability_bound([1, 0, 0, 0], [0, 0, 1, 0], [[0], [0]]), InputError, "split"),
            (lambda: witnesses.separability_bound([1, 0, 0], [0, 1, 0], [[0], [1]]), ShapeError, "coefficient"),
            (lambda: witnesses.separability_bound([1, 0, 0, math.nan], [0, 0, 1, 0], [[0], [1]]), InputError, "finite"),
            (
                lambda: witnesses.bipartition_witnesses(GaussianState.vacuum(2), graphs.line(3)),
                ShapeError,
                "modes",
            ),
        ],
    )
    def test_invalid(self, call, error, message):
        """A partition with one group or repeated modes, coefficient vectors of the wrong length or non-finite, and a
        state of the wrong size raise errors naming the problem."""
        with pytest.raises(error, match=message):
            call()


# ------------------------------------------------------------------------------- the paper's results, regression
class TestPaperResults:
    def test_h_graph_states_and_their_fourier_transform(self):
        """A state made by kappa (q^T G p + p^T G q) for a time t has Z = i exp(-2 alpha G), alpha = 2 kappa t
        (MFvL Eqs. 2.32-2.33); for a self-inverse G it is i cosh 2a I - i sinh 2a G (Eq. 2.34), and Fourier
        transforms on one class of a bipartite G give i sech 2a I + tanh 2a G (Eq. 4.17)."""
        G0 = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
        G = np.block([[np.zeros((2, 2)), G0.T], [G0, np.zeros((2, 2))]])
        kappa, t = 1.0, 0.2
        a = 2 * kappa * t
        H = kappa * np.block([[np.zeros((4, 4)), 2 * G], [2 * G, np.zeros((4, 4))]])
        Z = graph_states.gaussian_graph(GaussianState.from_symplectic(sy.from_hamiltonian(H, t))).adjacency
        assert close(Z, 1j * la.expm(-2 * a * G))
        assert close(Z, 1j * math.cosh(2 * a) * np.eye(4) - 1j * math.sinh(2 * a) * G)
        Zp = graph_rules.apply_gate(Z, cv.fourier(), [0])
        Zp = graph_rules.apply_gate(Zp, cv.fourier(), [1]).adjacency
        assert close(Zp, 1j / math.cosh(2 * a) * np.eye(4) + math.tanh(2 * a) * G)

    def test_two_mode_squeezed_state_and_its_closest_cluster(self):
        """For Z1 = i exp(-2 alpha X) (Eq. 4.8), phase shifts with theta1 + theta2 = -pi/2 (paper's sign) all give
        Z' = i sech 2a I + tanh 2a X (Eq. 4.9) with error sech 2a, and Im[(I + Z'^2) o Z'] has eigenvalues 0 and
        4 sech 2a tanh^2 2a (Eq. 4.10)."""
        a = 0.6
        X = np.array([[0.0, 1.0], [1.0, 0.0]])
        Z1 = 1j * la.expm(-2 * a * X)
        for t1 in (-1.0, 0.3, 2.0):
            Zp = graph_rules.apply_gate(Z1, cv.rotation(-t1), [0])  # paper's S_phase(t1)
            Zp = graph_rules.apply_gate(Zp, cv.rotation(-(-math.pi / 2 - t1)), [1]).adjacency
            assert close(Zp, 1j / math.cosh(2 * a) * np.eye(2) + math.tanh(2 * a) * X)
            assert math.isclose(graph_states.approximation_error(Zp), 1 / math.cosh(2 * a), rel_tol=1e-12)
        H = np.imag((np.eye(2) + Zp @ Zp) * Zp)
        expected = [0.0, 4 / math.cosh(2 * a) * math.tanh(2 * a) ** 2]
        assert np.allclose(la.eigvalsh(H), expected, rtol=0, atol=1e-12)

    def test_ghz_h_graph_becomes_a_star(self):
        """The complete H-graph I - J gives Z = i eps (I + (e^{2aN} - 1) J / N) (Eq. 4.20); a Fourier transform on
        node 0 gives the entries of Eqs. (4.25)-(4.28) and, for large squeezing, a star of weights -1 (Eq. 4.29)."""
        N, a = 4, 1.2
        eps = math.exp(-2 * a)
        Z = 1j * la.expm(-2 * a * (np.eye(N) - np.ones((N, N))))
        assert close(Z, 1j * eps * (np.eye(N) + (math.exp(2 * a * N) - 1) / N * np.ones((N, N))), 1e4)
        Zp = graph_rules.apply_gate(Z, cv.fourier(), [0]).adjacency
        d = 1 + (N - 1) * eps**N
        assert close(Zp[0, 0], 1j * N * eps ** (N - 1) / d, 1e4)
        assert close(Zp[0, 1], (-1 + eps**N) / d, 1e4)
        assert close(Zp[1, 1], 1j * eps * (2 + (N - 2) * eps**N) / d, 1e4)
        assert close(Zp[1, 2], 1j * eps * (1 - eps**N) / d, 1e4)
        assert np.allclose(graph_states.graph_state(Zp).cov, graph_states.covariance(Zp), rtol=0, atol=0)

    def test_entanglement_of_one_node_read_off_the_graph(self):
        """For a canonical cluster state, the reduced state of node k has symplectic eigenvalue
        (1/2) sqrt(1 + e^{4r} sum_l V_kl^2) (MFvL Eq. 4.41), and a two-node subset follows Eq. (4.39)."""
        r = 0.7
        A = graphs.grid(2, 3).adjacency
        s = graph_states.canonical_graph_state(A, r)
        for k in range(6):
            sigma = 0.5 * math.sqrt(1 + math.exp(4 * r) * float(np.sum(A[k] ** 2)))
            assert math.isclose(s.reduce([k]).symplectic_eigenvalues()[0], sigma, rel_tol=1e-12)
        P = np.eye(6)[[0, 4]]
        nu2 = la.eigvalsh(P @ A @ A @ P.T - (P @ A @ P.T) @ (P @ A @ P.T))
        sigmas = np.sort(0.5 * np.sqrt(1 + math.exp(4 * r) * nu2))
        assert np.allclose(np.sort(s.reduce([0, 4]).symplectic_eigenvalues()), sigmas, rtol=1e-12, atol=0)

    def test_appendix_c_uses_the_adjoint_interferometer(self, rng):
        """Appendix C: Z = A^-1 B with A_kl = X_kl + i e^{-2 r_k} Y_kl and B_kl = -(Y_kl - i e^{-2 r_k} X_kl)
        (Eqs. C15-C17) holds when the paper's L = X + iY is the adjoint of the matrix given to qassian's
        interferometer, and fails with the matrix itself (a convention difference recorded in CONVENTIONS.md)."""
        rs = np.array([0.3, 0.7, 1.1])
        U = sy.random_interferometer(rng, 3)
        Z = graph_states.gaussian_graph(ops.interferometer(GaussianState.squeezed(rs, [math.pi] * 3), U)).adjacency
        eps = np.exp(-2 * rs)[:, None]

        def appendix_c(L):
            X, Y = L.real, L.imag
            return la.solve(X + 1j * eps * Y, -(Y - 1j * eps * X))

        assert close(appendix_c(U.conj().T), Z, 10)
        assert not np.allclose(appendix_c(U), Z, rtol=0, atol=1e-3)

    def test_paper_phase_and_squeezing_conventions(self):
        """The paper's S_phase(theta) = [[c, s], [-s, c]] is qassian's R(-theta); its S_squeeze(r) = diag(e^r, e^-r) is
        qassian's S(r, pi); its Fourier transform is qassian's F (MFvL Eqs. 3.15, 3.17, 3.19)."""
        th, r = 0.8, 0.4
        assert close(cv.rotation(-th), [[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
        assert close(cv.squeezing(r, math.pi), np.diag([math.exp(r), math.exp(-r)]))
        assert close(cv.fourier(), [[0, -1], [1, 0]])
        paper_phase = [[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]]
        assert not np.allclose(cv.rotation(th), paper_phase, rtol=0, atol=1e-3)
