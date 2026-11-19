"""Feed-forward (IR v2, decisions D10 and D18): programs whose parameters depend on earlier outcomes.

References, derived in the guide book (chapter "Programs as data") in qassian's conventions:

* coherent-state teleportation through a two-mode squeezed vacuum ``S2(r)`` (Braunstein and Kimble,
  Phys. Rev. Lett. 80, 869, 1998): with the corrections ``X(g√2 u)``, ``Z(g√2 v)`` and the gain
  ``g = tanh r``, the output conditioned on *any* outcomes ``(u, v)`` is exactly the coherent state
  ``|tanh(r) α⟩``; with ``g = 1`` the output tends to the input as ``r → ∞``, the error falling as
  ``e^{−2r}``, and averaged over outcomes it is the input plus noise of variance ``e^{−2r}`` on each
  quadrature;
* the one-edge CZ wire: input on mode 0, a p-squeezed ancilla, ``CZ(w)``, a measurement of ``p`` on
  mode 0 with outcome ``m`` and the correction ``X(−m/w)`` leave ``S(ln w) F`` applied to the input
  in the limit of infinite squeezing, with an error falling as ``e^{−2r}``;
* expressions of homodyne, heterodyne and photon-counting outcomes are evaluated as their definition
  says (``qassian.ir.expr``); the reference is the same program with the value computed by hand.

The Fock backend is an independent engine (density matrices, gates from their generators). Its
truncation error on the teleportation below, at cutoff 12, is 3e-11 for outcomes (0.4, −0.3) and
1.1e-9 for (−0.8, 0.9) (measured; at cutoff 10 it is 4e-9 and at 14 3e-13 for the first pair): the
tolerance is 1e-8.
"""

from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest

from qassian.backends import FockBackend, GaussianBackend
from qassian.core import conventions as cv
from qassian.errors import InputError
from qassian.gaussian import GaussianState, measure, ops
from qassian.ir import Program, op, ref

HAVE_QTTLIND = importlib.util.find_spec("qttlind") is not None


def gaussian_backends() -> list[GaussianBackend]:
    return [GaussianBackend("qassian")] + ([GaussianBackend("qttlind")] if HAVE_QTTLIND else [])


def moments(state) -> tuple[np.ndarray, np.ndarray]:
    return (state.mean, state.cov) if isinstance(state, GaussianState) else state.moments()


def teleportation(r: float, gain: float, u: float | None = None, v: float | None = None) -> Program:
    """Teleport mode 0 to mode 2 through ``S2(r)`` on modes (1, 2). ``u`` and ``v`` post-select the two
    homodyne outcomes; ``None`` samples them."""
    return (
        Program(["input", "alice", "bob"])
        >> op("S2", (1, 2), r=r)
        >> op("BS", (0, 1), theta=math.pi / 4)
        >> op("Homodyne", 1, phi=0.0, outcome=u, label="u")
        >> op("Homodyne", 0, phi=math.pi / 2, outcome=v, label="v")
        >> op("X", 2, s=gain * math.sqrt(2) * ref("u"))
        >> op("Z", 2, t=gain * math.sqrt(2) * ref("v"))
    )


def with_input(prepare: list, program: Program) -> Program:
    return Program(program.modes, [*prepare, *program.ops], program.name)


SQUEEZED_INPUT = [op("Squeezed", 0, r=0.3, phi=0.8), op("X", 0, s=0.4), op("Z", 0, t=-0.2)]


def squeezed_input() -> GaussianState:
    return GaussianState.from_symplectic(cv.squeezing(0.3, 0.8), mean=[0.4, -0.2])


# ------------------------------------------------------------------------------- teleportation
class TestTeleportation:
    @pytest.mark.parametrize(("u", "v"), [(0.0, 0.0), (0.7, -1.1), (-1.5, 0.4)])
    def test_gain_tanh_r_gives_an_attenuated_coherent_state(self, u, v):
        """With gain tanh r, the output conditioned on the outcomes (u, v) is the coherent state |tanh(r) α⟩,
        whatever the outcomes, on both Gaussian engines (round-off)."""
        r, alpha = 0.6, 0.5 + 0.2j
        expected = GaussianState.coherent(math.tanh(r) * alpha)
        program = with_input([op("Coherent", 0, alpha=alpha)], teleportation(r, math.tanh(r), u, v))
        for backend in gaussian_backends():
            assert backend.run(program).state.isclose(expected, 1e-12)

    @pytest.mark.parametrize(("u", "v"), [(0.4, -0.3), (-0.8, 0.9)])
    def test_gain_tanh_r_on_the_fock_backend(self, u, v):
        """The Fock backend, which builds the gates from their generators and projects on quadrature eigenstates,
        gives the same coherent state |tanh(r) α⟩ for two pairs of outcomes, to its truncation error (1e-8)."""
        r, alpha = 0.35, 0.3 + 0.1j
        program = with_input([op("Coherent", 0, alpha=alpha)], teleportation(r, math.tanh(r), u, v))
        mean, cov = FockBackend(12).run(program).state.moments()
        expected = GaussianState.coherent(math.tanh(r) * alpha)
        assert np.allclose(mean, expected.mean, atol=1e-8, rtol=0) and np.allclose(cov, expected.cov, atol=1e-8, rtol=0)

    def test_sampled_outcomes_give_the_same_state(self, rng):
        """With sampled outcomes the conditioned output is still |tanh(r) α⟩: feed-forward uses the values that were
        actually drawn, which differ from run to run."""
        r, alpha = 0.6, -0.3 + 0.4j
        program = with_input([op("Coherent", 0, alpha=alpha)], teleportation(r, math.tanh(r)))
        drawn = set()
        for _ in range(5):
            res = GaussianBackend().run(program, rng=rng)
            assert res.state.isclose(GaussianState.coherent(math.tanh(r) * alpha), 1e-12)
            drawn.add(res.outcome("u").value)
        assert len(drawn) == 5

    def test_unit_gain_tends_to_the_input(self):
        """With gain 1 the output tends to a squeezed, displaced input as the resource squeezing grows; the error
        falls by e² for each unit of r (within 5 %), the e^{−2r} law."""
        expected = squeezed_input()

        def error(r: float) -> float:
            out = GaussianBackend().run(with_input(SQUEEZED_INPUT, teleportation(r, 1.0, 0.7, -1.1))).state
            return max(np.abs(out.mean - expected.mean).max(), np.abs(out.cov - expected.cov).max())

        assert error(4.0) < 2e-3
        assert error(3.0) / error(4.0) == pytest.approx(math.e**2, rel=0.05)

    def test_unit_gain_averaged_over_outcomes_adds_e_minus_2r(self, rng):
        """Averaged over sampled outcomes, unit-gain teleportation is the input plus noise of variance e^{−2r} on each
        quadrature (Braunstein–Kimble): the mean and variance of a final homodyne of x and of p on the output
        agree within 5σ (1000 runs each)."""
        r, runs = 0.5, 1000
        expected = squeezed_input()
        for phi, k in ((0.0, 0), (math.pi / 2, 1)):
            program = with_input(SQUEEZED_INPUT, teleportation(r, 1.0)) >> op("Homodyne", 2, phi=phi, label="out")
            draws = np.array([GaussianBackend().run(program, rng=rng).outcome("out").value for _ in range(runs)])
            var = expected.cov[k, k] + math.exp(-2 * r)
            assert abs(draws.mean() - expected.mean[k]) < 5 * math.sqrt(var / runs)
            assert abs(draws.var() / var - 1) < 5 * math.sqrt(2 / (runs - 1))


# ------------------------------------------------------------------------------- the CZ wire
class TestCZWire:
    @staticmethod
    def wire(r: float, w: float, m: float, prepare: list = SQUEEZED_INPUT) -> Program:
        return (
            Program(["input", "ancilla"], prepare)
            >> op("Squeezed", 1, r=r, phi=math.pi)  # S(r, π) squeezes p
            >> op("CZ", (0, 1), g=w)
            >> op("Homodyne", 0, phi=math.pi / 2, outcome=m, label="m")
            >> op("X", 1, s=-ref("m") / w)
        )

    @pytest.mark.parametrize("w", [1.0, 2.0])
    def test_ideal_limit_is_squeezed_fourier(self, w):
        """After the correction X(−m/w) the ancilla holds S(ln w) F applied to the input as r → ∞, for any outcome;
        the error falls by e² for each unit of r (within 5 %)."""
        S = cv.squeezing(math.log(w)) @ cv.fourier()
        inp = squeezed_input()
        expected = GaussianState(S @ inp.mean, S @ inp.cov @ S.T)

        def error(r: float, m: float) -> float:
            out = GaussianBackend().run(self.wire(r, w, m)).state
            return max(np.abs(out.mean - expected.mean).max(), np.abs(out.cov - expected.cov).max())

        assert error(4.0, 0.9) < 1e-3 and error(4.0, -1.7) < 1e-3  # 6e-4 at w = 1
        assert error(3.0, 0.9) / error(4.0, 0.9) == pytest.approx(math.e**2, rel=0.05)

    def test_fock_backend_agrees(self):
        """The Fock backend gives the same corrected state as the Gaussian engine for a coherent input at moderate
        squeezing, to its truncation error at cutoff 24."""
        program = self.wire(0.3, 0.8, 0.5, [op("Coherent", 0, alpha=0.2)])
        gauss = GaussianBackend().run(program).state
        mean, cov = FockBackend(24).run(program).state.moments()
        assert np.allclose(mean, gauss.mean, atol=1e-8, rtol=0) and np.allclose(cov, gauss.cov, atol=1e-8, rtol=0)


# ------------------------------------------------------------------------------- expressions in the backends
class TestEvaluation:
    def test_adaptive_angle_with_a_quadratic_dependence(self):
        """A homodyne whose angle is 0.2 + 0.4 m − 0.3 m² of an earlier outcome m has the density and leaves the
        state that measure.homodyne gives at that angle computed by hand, on every engine."""
        q, y = 0.8, -0.35
        phi = 0.2 + 0.4 * q - 0.3 * q**2
        m = ref("m")
        program = (
            Program(3)
            >> op("S2", (0, 1), r=0.5)
            >> op("Squeezed", 2, r=0.2)
            >> op("BS", (1, 2), theta=0.4)
            >> op("Homodyne", 0, outcome=q, label="m")
            >> op("Homodyne", 1, phi=0.2 + 0.4 * m - 0.3 * m**2, outcome=y)
        )
        s = ops.beamsplitter(GaussianState.two_mode_squeezed(0.5).tensor(GaussianState.squeezed(0.2)), 0.4, 0.0, (1, 2))
        first = measure.homodyne(s, 0, 0.0, outcome=q)
        second = measure.homodyne(first.state, 0, phi, outcome=y)
        for backend in gaussian_backends():
            res = backend.run(program)
            assert res.state.isclose(second.state, 1e-12)
            assert res.outcomes[1].density == pytest.approx(second.density, rel=1e-12)
        # the Fock backend on the two-mode part (three modes at this cutoff would need 3 GB)
        two = Program(2, [o for o in program.ops if o.name != "Squeezed" and o.name != "BS"])
        first = measure.homodyne(GaussianState.two_mode_squeezed(0.5), 0, 0.0, outcome=q)
        second = measure.homodyne(first.state, 0, phi, outcome=y)
        # truncation error of this density, measured: 1.2e-8 at cutoff 20, 7.7e-10 at 24, 1.5e-10 at 28
        assert FockBackend(24).run(two).outcomes[1].density == pytest.approx(second.density, rel=5e-9)

    def test_heterodyne_quadratures(self):
        """X(h.x) and Z(h.p) after a heterodyne with outcome α shift the other mode by (√2 Re α, √2 Im α)."""
        alpha = 0.3 - 0.45j
        program = (
            Program(2)
            >> op("Coherent", 1, alpha=0.1)
            >> op("Heterodyne", 0, outcome=alpha, label="h")
            >> op("X", 1, s=ref("h", "x"))
            >> op("Z", 1, t=ref("h", "p"))
        )
        expected = GaussianState.coherent(0.1 + alpha)
        for backend in gaussian_backends():
            assert backend.run(program).state.isclose(expected, 1e-14)
        mean, _ = FockBackend(16).run(program).state.moments()
        assert np.allclose(mean, expected.mean, atol=1e-10, rtol=0)

    def test_photon_count_controls_a_shift(self):
        """A count n = 1 heralded on one half of a two-mode squeezed vacuum, fed to X(0.5 n), leaves the displaced
        single photon D(0.5/√2)|1⟩: mean x = 0.5 and ⟨n⟩ = 1 + 0.5²/2."""
        program = (
            Program(2) >> op("S2", (0, 1), r=0.3) >> op("PNR", 0, outcome=1, label="n") >> op("X", 1, s=0.5 * ref("n"))
        )
        state = FockBackend(20).run(program).state
        mean, _ = state.moments()
        assert mean == pytest.approx([0.5, 0.0], abs=1e-10)
        assert state.mean_photons()[0] == pytest.approx(1 + 0.5**2 / 2, rel=1e-10)

    def test_outcomes_carry_their_labels(self):
        """Result.outcome finds a measurement by its label; an unknown label raises InputError listing the labels."""
        res = GaussianBackend().run(with_input([op("Coherent", 0, alpha=0.2)], teleportation(0.5, 1.0, 0.1, 0.2)))
        assert res.outcome("u").value == 0.1 and res.outcome("v").label == "v"
        with pytest.raises(InputError, match="labels: \\['u', 'v'\\]"):
            res.outcome("w")

    def test_invalid_value_at_run_time(self):
        """A feed-forward value that is not finite stops the run with an InputError naming the operation."""
        program = (
            Program(3)
            >> op("Homodyne", 0, outcome=1.0, label="m")
            >> op("Homodyne", 1, outcome=1.0, label="n")
            >> op("X", 2, s=1e308 * ref("m") + 1e308 * ref("n"))  # 2e308: not a finite float
        )
        for backend in (GaussianBackend(), FockBackend(4)):
            with pytest.raises(InputError, match="operation 2 \\(X\\): feed-forward gives an invalid value"):
                backend.run(program)
