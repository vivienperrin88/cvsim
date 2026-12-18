"""Execution model (S13, decision D12): the backend registry, declared capabilities, the outcome policy
chosen at run time, shots, and the homodyne with a shaped local oscillator (``HomodyneLO``).

The registry is checked against its definition: priority order, choice of the first backend whose
capabilities cover a program, refusals that name what is missing, options passed only to the
backends that accept them, and a backend added by a test and chosen when it is the only one able to
run a program. The outcome policy is checked against the same program with the outcomes written in
it, and the zero branch against the closed form of a homodyne conditioning (CONVENTIONS.md,
"Measurements"): measuring x = 0 on one half of S2(r)|0, 0⟩ leaves the other half with mean 0,
variance (c² − s²)/(2c) = 1/(2 cosh 2r) in x and cosh(2r)/2 in p (c = cosh 2r, s = sinh 2r).
Shots are checked statistically against exact moments, at five standard errors with the sample size
and seed fixed: a homodyne of a squeezed vacuum (variance (cos²φ e^{−2r} + sin²φ e^{2r})/2), a
heterodyne of a coherent state (each quadrature of α has variance 1/2), and unit-gain teleportation
(input variance plus e^{−2r}).

``HomodyneLO`` is checked against ``measure.general_dyne`` with the measurement row written by hand:
for the mode ``b = Σ conj(f_j) a_j`` with ``f_j = u_j + i v_j``, ``x_b = Σ (u_j x_j + v_j p_j)`` and
``p_b = Σ (u_j p_j − v_j x_j)``, so ``x_{b,φ} = cos φ x_b + sin φ p_b`` has the coefficient
``u_j cos φ − v_j sin φ`` on ``x_j`` and ``v_j cos φ + u_j sin φ`` on ``p_j``; against
``measure.homodyne_lo``; against a plain homodyne when ``f`` is a basis vector; and on the Fock
backend, which runs it as a Clements mesh and a projection.
"""

from __future__ import annotations

import importlib.util
import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from qassian.backends import (
    Backend,
    Capabilities,
    FockBackend,
    GaussianBackend,
    Result,
    Shots,
    available,
    register,
    registered,
    run,
    select_backend,
    unregister,
    with_outcomes,
)
from qassian.backends import registry as reg
from qassian.errors import InputError
from qassian.gaussian import GaussianState, measure, ops
from qassian.ir import Program, op, ref

HAVE_QTTLIND = importlib.util.find_spec("qttlind") is not None
SRC = Path(__file__).resolve().parents[1] / "src"


class VacuumOnly:
    """A test backend: runs programs made only of ``Vacuum`` preparations, and says so in its result."""

    name = "vacuum-only"

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(frozenset({"Vacuum"}), sampled=frozenset())

    def check(self, program: Program, outcomes=None) -> None:
        missing = self.capabilities.missing(with_outcomes(program, outcomes))
        if missing:
            raise InputError(f"{self.name} cannot {missing}")

    def run(self, program: Program, rng=None, outcomes=None) -> Result:
        self.check(program, outcomes)
        return Result(GaussianState.vacuum(program.num_modes), tuple(range(program.num_modes)), (), self.name)


class TestRegistry:
    def test_built_in_backends_in_order_of_priority(self):
        """gaussian, then qttlind when installed, then fock, then the three qubit backends; available() gives each one's
        capabilities."""
        modes = ("gaussian", "qttlind", "fock") if HAVE_QTTLIND else ("gaussian", "fock")
        assert registered() == (*modes, "statevector", "density_matrix", "stabilizer")
        caps = available()
        assert list(caps) == list(registered())
        assert "Kerr" in caps["fock"].operations and "Kerr" not in caps["gaussian"].operations

    def test_without_qttlind_it_is_not_registered(self):
        """In an interpreter where qttlind cannot be imported (a bare installation), the registry holds gaussian, fock
        and the qubit backends, and a Gaussian program still runs."""
        code = textwrap.dedent(
            """
            import sys
            sys.modules["qttlind"] = None  # any import of qttlind now fails
            from qassian import backends, ir
            print(backends.registered())
            print(backends.run(ir.Program(1) >> ir.op("S", 0, r=0.1)).backend)
            """
        )
        env = {**os.environ, "PYTHONPATH": str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")}
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
        assert res.returncode == 0, res.stderr
        registry = "('gaussian', 'fock', 'statevector', 'density_matrix', 'stabilizer')"
        assert res.stdout.split("\n")[:2] == [registry, "gaussian[qassian]"]

    def test_choice_follows_priority_and_capabilities(self):
        """A Gaussian program goes to the Gaussian backend, one with a Kerr gate to the Fock backend (with its
        options), and one no backend can run is refused with each backend's reason."""
        gaussian = Program(1) >> op("S", 0, r=0.2)
        kerr = Program(1) >> op("Kerr", 0, kappa=0.1)
        assert isinstance(select_backend(gaussian), GaussianBackend)
        chosen = select_backend(kerr, cutoff=8)
        assert isinstance(chosen, FockBackend) and chosen.cutoff == 8
        neither = Program(2) >> op("Kerr", 0, kappa=0.1) >> op("Heterodyne", 1)
        with pytest.raises(
            InputError, match=r"gaussian cannot run operation 0 \(Kerr\).*fock cannot sample operation 1"
        ):
            select_backend(neither)

    def test_a_registered_backend_is_chosen_when_it_is_first_able(self):
        """A backend registered with a higher priority than the built-in ones takes the programs it can run and leaves
        the others to them; it satisfies the Backend protocol and disappears when unregistered."""
        register("vacuum-only", VacuumOnly, priority=5)
        try:
            assert registered()[0] == "vacuum-only" and isinstance(VacuumOnly(), Backend)
            assert run(Program(2) >> op("Vacuum", 1)).backend == "vacuum-only"
            assert run(Program(1) >> op("S", 0, r=0.1)).backend == "gaussian[qassian]"
        finally:
            unregister("vacuum-only")
        assert "vacuum-only" not in registered()

    def test_options(self):
        """create() passes an option to a backend that accepts it and refuses it otherwise; an option no backend
        accepts is refused when choosing; options cannot accompany a backend instance."""
        assert reg.create("fock", cutoff=7).cutoff == 7
        with pytest.raises(InputError, match="takes no option"):
            reg.create("gaussian", cutoff=7)
        with pytest.raises(InputError, match="unknown option"):
            select_backend(Program(1), colour="red")
        with pytest.raises(InputError, match="by name, not to an instance"):
            run(Program(1), GaussianBackend(), cutoff=7)

    @pytest.mark.parametrize(
        ("call", "match"),
        [
            (lambda: register("gaussian", GaussianBackend), "already registered"),
            (lambda: register("", GaussianBackend), "non-empty string"),
            (lambda: unregister("nobody"), "no backend named"),
            (lambda: reg.create("nobody"), "unknown backend"),
            (lambda: select_backend("program"), "Program"),  # type: ignore[arg-type]
        ],
    )
    def test_invalid(self, call, match):
        """A name already registered or empty, an unknown name, and something that is not a program raise
        InputError naming the problem."""
        with pytest.raises(InputError, match=match):
            call()


class TestCapabilities:
    def test_missing_names_the_first_gap(self):
        """Capabilities.missing returns None for a program within them, and otherwise the first gap: too many modes,
        feed-forward, an operation, or a measurement to sample."""
        caps = Capabilities(frozenset({"S", "Homodyne"}), sampled=frozenset(), feedforward=False, max_modes=2)
        assert caps.missing(Program(2) >> op("S", 0, r=0.1) >> op("Homodyne", 1, outcome=0.0)) is None
        assert caps.missing(Program(3)) == "hold 3 modes at once (at most 2)"
        assert caps.missing(Program(1) >> op("R", 0, theta=0.1)).startswith("run operation 0 (R)")
        assert caps.missing(Program(1) >> op("Homodyne", 0)) == "sample operation 0 (Homodyne): give its outcome"
        ff = Program(2) >> op("Homodyne", 0, outcome=0.0, label="m") >> op("S", 1, r=0.1 * ref("m"))
        assert caps.missing(ff) == "run feed-forward"


# ------------------------------------------------------------------------------- outcome policy
def heralding() -> Program:
    """One half of S2(0.5) measured in x (label "a"), the other in p (label "b")."""
    return (
        Program(2)
        >> op("S2", (0, 1), r=0.5)
        >> op("Homodyne", 0, phi=0.0, label="a")
        >> op("Homodyne", 1, phi=math.pi / 2, label="b")
    )


class TestOutcomePolicy:
    def test_mapping_equals_outcomes_written_in_the_program(self):
        """outcomes={label: value} gives the result of the same program with those outcomes written in it, on every
        backend, and the outcomes are flagged as post-selected."""
        given = heralding().ops
        written = Program(2, [given[0], op("Homodyne", 0, outcome=0.3, label="a"), given[2]])
        for backend in (GaussianBackend(), FockBackend(24)):
            a = backend.run(heralding(), rng=np.random.default_rng(1), outcomes={"a": 0.3})
            b = backend.run(written, rng=np.random.default_rng(1))
            assert a.outcome_values() == b.outcome_values() and a.outcome("a").postselected
            assert a.outcome("a").density == b.outcome("a").density

    def test_zero_branch_closed_form(self):
        """outcomes="zero" sets every outcome to 0: after x = 0 on one half of S2(r) the other half has mean 0 and
        variances 1/(2 cosh 2r) and cosh(2r)/2."""
        r = 0.5
        program = Program(2) >> op("S2", (0, 1), r=r) >> op("Homodyne", 0, label="a")
        res = run(program, outcomes="zero")
        assert res.outcome("a").value == 0.0 and np.allclose(res.state.mean, 0.0, rtol=0, atol=1e-15)
        assert np.allclose(
            res.state.cov, np.diag([1 / (2 * math.cosh(2 * r)), math.cosh(2 * r) / 2]), rtol=0, atol=1e-14
        )
        # every unfixed measurement, whatever its kind
        both = run(heralding() >> op("Vacuum", 0) >> op("Heterodyne", 0), outcomes="zero")
        assert [o.value for o in both.outcomes] == [0.0, 0.0, 0j]

    def test_a_given_heterodyne_outcome_makes_the_fock_backend_eligible(self):
        """With a Kerr gate only the Fock backend can run the program; it cannot sample a heterodyne, but can run it
        when the outcome is given at run time."""
        program = Program(2) >> op("Kerr", 0, kappa=0.1) >> op("Heterodyne", 1, label="h")
        with pytest.raises(InputError, match="fock cannot sample operation 1"):
            select_backend(program)
        assert isinstance(select_backend(program, outcomes={"h": 0.1j}, cutoff=6), FockBackend)
        assert run(program, outcomes={"h": 0.1j}, cutoff=6).outcome("h").value == 0.1j

    @pytest.mark.parametrize(
        ("program", "outcomes", "match"),
        [
            (heralding(), {"c": 0.0}, "no measurement labelled \\['c'\\]"),
            (Program(1) >> op("Homodyne", 0, outcome=0.1, label="a"), {"a": 0.2}, "already fixes its outcome"),
            (heralding(), "one", "mapping"),
            (heralding(), [0.1], "mapping"),
            (heralding(), {"a": 1j}, "real number"),
            (Program(1) >> op("PNR", 0, label="n"), {"n": 1.5}, "integer"),
        ],
    )
    def test_invalid(self, program, outcomes, match):
        """An unknown label, an outcome the program already fixes, a policy of the wrong type and a value the
        measurement does not accept raise InputError naming the problem."""
        with pytest.raises(InputError, match=match):
            with_outcomes(program, outcomes)


# ------------------------------------------------------------------------------- shots
def five_sigma(draws: np.ndarray, mean: float, var: float) -> None:
    """Sample mean and variance of Gaussian draws within five standard errors of the exact values."""
    n = draws.size
    assert abs(draws.mean() - mean) < 5 * math.sqrt(var / n)
    assert abs(draws.var(ddof=1) / var - 1) < 5 * math.sqrt(2 / (n - 1))


class TestShots:
    def test_homodyne_statistics_on_both_backends(self):
        """2000 shots (Gaussian) and 800 shots (Fock) of a homodyne at φ = 0.3 of a squeezed vacuum r = 0.4 have the
        exact mean 0 and variance (cos²φ e^{−2r} + sin²φ e^{2r})/2 within 5σ."""
        program = Program(1) >> op("Squeezed", 0, r=0.4) >> op("Homodyne", 0, phi=0.3, label="q")
        var = (math.cos(0.3) ** 2 * math.exp(-0.8) + math.sin(0.3) ** 2 * math.exp(0.8)) / 2
        gauss = run(program, rng=np.random.default_rng(11), shots=2000)
        assert isinstance(gauss, Shots) and len(gauss) == 2000 and gauss.backend == "gaussian[qassian]"
        five_sigma(gauss.values("q"), 0.0, var)
        fock = run(program, "fock", rng=np.random.default_rng(12), shots=800, cutoff=24)
        five_sigma(fock.values("q"), 0.0, var)

    def test_heterodyne_values_are_complex(self):
        """Heterodyne of the coherent state |0.4 − 0.3i⟩: 2000 complex outcomes whose real and imaginary parts have
        means 0.4 and −0.3 and variance 1/2 within 5σ (the Husimi function of a coherent state)."""
        program = Program(1) >> op("Coherent", 0, alpha=0.4 - 0.3j) >> op("Heterodyne", 0, label="h")
        values = run(program, rng=np.random.default_rng(13), shots=2000).values("h")
        assert values.dtype == complex
        five_sigma(values.real, 0.4, 0.5)
        five_sigma(values.imag, -0.3, 0.5)

    def test_unit_gain_teleportation_with_feed_forward(self):
        """2000 shots of unit-gain teleportation of a coherent state through S2(0.5), each with its own sampled
        outcomes and corrections, then a homodyne of x on the output: mean Re(α)√2 and variance 1/2 + e^{−1}
        within 5σ."""
        alpha, r = 0.3 + 0.1j, 0.5
        program = (
            Program(3)
            >> op("Coherent", 0, alpha=alpha)
            >> op("S2", (1, 2), r=r)
            >> op("BS", (0, 1), theta=math.pi / 4)
            >> op("Homodyne", 1, phi=0.0, label="u")
            >> op("Homodyne", 0, phi=math.pi / 2, label="v")
            >> op("X", 2, s=math.sqrt(2) * ref("u"))
            >> op("Z", 2, t=math.sqrt(2) * ref("v"))
            >> op("Homodyne", 2, phi=0.0, label="out")
        )
        shots = run(program, rng=np.random.default_rng(14), shots=2000)
        five_sigma(shots.values("out"), math.sqrt(2) * alpha.real, 0.5 + math.exp(-2 * r))

    def test_kept_states_and_reproducibility(self):
        """keep_states keeps one state per shot (here all equal to |tanh(r) α⟩ whatever the outcomes); the same seed
        gives the same outcomes; log_density is the sum of the log densities of each shot; a measurement can be
        found by label or by operation index."""
        r, alpha = 0.6, 0.5 + 0.2j
        program = (
            Program(3)
            >> op("Coherent", 0, alpha=alpha)
            >> op("S2", (1, 2), r=r)
            >> op("BS", (0, 1), theta=math.pi / 4)
            >> op("Homodyne", 1, phi=0.0, label="u")
            >> op("Homodyne", 0, phi=math.pi / 2, label="v")
            >> op("X", 2, s=math.tanh(r) * math.sqrt(2) * ref("u"))
            >> op("Z", 2, t=math.tanh(r) * math.sqrt(2) * ref("v"))
        )
        a = run(program, rng=np.random.default_rng(3), shots=5, keep_states=True)
        b = run(program, rng=np.random.default_rng(3), shots=5)
        expected = GaussianState.coherent(math.tanh(r) * alpha)
        assert len(a.states) == 5 and all(st.isclose(expected, 1e-12) for st in a.states) and b.states is None
        assert np.array_equal(a.values("u"), b.values("u")) and len(set(a.values("u"))) == 5
        assert np.array_equal(a.values("u"), a.values(3))
        logs = np.log(a.densities("u")) + np.log(a.densities("v"))
        assert np.allclose(a.log_density, logs, rtol=1e-14)

    def test_post_selected_shots_repeat(self):
        """A program whose outcomes are all given needs no generator, and its shots are identical."""
        program = Program(1) >> op("Squeezed", 0, r=0.2) >> op("Homodyne", 0, label="q")
        shots = run(program, shots=3, outcomes={"q": 0.25})
        assert np.array_equal(shots.values("q"), [0.25, 0.25, 0.25]) and len(set(shots.densities("q"))) == 1

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"shots": 0}, "positive integer"),
            ({"shots": -2}, "positive integer"),
            ({"shots": 1.5}, "positive integer"),
            ({"shots": True}, "positive integer"),
            ({"keep_states": True}, "give shots=N"),
        ],
    )
    def test_invalid(self, kwargs, match):
        """Shots that are not a positive integer, and keep_states without shots, raise InputError."""
        with pytest.raises(InputError, match=match):
            run(Program(1) >> op("Squeezed", 0, r=0.1), **kwargs)

    def test_unknown_measurement(self):
        """Asking Shots for a measurement the program does not have raises InputError listing the measurements."""
        shots = run(Program(1) >> op("Homodyne", 0, label="q"), rng=np.random.default_rng(0), shots=2)
        with pytest.raises(InputError, match="measurements: \\['q'\\]"):
            shots.values("p")


# ------------------------------------------------------------------------------- shaped local oscillator
LO = np.array([0.6, 0.8j * np.exp(0.3j)])


def lo_program(phi=0.3, outcome=0.2, efficiency=1.0, electronic=0.0) -> Program:
    """Mode 2 entangled with modes 0 and 1; a HomodyneLO on modes (0, 1)."""
    return (
        Program(3)
        >> op("S2", (0, 2), r=0.5)
        >> op("Squeezed", 1, r=0.3)
        >> op("BS", (0, 1), theta=0.4)
        >> op(
            "HomodyneLO",
            (0, 1),
            lo=LO,
            phi=phi,
            efficiency=efficiency,
            electronic=electronic,
            outcome=outcome,
            label="q",
        )
    )


def lo_state() -> GaussianState:
    return ops.beamsplitter(GaussianState.two_mode_squeezed(0.5).tensor(GaussianState.squeezed(0.3)), 0.4, 0.0, (0, 2))


def lo_row(f: np.ndarray, phi: float) -> np.ndarray:
    """The row L of x_{b,φ} over (x_0, …, x_{k−1}, p_0, …, p_{k−1}), from the formula of the module docstring."""
    u, v = f.real, f.imag
    return np.concatenate([u * math.cos(phi) - v * math.sin(phi), v * math.cos(phi) + u * math.sin(phi)])[None, :]


class TestHomodyneLO:
    @pytest.mark.parametrize(("efficiency", "electronic"), [(1.0, 0.0), (0.8, 0.05)])
    def test_equals_general_dyne_with_the_row_written_by_hand(self, efficiency, electronic):
        """The outcome density and the state of the other mode equal those of general_dyne with the row of x_{b,φ}
        derived by hand and the detector noise of a homodyne, on both Gaussian engines (round-off) and, for the ideal
        detector, on the Fock backend at cutoff 16 (truncation error measured: 4.7e-7 on the moments, 4.7e-8 on the
        density; 1.5e-7 and 6e-9 at cutoff 18)."""
        # the state's modes are ordered (0, 2, 1) by lo_state: put them back in register order
        state = lo_state()
        state = GaussianState(state.mean[[0, 2, 1, 3, 5, 4]], state.cov[np.ix_([0, 2, 1, 3, 5, 4], [0, 2, 1, 3, 5, 4])])
        noise = measure.homodyne_noise(efficiency, electronic) * np.eye(1)
        ref_ = measure.general_dyne(state, [0, 1], lo_row(LO, 0.3), noise, outcome=[0.2])
        program = lo_program(efficiency=efficiency, electronic=electronic)
        for backend in (GaussianBackend(), *([GaussianBackend("qttlind")] if HAVE_QTTLIND else [])):
            res = backend.run(program)
            assert res.modes == (2,) and res.state.isclose(ref_.state, 1e-12)
            assert res.outcome("q").density == pytest.approx(ref_.density, rel=1e-12)
        if efficiency < 1:
            return  # the Fock backend's detector model is tested in test_feedforward and test_backends
        fock = FockBackend(16).run(program)
        mean, cov = fock.state.moments()
        assert np.allclose(mean, ref_.state.mean, rtol=0, atol=1e-6) and np.allclose(
            cov, ref_.state.cov, rtol=0, atol=1e-6
        )
        assert fock.outcome("q").density == pytest.approx(ref_.density, rel=1e-7)

    def test_equals_homodyne_lo_on_the_whole_register(self):
        """On a two-mode program whose HomodyneLO covers every mode, the density equals measure.homodyne_lo's."""
        program = (
            Program(2)
            >> op("S2", (0, 1), r=0.4)
            >> op("HomodyneLO", (0, 1), lo=LO, phi=-0.7, efficiency=0.9, outcome=0.5, label="q")
        )
        expected = measure.homodyne_lo(GaussianState.two_mode_squeezed(0.4), LO, -0.7, efficiency=0.9, outcome=0.5)
        res = run(program)
        assert res.state is None and res.modes == ()
        assert res.outcome("q").density == pytest.approx(expected.density, rel=1e-12)

    def test_a_basis_vector_is_a_plain_homodyne(self):
        """With lo = (0, e^{iθ}) the measured mode is b = e^{−iθ} a₁, whose quadrature x_{b,φ} is x_{φ+θ} of mode 1: the
        measurement is a homodyne of mode 1 at angle φ + θ, and mode 0 is discarded."""
        theta = 0.4
        program = Program(3) >> op("S2", (1, 2), r=0.5) >> op("Squeezed", 0, r=0.2)
        lo = program >> op("HomodyneLO", (0, 1), lo=[0.0, np.exp(1j * theta)], phi=0.9, outcome=0.3)
        plain = program >> op("Homodyne", 1, phi=0.9 + theta, outcome=0.3) >> op("Homodyne", 0, outcome=0.0)
        a, b = run(lo), run(plain)
        assert a.modes == b.modes == (2,) and a.state.isclose(b.state, 1e-12)
        assert a.outcomes[0].density == pytest.approx(b.outcomes[0].density, rel=1e-12)

    def test_sampled_statistics(self):
        """2000 sampled outcomes have the exact mean L d and variance L V Lᵀ of the measured quadrature within 5σ."""
        state = lo_state()
        state = GaussianState(state.mean[[0, 2, 1, 3, 5, 4]], state.cov[np.ix_([0, 2, 1, 3, 5, 4], [0, 2, 1, 3, 5, 4])])
        L = lo_row(LO, 0.3)
        sub = [0, 1, 3, 4]  # x0, x1, p0, p1
        var = (L @ state.cov[np.ix_(sub, sub)] @ L.T).item()
        program = lo_program(outcome=None)
        draws = run(program, rng=np.random.default_rng(21), shots=2000).values("q")
        five_sigma(draws, (L @ state.mean[sub]).item(), var)

    def test_angle_from_feed_forward_and_json(self):
        """The angle may depend on an earlier outcome (it is evaluated before the measurement), and the program with
        its complex mode function survives JSON."""
        program = (
            Program(3)
            >> op("S2", (0, 2), r=0.5)
            >> op("Homodyne", 2, outcome=0.4, label="m")
            >> op("HomodyneLO", (0, 1), lo=LO, phi=0.5 * ref("m"), outcome=0.1, label="q")
        )
        fixed = (
            Program(3)
            >> op("S2", (0, 2), r=0.5)
            >> op("Homodyne", 2, outcome=0.4, label="m")
            >> op("HomodyneLO", (0, 1), lo=LO, phi=0.2, outcome=0.1, label="q")
        )
        assert run(program).outcome("q").density == pytest.approx(run(fixed).outcome("q").density, rel=1e-14)
        assert Program.from_json(program.to_json()) == program
