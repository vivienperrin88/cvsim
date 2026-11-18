"""Execution model (S13, decision D12): the backend registry and declared capabilities.

The registry is checked against its definition: priority order, choice of the first backend whose
capabilities cover a program, refusals that name what is missing, options passed only to the
backends that accept them, and a backend added by a test and chosen when it is the only one able to
run a program.
"""

from __future__ import annotations

import importlib.util

import pytest

from qassian.backends import (
    Backend,
    Capabilities,
    FockBackend,
    GaussianBackend,
    Result,
    available,
    register,
    registered,
    run,
    select_backend,
    unregister,
)
from qassian.backends import registry as reg
from qassian.errors import InputError
from qassian.gaussian import GaussianState
from qassian.ir import Program, op, ref

HAVE_QTTLIND = importlib.util.find_spec("qttlind") is not None


class VacuumOnly:
    """A test backend: runs programs made only of ``Vacuum`` preparations, and says so in its result."""

    name = "vacuum-only"

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(frozenset({"Vacuum"}), sampled=frozenset())

    def check(self, program: Program) -> None:
        missing = self.capabilities.missing(program)
        if missing:
            raise InputError(f"{self.name} cannot {missing}")

    def run(self, program: Program, rng=None) -> Result:
        self.check(program)
        return Result(GaussianState.vacuum(program.num_modes), tuple(range(program.num_modes)), (), self.name)


class TestRegistry:
    def test_built_in_backends_in_order_of_priority(self):
        """gaussian, then qttlind when installed, then fock; available() gives each one's capabilities."""
        assert registered() == (("gaussian", "qttlind", "fock") if HAVE_QTTLIND else ("gaussian", "fock"))
        caps = available()
        assert list(caps) == list(registered())
        assert "Kerr" in caps["fock"].operations and "Kerr" not in caps["gaussian"].operations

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
        assert caps.missing(Program(3)) == "run 3 modes (at most 2)"
        assert caps.missing(Program(1) >> op("R", 0, theta=0.1)).startswith("run operation 0 (R)")
        assert caps.missing(Program(1) >> op("Homodyne", 0)) == "sample operation 0 (Homodyne): give its outcome"
        ff = Program(2) >> op("Homodyne", 0, outcome=0.0, label="m") >> op("S", 1, r=0.1 * ref("m"))
        assert caps.missing(ff) == "run feed-forward"
