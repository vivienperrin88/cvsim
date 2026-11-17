"""What every backend promises: :class:`Backend` (``check`` and ``run``) and :class:`Result`.

A backend executes a bound :class:`~qassian.ir.Program` from the vacuum. Measurements whose outcome
is given in the program are post-selected; the others are sampled from ``rng`` (required then).
The result holds the state of the modes that are not measured at the end (``modes`` lists them,
in register order), the outcomes and their probability densities, and, when the backend keeps
one, the noise ledger. Feed-forward (decisions D10, D18): every backend records the outcome of each
labelled measurement (:func:`labelled_values`) and, before running an operation whose parameters
depend on outcomes, replaces them by their values (:func:`resolve`). A backend refuses a program it
cannot run *before* running it, with an ``InputError`` naming the first unsupported operation and
its index.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..core import conventions as cv
from ..errors import InputError
from ..ir import Op, Program, Ref

__all__ = ["Backend", "Outcome", "Result", "check_runnable", "labelled_values", "require_rng", "resolve"]


@dataclass(frozen=True)
class Outcome:
    """One measurement: the index of its op in the program, its modes, value, density and label."""

    op_index: int
    name: str
    modes: tuple[int, ...]
    value: float | complex
    density: float
    postselected: bool
    label: str = ""


@dataclass(frozen=True)
class Result:
    """What a run produces.

    ``state`` is a :class:`~qassian.gaussian.GaussianState` (Gaussian backends) or a
    :class:`~qassian.backends.fock.FockState`, on the program modes listed in ``modes``.
    ``log_density`` is the sum of the log densities of all outcomes (``0`` without measurements).
    """

    state: Any
    modes: tuple[int, ...]
    outcomes: tuple[Outcome, ...] = ()
    backend: str = ""
    ledger: Any = None

    @property
    def log_density(self) -> float:
        """``Σ log p`` over the outcomes."""
        return float(sum(math.log(o.density) if o.density > 0 else -math.inf for o in self.outcomes))

    def outcome_values(self) -> list[float | complex]:
        """The measured values, in program order."""
        return [o.value for o in self.outcomes]

    def outcome(self, label: str) -> Outcome:
        """The outcome of the measurement labelled ``label``.

        Parameters
        ----------
        label
            Label given to the measurement op.
        """
        for o in self.outcomes:
            if o.label == label:
                return o
        raise InputError(f"no outcome labelled {label!r}; labels: {[o.label for o in self.outcomes if o.label]}")


@runtime_checkable
class Backend(Protocol):
    """A simulator for :class:`~qassian.ir.Program`."""

    name: str

    def check(self, program: Program) -> None:
        """Raise ``InputError`` naming the first operation this backend cannot run."""
        ...

    def run(self, program: Program, rng: np.random.Generator | None = None) -> Result:
        """Execute ``program`` from the vacuum."""
        ...


def check_runnable(program: Program, supported: Sequence[str], backend: str) -> None:
    """Common checks before a run: a :class:`Program`, bound, with only ``supported`` operations.

    Parameters
    ----------
    program
        The program.
    supported
        Operation names the backend runs.
    backend
        Its name, for messages.
    """
    if not isinstance(program, Program):
        raise InputError(f"expected a qassian.ir.Program, got {type(program).__name__}")
    if not program.is_bound:
        raise InputError(f"program has free parameters {sorted(program.parameters)}: bind them first")
    for k, o in enumerate(program.ops):
        if o.name not in supported:
            raise InputError(f"{backend} cannot run operation {k} ({o.name}); it supports {sorted(supported)}")


def require_rng(program: Program, rng: np.random.Generator | None) -> None:
    """Raise ``InputError`` if ``program`` samples a measurement outcome and no generator is given.

    Parameters
    ----------
    program
        The program about to run.
    rng
        The generator the run will get (``None`` if none).
    """
    if rng is None and any(_sampled(o) for o in program.ops):
        raise InputError("program samples a measurement outcome: pass rng=np.random.default_rng(seed)")


def labelled_values(o: Op, value: float | complex) -> dict[Ref, float]:
    """The values that expressions see for the outcome ``value`` of measurement ``o``.

    Homodyne: the quadrature value; heterodyne: its quadratures ``(√2 Re α, √2 Im α)`` under
    ``Ref(label, "x")`` and ``Ref(label, "p")``; photon counting and clicks: the count. Nothing for an
    unlabelled measurement.

    Parameters
    ----------
    o
        The measurement op.
    value
        Its outcome, as reported in :class:`Outcome`.
    """
    if not o.label:
        return {}
    if o.name == "Heterodyne":
        x, p = cv.shift_from_alpha(complex(value))
        return {Ref(o.label, "x"): x, Ref(o.label, "p"): p}
    return {Ref(o.label): float(value.real if isinstance(value, complex) else value)}


def resolve(o: Op, index: int, values: dict[Ref, float]) -> Op:
    """``o`` with its expressions replaced by their values (``o`` itself if it has none).

    Parameters
    ----------
    o
        Operation about to run.
    index
        Its index in the program, for messages.
    values
        The outcomes recorded so far (:func:`labelled_values`).
    """
    if not o.references:
        return o
    try:
        return o.resolve(values)
    except InputError as err:
        raise InputError(f"operation {index} ({o.name}): feed-forward gives an invalid value: {err}") from err


def _sampled(o: Op) -> bool:
    return o.kind == "measure" and o.params.get("outcome") is None
