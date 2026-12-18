"""What every backend promises: :class:`Backend`, the :class:`Capabilities` it declares (decision
D12), and the :class:`Result` of a run.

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
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

import numpy as np

from ..core import conventions as cv
from ..errors import InputError
from ..gaussian import GaussianState, NoiseLedger
from ..gaussian import symplectic as sy
from ..ir import Op, Program, Ref
from ..qubit import DensityMatrix, StabilizerState, StateVector
from ..qubit.gates import quarter_turns

if TYPE_CHECKING:  # the Fock backend imports this module
    from .fock import FockState

__all__ = [
    "Backend",
    "Capabilities",
    "Outcome",
    "OutcomePolicy",
    "Result",
    "Shots",
    "check_runnable",
    "labelled_values",
    "lo_steps",
    "require_rng",
    "resolve",
    "with_outcomes",
]

#: Outcomes chosen at run time: ``None`` (sample what the program does not fix), ``{label: value}``
#: (post-select those measurements), or ``"zero"`` (every outcome the program does not fix is 0).
OutcomePolicy = Mapping[str, float | complex | int] | Literal["zero"] | None


@dataclass(frozen=True)
class Capabilities:
    """What a backend can run (decision D12).

    Parameters
    ----------
    operations
        Operation names it runs.
    sampled
        Measurement names whose outcome it can sample (the others must be given).
    feedforward
        Whether it evaluates parameters that depend on earlier outcomes.
    max_modes
        The most modes it can hold at once (:func:`most_live_modes`; ``None``: no limit of its own).
    clifford_only
        Whether the angles of rotations, preparations and measurements must be multiples of ``π/2``.
    """

    operations: frozenset[str]
    sampled: frozenset[str]
    feedforward: bool = True
    max_modes: int | None = None
    clifford_only: bool = False

    def missing(self, program: Program) -> str | None:
        """The first thing ``program`` needs and this backend lacks, as a phrase completing "cannot …",
        or ``None`` if it can run the program.

        Parameters
        ----------
        program
            The program.
        """
        if self.max_modes is not None and (held := most_live_modes(program)) > self.max_modes:
            return f"hold {held} modes at once (at most {self.max_modes})"
        if program.has_feedforward and not self.feedforward:
            return "run feed-forward"
        for k, o in enumerate(program.ops):
            if o.name not in self.operations:
                return f"run operation {k} ({o.name}); it supports {sorted(self.operations)}"
            if o.kind == "measure" and o.params.get("outcome") is None and o.name not in self.sampled:
                return f"sample operation {k} ({o.name}): give its outcome"
            if self.clifford_only and (angle := non_clifford_angle(o)) is not None:
                return f"run operation {k} ({o.name}): its angle {angle:.6g} is not a multiple of π/2"
        return None


def non_clifford_angle(o: Op) -> float | None:
    """The angle of a qubit operation when it is a number but not a multiple of ``π/2``, else ``None``.

    Parameters
    ----------
    o
        A qubit operation; an angle that is still an expression of outcomes gives ``None``.
    """
    angle = o.params.get("theta", o.params.get("angle"))
    if isinstance(angle, (int, float)) and quarter_turns(angle) is None:
        return float(angle)
    return None


def most_live_modes(program: Program) -> int:
    """The largest number of modes ``program`` holds at once.

    A mode is held from the first operation that uses it until its measurement (and again from a new
    preparation). The modes that no operation uses belong to the final state, so they are held at the
    end.

    Parameters
    ----------
    program
        The program.
    """
    live: set[int] = set()
    used: set[int] = set()
    most = 0
    for o in program.ops:
        live |= set(o.modes)
        used |= live
        most = max(most, len(live))
        if o.kind == "measure":
            live -= set(o.modes)
    return max(most, len(live) + program.num_modes - len(used))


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

    ``state`` is a :class:`~qassian.gaussian.GaussianState` (Gaussian backends), a
    :class:`~qassian.backends.fock.FockState`, or a qubit :class:`~qassian.qubit.StateVector`,
    :class:`~qassian.qubit.DensityMatrix` or :class:`~qassian.qubit.StabilizerState`, on the program
    modes (or qubits) listed in ``modes``, or ``None`` when every mode was measured. ``ledger`` is the
    noise ledger when the backend keeps one. ``log_density`` is the sum of the log densities of all
    outcomes (``0`` without measurements).
    """

    state: GaussianState | FockState | StateVector | DensityMatrix | StabilizerState | None
    modes: tuple[int, ...]
    outcomes: tuple[Outcome, ...] = ()
    backend: str = ""
    ledger: NoiseLedger | None = None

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


@dataclass(frozen=True)
class Shots:
    """The results of running one program many times (``run(program, ..., shots=N)``).

    Every shot has the same measurements, in program order; :meth:`values` gives one of them across the
    shots. Final states are kept only on request: with sampled outcomes and feed-forward they can differ
    from shot to shot.

    Parameters
    ----------
    records
        ``records[i]``: the outcomes of shot ``i``.
    backend
        Name of the backend that ran them.
    states
        Final state of each shot, when kept.
    """

    records: tuple[tuple[Outcome, ...], ...]
    backend: str = ""
    states: tuple[GaussianState | FockState | StateVector | DensityMatrix | StabilizerState | None, ...] | None = None

    def __len__(self) -> int:
        return len(self.records)

    def _column(self, key: str | int) -> list[Outcome]:
        first = self.records[0] if self.records else ()
        for j, o in enumerate(first):
            if (isinstance(key, str) and o.label == key) or (not isinstance(key, str) and o.op_index == key):
                return [shot[j] for shot in self.records]
        known = [o.label or o.op_index for o in first]
        raise InputError(f"no measurement {key!r} in these shots; measurements: {known}")

    def values(self, key: str | int) -> np.ndarray:
        """The outcome of one measurement in every shot (complex for heterodyne).

        Parameters
        ----------
        key
            The measurement's label, or the index of its operation in the program.
        """
        column = [o.value for o in self._column(key)]
        return np.array(column, dtype=complex if any(isinstance(v, complex) for v in column) else float)

    def densities(self, key: str | int) -> np.ndarray:
        """The probability density of one measurement's outcome in every shot.

        Parameters
        ----------
        key
            The measurement's label, or the index of its operation in the program.
        """
        return np.array([o.density for o in self._column(key)])

    @property
    def log_density(self) -> np.ndarray:
        """``Σ log p`` over the outcomes of each shot."""
        return np.array([Result(None, (), shot).log_density for shot in self.records])


@runtime_checkable
class Backend(Protocol):
    """A simulator for :class:`~qassian.ir.Program`."""

    name: str

    @property
    def capabilities(self) -> Capabilities:
        """What this backend can run."""
        ...

    def check(self, program: Program, outcomes: OutcomePolicy = None) -> None:
        """Raise ``InputError`` naming the first thing in ``program`` this backend cannot do."""
        ...

    def run(self, program: Program, rng: np.random.Generator | None = None, outcomes: OutcomePolicy = None) -> Result:
        """Execute ``program`` from the vacuum."""
        ...


def check_runnable(program: Program, capabilities: Capabilities, backend: str) -> None:
    """Common checks before a run: a :class:`Program`, bound, within the backend's capabilities.

    Parameters
    ----------
    program
        The program.
    capabilities
        What the backend can run.
    backend
        Its name, for messages.
    """
    if not isinstance(program, Program):
        raise InputError(f"expected a qassian.ir.Program, got {type(program).__name__}")
    if not program.is_bound:
        raise InputError(f"program has free parameters {sorted(program.parameters)}: bind them first")
    missing = capabilities.missing(program)
    if missing:
        raise InputError(f"{backend} cannot {missing}")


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


def with_outcomes(program: Program, outcomes: OutcomePolicy) -> Program:
    """``program`` with the measurement outcomes chosen at run time written into it.

    ``None`` leaves it unchanged. A mapping ``{label: value}`` post-selects the labelled measurements;
    ``"zero"`` sets every outcome the program does not fix to 0 (the "zero branch", the ideal reference
    of measurement-based computing). A measurement whose outcome the program already fixes cannot be
    given another one.

    Parameters
    ----------
    program
        The program.
    outcomes
        The policy.

    Raises
    ------
    InputError
        For an unknown label, an outcome given twice, a value the measurement does not accept, or a
        policy of the wrong type.
    """
    if outcomes is None:
        return program
    chosen: dict[int, float | complex | int]  # operation index -> outcome
    if isinstance(outcomes, str):
        if outcomes != "zero":
            raise InputError(f"outcomes must be a mapping {{label: value}}, 'zero' or None, got {outcomes!r}")
        chosen = {k: 0 for k, o in enumerate(program.ops) if o.kind == "measure" and o.params["outcome"] is None}
    elif isinstance(outcomes, Mapping):
        unknown = set(outcomes) - set(program.labels)
        if unknown:
            raise InputError(f"no measurement labelled {sorted(unknown)}; labels: {list(program.labels)}")
        chosen = {}
        for k, o in enumerate(program.ops):
            if o.kind == "measure" and o.label in outcomes:
                if o.params["outcome"] is not None:
                    raise InputError(
                        f"operation {k} ({o.name}) already fixes its outcome; it cannot be given at run time"
                    )
                chosen[k] = outcomes[o.label]
    else:
        raise InputError(f"outcomes must be a mapping {{label: value}}, 'zero' or None, got {type(outcomes).__name__}")
    ops = [
        Op(o.name, {**o.params, "outcome": chosen[k]}, o.modes, o.component, o.noise_kind, o.label)
        if k in chosen
        else o
        for k, o in enumerate(program.ops)
    ]
    return Program(program.modes, ops, program.name)


def lo_steps(o: Op) -> tuple[Op, Op]:
    """A ``HomodyneLO`` as two operations every backend already runs: the interferometer ``U†`` that
    makes the measured mode ``b = Σ_j conj(f_j) a_j`` the first of its modes (``U`` from
    :func:`~qassian.gaussian.symplectic.complete_basis`), then a ``Homodyne`` of that first mode with
    the same angle, detector and outcome. The other modes of the operation are then discarded by the
    backend: the detector absorbs the whole beam.

    Parameters
    ----------
    o
        A ``HomodyneLO`` op.
    """
    p = o.params
    U = sy.complete_basis(p["lo"])
    turn = Op("Interferometer", {"U": U.conj().T}, o.modes)
    detect = {k: p[k] for k in ("phi", "efficiency", "electronic", "outcome")}
    return turn, Op("Homodyne", detect, (o.modes[0],), label=o.label)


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
