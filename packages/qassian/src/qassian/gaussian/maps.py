"""The exact Gaussian map of a program with homodyne measurements and affine feed-forward (roadmap S17).

A Gaussian measurement-based computation is, averaged over its outcomes, a Gaussian channel from its
input modes to its output modes (decision D18). :func:`program_map` computes that channel exactly,
at any squeezing, together with the noise each preparation, channel and detector adds.

**Method** (Heisenberg picture with classical variables). Every quadrature is written as an affine
combination of independent variables: the quadratures of the input modes, and noise variables of
variance ``½`` (the vacuum's), two per preparation and per noisy channel, one per noisy detector. In
time order:

* a preparation of a Gaussian state ``(μ, V)`` puts ``q, p = μ + L v`` on its mode, with ``v`` two new
  noise variables and ``L = (2V)^{1/2}``, so that ``L (I/2) Lᵀ = V``; a mode that is neither an
  input nor prepared starts in vacuum the same way;
* a gate ``S`` maps the rows of its modes, ``x → S x``; a shift adds its constant;
* a channel ``(X, Y)`` maps ``x → X x`` and adds ``(2Y)^{1/2} v``;
* a homodyne measurement of ``x_φ = cos φ q + sin φ p`` records the outcome
  ``m = x_φ + (2 n)^{1/2} v``, ``n`` the variance its detector adds
  (:func:`~qassian.gaussian.measure.homodyne_noise`), and retires the mode;
* a shift ``X(s)``, ``Z(t)`` whose parameter is an affine expression of outcomes adds that
  combination of the outcomes' rows.

Replacing each outcome by the operator it measures is the deferred-measurement principle: a shift
controlled by a measured quadrature commutes with everything that happens later to the other modes,
and the measured mode is never touched again, so averaging over outcomes gives the same output as
the unitary controlled shift followed by tracing the measured mode out. At the end the output rows
are ``x_out = X x_in + B v + d``; with independent noise variables of variance ``½``, the channel is
``(X, Y = B Bᵀ/2, d)``, and the columns of ``B`` that come from one step give that step's share
``Y_k = B_k B_kᵀ/2``, so ``Σ_k Y_k = Y`` exactly.

The map is that of the *averaged* output. For one fixed set of outcomes the output state is a
different Gaussian state (its mean moves with the outcomes when the corrections are imperfect); the
tests compare with both.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..core import conventions as cv
from ..core import linalg as la
from ..core._types import FloatArray
from ..errors import InputError
from ..ir import Op, Poly, Program, Ref
from .channels import GaussianChannel
from .ledger import NoiseLedger
from .measure import homodyne_noise
from .program_ops import op_alpha, op_channel, op_state, op_symplectic
from .states import GaussianState

__all__ = ["GaussianMap", "NoiseShare", "program_map"]

_GATES = ("R", "S", "P", "F", "BS", "S2", "CZ", "CX", "Interferometer", "Symplectic")
_SHIFTS = ("D", "X", "Z")
_PREPARE = ("Vacuum", "Coherent", "Squeezed", "Thermal")
_CHANNELS = ("Loss", "Amplifier", "AdditiveNoise")


@dataclass(frozen=True)
class NoiseShare:
    """The noise one step of a program adds to the output, carried to the output (``Y_k``)."""

    step: int
    component: str
    kind: str
    cov: FloatArray


@dataclass(frozen=True)
class GaussianMap:
    """``x_out = X x_in + d`` plus Gaussian noise of covariance ``Y``, averaged over the outcomes.

    ``X`` is ``2|O| x 2|I|`` in the xxpp order of ``inputs`` and ``outputs``; ``shares`` split ``Y``
    by the step that adds the noise and sum to it exactly.
    """

    X: FloatArray
    Y: FloatArray
    d: FloatArray
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    shares: tuple[NoiseShare, ...]

    def channel(self) -> GaussianChannel:
        """The map as a :class:`GaussianChannel` (as many inputs as outputs).

        Raises
        ------
        InputError
            The numbers of input and output modes differ.
        """
        if len(self.inputs) != len(self.outputs):
            raise InputError(
                f"a channel needs as many inputs as outputs, got {len(self.inputs)} and {len(self.outputs)}"
            )
        return GaussianChannel(self.X, self.Y, self.d)

    def apply(self, state: GaussianState) -> GaussianState:
        """The averaged output state for the input ``state`` (on the input modes, in their order).

        Parameters
        ----------
        state
            State of the input modes.

        Raises
        ------
        InputError
            ``state`` does not have one mode per input.
        """
        if state.num_modes != len(self.inputs):
            raise InputError(f"the map takes {len(self.inputs)} input modes, got a {state.num_modes}-mode state")
        V = self.X @ state.cov @ self.X.T + self.Y
        return GaussianState(self.X @ state.mean + self.d, (V + V.T) / 2)

    def ledger(self, state: GaussianState) -> NoiseLedger:
        """A :class:`NoiseLedger` of the output: the step ``program`` (``X`` and ``d``, no noise), then each share.

        Parameters
        ----------
        state
            State of the input modes.

        Raises
        ------
        InputError
            The numbers of input and output modes differ, or ``state`` does not match them.
        """
        ledger = NoiseLedger.start(state).channel(
            GaussianChannel(self.X, np.zeros_like(self.Y), self.d), component="program", kind="signal"
        )
        M = len(self.outputs)
        for s in self.shares:
            ledger = ledger.channel(GaussianChannel(np.eye(2 * M), s.cov), component=s.component, kind=s.kind)
        return ledger


class _Tracker:
    """Rows of every quadrature over the variables (inputs first, then noise), with their constants."""

    def __init__(self, M: int, inputs: Sequence[int]):
        self.M = M
        self.n_in = 2 * len(inputs)
        self.rows = np.zeros((2 * M, self.n_in))
        self.const = np.zeros(2 * M)
        self.noise_owner: list[int] = []  # step that created each noise variable
        for k, m in enumerate(inputs):
            self.rows[m, k] = 1.0
            self.rows[M + m, len(inputs) + k] = 1.0

    def new_noise(self, count: int, step: int) -> np.ndarray:
        """``count`` new noise columns (variance ½), as an identity block on them."""
        self.rows = np.hstack([self.rows, np.zeros((2 * self.M, count))])
        self.noise_owner += [step] * count
        return np.eye(self.rows.shape[1])[-count:]

    def width(self) -> int:
        return int(self.rows.shape[1])

    def pad(self, row: np.ndarray) -> np.ndarray:
        return np.concatenate([row, np.zeros(self.width() - row.size)])

    def idx(self, modes: Sequence[int]) -> list[int]:
        return [*modes, *(self.M + m for m in modes)]


def program_map(program: Program, inputs: Sequence[int] = ()) -> GaussianMap:
    """The exact Gaussian map of ``program`` from the modes ``inputs`` to the modes left at the end.

    Parameters
    ----------
    program
        Gaussian preparations, gates and channels (``PhaseNoise`` excluded), homodyne measurements, and
        feed-forward that is affine and acts through ``X`` and ``Z`` shifts
        (``Program.feedforward_is_affine``). No free parameters.
    inputs
        Register modes that hold the input; the program must not prepare them before using them.
        Every other mode starts in vacuum unless prepared.

    Returns
    -------
    GaussianMap
        ``X``, ``Y``, ``d`` from ``inputs`` to the modes not measured at the end (in register order),
        and the noise shares by step.

    Raises
    ------
    InputError
        An operation outside this list, non-affine feed-forward, a free parameter, or bad inputs.
    """
    M = program.num_modes
    ins = [int(m) for m in inputs]
    if len(set(ins)) != len(ins) or any(not 0 <= m < M for m in ins):
        raise InputError(f"inputs must be distinct modes among 0 … {M - 1}, got {list(inputs)}")
    if program.parameters:
        raise InputError(f"bind the free parameters {sorted(program.parameters)} first")
    if not program.feedforward_is_affine:
        raise InputError("program_map needs affine feed-forward through X and Z shifts")
    t = _Tracker(M, ins)
    for m in range(M):
        if m not in ins:
            _prepare(t, m, GaussianState.vacuum(1), step=-1)
    outcomes: dict[str, tuple[np.ndarray, float]] = {}
    live = set(range(M))
    for k, o in enumerate(program.ops):
        _step(t, o, k, outcomes, live)
    return _result(t, ins, sorted(live), program)


def _prepare(t: _Tracker, mode: int, state: GaussianState, step: int) -> None:
    v = t.new_noise(2, step)
    L = la.sqrtm_psd(2 * state.cov)
    t.rows[[mode, t.M + mode]] = L @ v
    t.const[[mode, t.M + mode]] = state.mean


def _value(t: _Tracker, v: Poly, outcomes: dict[str, tuple[np.ndarray, float]]) -> tuple[np.ndarray, float]:
    """An affine expression of outcomes as ``(row over the variables, constant)``."""
    row, c = np.zeros(t.width()), v.constant
    for mono, coeff in v.terms:
        if mono:
            ((ref, _),) = mono
            r_row, r_c = outcomes[_key(ref)]
            row, c = row + coeff * t.pad(r_row), c + coeff * r_c
    return row, c


def _key(ref: Ref) -> str:
    return f"{ref.label}.{ref.quadrature}" if ref.quadrature else ref.label


def _step(t: _Tracker, o: Op, k: int, outcomes: dict[str, tuple[np.ndarray, float]], live: set[int]) -> None:
    """Apply operation ``o`` (step ``k``) to the rows."""
    if o.kind == "prepare":
        if o.name not in _PREPARE:
            raise InputError(f"operation {k} ({o.name}) is not Gaussian")
        _prepare(t, o.modes[0], op_state(o), step=k)
        live.add(o.modes[0])
    elif o.name in _SHIFTS:
        m = o.modes[0]
        if o.references:
            param = "s" if o.name == "X" else "t"
            row, c = _value(t, o.params[param], outcomes)
            row_index = m if o.name == "X" else t.M + m
            t.rows[row_index] += row
            t.const[row_index] += c
        else:
            dq, dp = cv.shift_from_alpha(op_alpha(o))
            t.const[m] += dq
            t.const[t.M + m] += dp
    elif o.name in _GATES:
        i = t.idx(o.modes)
        S = op_symplectic(o)
        t.rows[i], t.const[i] = S @ t.rows[i], S @ t.const[i]
    elif o.name in _CHANNELS:
        i = t.idx(o.modes)
        ch = op_channel(o)
        t.rows[i], t.const[i] = ch.X @ t.rows[i], ch.X @ t.const[i] + ch.c
        if np.any(ch.Y):
            v = t.new_noise(2 * len(o.modes), k)
            t.rows[i] += la.sqrtm_psd(2 * ch.Y) @ v
    elif o.name == "Homodyne":
        if o.params["outcome"] is not None:
            raise InputError(f"operation {k} fixes its outcome: the map averages over outcomes, it cannot post-select")
        m, phi = o.modes[0], float(o.params["phi"])
        row = math.cos(phi) * t.rows[m] + math.sin(phi) * t.rows[t.M + m]
        c = math.cos(phi) * t.const[m] + math.sin(phi) * t.const[t.M + m]
        noise = homodyne_noise(o.params["efficiency"], o.params["electronic"])
        if noise > 0:
            v = t.new_noise(1, k)[0]  # widens every row first
            row = t.pad(row) + math.sqrt(2 * noise) * v
        outcomes[o.label or f"#{k}"] = (row.copy(), float(c))
        live.discard(m)
    else:
        raise InputError(f"operation {k} ({o.name}) is not supported by program_map")


def _result(t: _Tracker, ins: list[int], outs: list[int], program: Program) -> GaussianMap:
    rows_out = t.rows[t.idx(outs)]
    X = rows_out[:, : t.n_in]  # columns: q then p of the inputs, as the tracker was started
    B = rows_out[:, t.n_in :]
    owners = np.array(t.noise_owner, dtype=int)
    shares = []
    for step in sorted(set(t.noise_owner)):
        Bk = B[:, owners == step]
        cov = Bk @ Bk.T / 2
        if np.any(cov):
            if step < 0:
                component, kind = "initial vacuum", "vacuum"
            else:
                o = program.ops[step]
                component = o.component or f"{o.name} (op {step})"
                kind = o.noise_kind or ("measurement" if o.kind == "measure" else o.kind)
            shares.append(NoiseShare(step, component, kind, (cov + cov.T) / 2))
    Y = B @ B.T / 2
    return GaussianMap(X, (Y + Y.T) / 2, t.const[t.idx(outs)], tuple(ins), tuple(outs), tuple(shares))
