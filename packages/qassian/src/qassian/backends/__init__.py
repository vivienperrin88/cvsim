"""Backends (layer 4): run :class:`~qassian.ir.Program` objects.

* :class:`GaussianBackend` — ``engine="qassian"`` (default) or ``"qttlind"``: the backend switch of
  decision D2, same programs and same :class:`Result` on either engine;
* :class:`FockBackend` — dense density matrices with a photon cutoff: every operation, Gaussian or
  not;
* :class:`StateVectorBackend`, :class:`DensityMatrixBackend` and :class:`StabilizerBackend` — qubit
  programs (operations ``q…``, roadmap Q1 and Q4), on pure states, on mixed states with channels, or
  on stabiliser states of any size for Clifford programs;
* :mod:`.registry` — the backends by name, with the :class:`Capabilities` each declares
  (decision D12); :func:`select_backend` / :func:`run` choose the first, in order of priority, that
  can run a program: the Gaussian backend when possible, the Fock backend otherwise; for a qubit
  program, the state vector when possible, then the density matrix, then the stabiliser state.
* :func:`run` — one run (a :class:`Result`) or ``shots`` runs (:class:`Shots`), with outcomes chosen at
  run time (``outcomes={label: value}`` or ``"zero"``, :func:`with_outcomes`).
* :func:`labelled_values` / :func:`resolve` — feed-forward: the values expressions see for each
  labelled outcome, and an operation with its expressions evaluated (used by every backend).

This is the only subpackage that may import qttlind (``qassian._layers.QTTLIND_ALLOWED``).
"""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np

from ..errors import InputError
from ..ir import Program
from . import registry
from .base import (
    Backend,
    Capabilities,
    Outcome,
    OutcomePolicy,
    Result,
    Shots,
    check_runnable,
    labelled_values,
    lo_steps,
    require_rng,
    resolve,
    with_outcomes,
)
from .fock import FockBackend, FockState
from .gaussian import GaussianBackend
from .qubit import DensityMatrixBackend, StabilizerBackend, StateVectorBackend
from .registry import available, register, registered, unregister

__all__ = [
    "Backend",
    "Capabilities",
    "DensityMatrixBackend",
    "FockBackend",
    "FockState",
    "GaussianBackend",
    "Outcome",
    "OutcomePolicy",
    "Result",
    "Shots",
    "StabilizerBackend",
    "StateVectorBackend",
    "available",
    "check_runnable",
    "labelled_values",
    "lo_steps",
    "register",
    "registered",
    "require_rng",
    "resolve",
    "run",
    "select_backend",
    "unregister",
    "with_outcomes",
]

register("gaussian", lambda: GaussianBackend("qassian"), priority=10)
if (
    importlib.util.find_spec("qttlind") is not None
):  # pragma: no branch - the other branch is tested in a subprocess (test_execution)
    register("qttlind", lambda: GaussianBackend("qttlind"), priority=20)
register("fock", FockBackend, priority=30, options=("cutoff", "cutoff_tol"))
register("statevector", StateVectorBackend, priority=40)
register("density_matrix", DensityMatrixBackend, priority=50)
register("stabilizer", StabilizerBackend, priority=60)


def select_backend(program: Program, outcomes: OutcomePolicy = None, **options: Any) -> Backend:
    """The backend :func:`run` uses: the first registered one, in order of priority, that can run
    ``program`` (the Gaussian backend when possible, the Fock backend otherwise).

    Parameters
    ----------
    program
        The program.
    outcomes
        Outcomes chosen at run time (see :func:`run`).
    **options
        Backend options, such as ``cutoff`` for the Fock backend.
    """
    return registry.select(program, outcomes, **options)


def run(
    program: Program,
    backend: Backend | str | None = None,
    rng: np.random.Generator | None = None,
    *,
    shots: int | None = None,
    outcomes: OutcomePolicy = None,
    keep_states: bool = False,
    **options: Any,
) -> Result | Shots:
    """Run ``program`` on ``backend``: an instance, a registered name (``"gaussian"``, ``"qttlind"``,
    ``"fock"``, ``"statevector"``, ``"density_matrix"``, ``"stabilizer"``), or ``None`` to choose automatically.

    Parameters
    ----------
    program
        Bound program.
    backend
        Backend or its registered name.
    rng
        Generator for sampled outcomes (shared by the shots, which are therefore independent).
    shots
        ``None`` for one run, which returns a :class:`Result`; a number of runs, which returns
        :class:`Shots` with the outcomes of every run.
    outcomes
        Outcomes chosen at run time: ``{label: value}`` post-selects those measurements, ``"zero"`` sets
        every outcome the program does not fix to 0 (the zero branch), ``None`` samples them.
    keep_states
        With ``shots``, keep the final state of every run.
    **options
        Options of the backend, such as ``cutoff`` for the Fock backend.
    """
    if backend is None:
        chosen = registry.select(program, outcomes, **options)
    elif isinstance(backend, str):
        chosen = registry.create(backend, **options)
    else:
        if options:
            raise InputError(f"options {sorted(options)} apply to a backend given by name, not to an instance")
        chosen = backend
    if shots is None:
        if keep_states:
            raise InputError("keep_states applies to several shots: give shots=N")
        return chosen.run(program, rng=rng, outcomes=outcomes)
    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or shots < 1:
        raise InputError(f"shots must be a positive integer, got {shots!r}")
    results = [chosen.run(program, rng=rng, outcomes=outcomes) for _ in range(int(shots))]
    states = tuple(r.state for r in results) if keep_states else None
    return Shots(tuple(r.outcomes for r in results), chosen.name, states)
