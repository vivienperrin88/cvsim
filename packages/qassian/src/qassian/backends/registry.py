"""The registry of backends (decision D12): names, how to build each backend, and the order of choice.

A backend is registered with a name, a factory and a priority. :func:`select` builds the registered
backends in order of priority (lowest first) and returns the first whose
:class:`~qassian.backends.base.Capabilities` cover the program, so that adding a backend needs one
call to :func:`register` and no change to the dispatcher. Options such as the Fock ``cutoff`` are
passed to the factories that declare them.

The built-in backends are registered by ``qassian.backends``: ``"gaussian"`` (priority 10),
``"qttlind"`` (20, when the optional package is installed) and ``"fock"`` (30). Choosing by an
estimate of the cost, which D12 also foresees, comes with the release phase; the order of priority
gives today's rule, Gaussian when possible and dense Fock otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..errors import InputError
from ..ir import Program
from .base import Backend, Capabilities, OutcomePolicy, with_outcomes

__all__ = ["Registration", "available", "create", "register", "registered", "select", "unregister"]


@dataclass(frozen=True)
class Registration:
    """A registered backend.

    Parameters
    ----------
    name
        Short name, as given to :func:`~qassian.backends.run`.
    factory
        Builds the backend; called with the options of ``options`` that the caller gave.
    priority
        Lower is tried first by :func:`select`.
    options
        Names of the keyword options the factory accepts.
    """

    name: str
    factory: Callable[..., Backend]
    priority: int
    options: tuple[str, ...] = ()


_REGISTRY: dict[str, Registration] = {}


def register(name: str, factory: Callable[..., Backend], *, priority: int = 100, options: tuple[str, ...] = ()) -> None:
    """Add a backend to the registry.

    Parameters
    ----------
    name
        Unique short name.
    factory
        Builds the backend from the options in ``options``.
    priority
        Order of choice for :func:`select`, lowest first.
    options
        Keyword options the factory accepts.

    Raises
    ------
    InputError
        If the name is already registered or not a non-empty string.
    """
    if not isinstance(name, str) or not name:
        raise InputError(f"a backend name must be a non-empty string, got {name!r}")
    if name in _REGISTRY:
        raise InputError(f"a backend named {name!r} is already registered")
    _REGISTRY[name] = Registration(name, factory, int(priority), tuple(options))


def unregister(name: str) -> None:
    """Remove a backend from the registry.

    Parameters
    ----------
    name
        A registered name.
    """
    if name not in _REGISTRY:
        raise InputError(f"no backend named {name!r}; registered: {list(registered())}")
    del _REGISTRY[name]


def registered() -> tuple[str, ...]:
    """The registered names, in order of priority."""
    return tuple(r.name for r in sorted(_REGISTRY.values(), key=lambda r: (r.priority, r.name)))


def create(name: str, **options: Any) -> Backend:
    """Build the backend registered as ``name``.

    Parameters
    ----------
    name
        A registered name.
    **options
        Options the backend accepts (e.g. ``cutoff`` for ``"fock"``).

    Raises
    ------
    InputError
        For an unknown name, or an option the backend does not accept.
    """
    reg = _REGISTRY.get(name)
    if reg is None:
        raise InputError(f"unknown backend {name!r}; registered: {list(registered())}")
    unknown = set(options) - set(reg.options)
    if unknown:
        raise InputError(f"backend {name!r} takes no option(s) {sorted(unknown)}; it accepts {list(reg.options)}")
    return reg.factory(**options)


def available() -> dict[str, Capabilities]:
    """The capabilities of every registered backend, in order of priority."""
    return {name: create(name).capabilities for name in registered()}


def select(program: Program, outcomes: OutcomePolicy = None, **options: Any) -> Backend:
    """The first registered backend, in order of priority, that can run ``program``.

    Parameters
    ----------
    program
        The program.
    outcomes
        Outcomes chosen at run time: a measurement whose outcome is given need not be sampled.
    **options
        Options passed to the backends that accept them; an option that no backend accepts is an error.

    Raises
    ------
    InputError
        If no registered backend can run the program (the message gives each one's reason), or for an
        option no backend accepts.
    """
    if not isinstance(program, Program):
        raise InputError(f"expected a qassian.ir.Program, got {type(program).__name__}")
    accepted = {o for r in _REGISTRY.values() for o in r.options}
    unknown = set(options) - accepted
    if unknown:
        raise InputError(f"unknown option(s) {sorted(unknown)}; the backends accept {sorted(accepted)}")
    program = with_outcomes(program, outcomes)
    reasons = []
    for name in registered():
        reg = _REGISTRY[name]
        backend = create(name, **_accepted(options, reg))
        missing = backend.capabilities.missing(program)
        if missing is None:
            return backend
        reasons.append(f"{name} cannot {missing}")
    raise InputError("no registered backend can run this program: " + "; ".join(reasons))


def _accepted(options: Mapping[str, Any], reg: Registration) -> dict[str, Any]:
    return {k: v for k, v in options.items() if k in reg.options}
