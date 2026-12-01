"""Parameter sweeps with reproducible randomness (roadmap S18).

:func:`sweep` runs a *trial* — any function ``trial(rng, **parameters) -> {name: value}`` — on every
point of a grid of parameters, ``repeats`` times, and collects one row per run. Randomness comes only
from the generator handed to the trial: generator ``k`` (trials numbered point by point, repeats
innermost) is ``numpy.random.default_rng(SeedSequence(seed).spawn(N)[k])``. The children of a
``SeedSequence`` are statistically independent streams, so the rows are independent draws, and the
same seed gives the same rows in any order of evaluation; :meth:`Sweep.generator` rebuilds the
generator of one row to rerun it alone.

A :class:`Sweep` holds plain rows (numbers, strings and booleans), saved and read back exactly as
JSON (schema ``qassian.sweep/1``); :meth:`Sweep.to_pandas` gives a data frame when the optional
``pandas`` extra is installed.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core import _checks
from ..errors import InputError

__all__ = ["SCHEMA", "Sweep", "sweep"]

#: Schema name of the JSON form of a sweep.
SCHEMA = "qassian.sweep/1"
_RESERVED = ("trial", "repeat")


def _plain(name: str, value: Any) -> Any:
    """``value`` as a plain JSON value (bool, int, float, str), or :class:`InputError`."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise InputError(f"{name} must be finite to be stored, got {value}")
        return float(value)
    if isinstance(value, str):
        return value
    raise InputError(f"{name} must be a number, a string or a boolean, got {type(value).__name__}")


@dataclass(frozen=True)
class Sweep:
    """The rows of a sweep: the parameters of each run, its ``trial`` index and ``repeat``, and its results.

    Parameters
    ----------
    seed
        Seed of the sweep.
    parameters
        Names of the swept parameters, in the order of the grid.
    rows
        One mapping per run, in trial order.
    """

    seed: int
    parameters: tuple[str, ...]
    rows: tuple[Mapping[str, Any], ...]

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def columns(self) -> tuple[str, ...]:
        """Every column name: the parameters, ``trial``, ``repeat``, then the results."""
        names = [*self.parameters, *_RESERVED]
        for row in self.rows:
            names += [k for k in row if k not in names]
        return tuple(names)

    def column(self, name: str) -> np.ndarray:
        """The values of one column, one per row.

        Parameters
        ----------
        name
            A column name.

        Raises
        ------
        InputError
            No row has that column.
        """
        if name not in self.columns:
            raise InputError(f"no column {name!r}; columns are {list(self.columns)}")
        return np.array([row.get(name) for row in self.rows])

    def where(self, **values: Any) -> Sweep:
        """The rows whose columns have the given values.

        Parameters
        ----------
        **values
            ``{column: value}``.
        """
        rows = tuple(r for r in self.rows if all(r.get(k) == v for k, v in values.items()))
        return Sweep(self.seed, self.parameters, rows)

    def generator(self, trial: int) -> np.random.Generator:
        """The generator trial ``trial`` received, to rerun it alone.

        Parameters
        ----------
        trial
            Trial index (the ``trial`` column).

        Raises
        ------
        InputError
            ``trial`` is not a trial of the sweep.
        """
        n = 1 + max((int(r["trial"]) for r in self.rows), default=-1)
        k = _checks.integer("trial", trial, 0)
        if k >= n:
            raise InputError(f"trial must be in [0, {n}), got {trial}")
        return np.random.default_rng(np.random.SeedSequence(self.seed).spawn(n)[k])

    # ------------------------------------------------------------------------- data
    def to_dict(self) -> dict[str, Any]:
        """The sweep as plain data (schema ``qassian.sweep/1``)."""
        return {
            "schema": SCHEMA,
            "seed": self.seed,
            "parameters": list(self.parameters),
            "rows": [dict(r) for r in self.rows],
        }

    def to_json(self, indent: int | None = 1) -> str:
        """The sweep as JSON text; floats are written so that they read back exactly."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, text: str) -> Sweep:
        """Read a sweep written by :meth:`to_json`.

        Raises
        ------
        InputError
            The text is not a ``qassian.sweep/1`` document.
        """
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InputError(f"not JSON: {exc}") from exc
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            raise InputError(f"not a {SCHEMA} document")
        return cls(int(data["seed"]), tuple(data["parameters"]), tuple(data["rows"]))

    def to_pandas(self) -> Any:
        """The rows as a ``pandas.DataFrame`` (needs the extra ``pandas``).

        Raises
        ------
        ImportError
            pandas is not installed.
        """
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - the development environment has pandas
            raise ImportError("Sweep.to_pandas needs the optional extra: pip install 'qassian[pandas]'") from exc
        return pd.DataFrame([dict(r) for r in self.rows], columns=list(self.columns))


def sweep(
    trial: Callable[..., Mapping[str, Any]],
    grid: Mapping[str, Sequence[Any]],
    seed: int,
    repeats: int = 1,
) -> Sweep:
    """Run ``trial(rng, **point)`` on every point of ``grid``, ``repeats`` times, each run with its own generator.

    Parameters
    ----------
    trial
        Function of a generator and the parameters, returning ``{name: value}`` with numbers, strings
        or booleans.
    grid
        ``{parameter: values}``; the points are the Cartesian product, the last parameter varying
        fastest.
    seed
        Seed of the sweep, a non-negative integer.
    repeats
        Runs per point, ``>= 1``.

    Raises
    ------
    InputError
        A bad seed or ``repeats``, an empty grid entry, a result that is not a plain value, or a result
        named like a parameter, ``trial`` or ``repeat``.
    """
    seed_ = _checks.integer("seed", seed, 0)
    reps = _checks.integer("repeats", repeats, 1)
    names = tuple(grid)
    if any(k in _RESERVED for k in names):
        raise InputError(f"parameters cannot be named {_RESERVED}")
    values = [list(grid[k]) for k in names]
    if any(not v for v in values):
        raise InputError("every parameter of the grid needs at least one value")
    points = list(itertools.product(*values))
    children = np.random.SeedSequence(seed_).spawn(len(points) * reps)
    rows = []
    for k, (point, repeat) in enumerate(itertools.product(points, range(reps))):
        params = {name: _plain(name, v) for name, v in zip(names, point, strict=True)}
        result = trial(np.random.default_rng(children[k]), **params)
        clash = set(result) & {*names, *_RESERVED}
        if clash:
            raise InputError(f"trial results cannot be named like a parameter or {_RESERVED}: {sorted(clash)}")
        rows.append({**params, "trial": k, "repeat": repeat, **{n: _plain(n, v) for n, v in result.items()}})
    return Sweep(seed_, names, tuple(rows))
