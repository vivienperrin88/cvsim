"""Immutable programs: a mode register and a sequence of :class:`~qassian.ir.ops.Op`.

A :class:`Program` never changes: ``program >> op`` (or ``>> other_program``) returns a new one,
so the same program can be reused, bound to several parameter values, or run on several backends.
Composition reads left to right in time, as in MrMustard (``a >> b``: ``a`` first), without
MrMustard's in-place mode assignment. Validation at construction: modes in range; no gate, channel or
measurement on a mode that has been measured and not prepared again; measurement labels unique; and
every reference to an outcome (decisions D10, D18) pointing to an earlier measurement of the right
kind (a heterodyne outcome is referred to by one of its quadratures, the others without one).

:meth:`Program.to_json` / :meth:`Program.from_json` give a versioned, self-describing text form
(complex numbers and arrays as ``{"re": …, "im": …}``, free parameters as ``{"param": name}``,
expressions of them as ``{"affine": …}``, expressions of outcomes as ``{"poly": …}``). Schema
``qassian.ir/2`` is written; ``qassian.ir/1`` (no labels, no expressions) is still read.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import InputError
from .expr import Poly
from .ops import SPECS, Op
from .parameters import Free, free_from_json

__all__ = ["READABLE_SCHEMAS", "SCHEMA", "Mode", "Program"]

#: Version of the JSON form written by :meth:`Program.to_json`.
SCHEMA = "qassian.ir/2"

#: Versions :meth:`Program.from_dict` reads (``/1`` is ``/2`` without labels and expressions).
READABLE_SCHEMAS = ("qassian.ir/1", SCHEMA)


@dataclass(frozen=True)
class Mode:
    """A named mode of the register.

    Parameters
    ----------
    name
        Label (unique in a program), e.g. ``"signal"`` or ``"supermode 0"``.
    description
        Free text; the spectral/temporal shape arrives with mode bases (S19).
    """

    name: str
    description: str = ""


def _modes(spec: int | Sequence[str | Mode]) -> tuple[Mode, ...]:
    if isinstance(spec, (int, np.integer)):
        if int(spec) < 1:
            raise InputError(f"a program needs at least one mode, got {spec}")
        return tuple(Mode(f"m{k}") for k in range(int(spec)))
    modes = tuple(m if isinstance(m, Mode) else Mode(str(m)) for m in spec)
    if not modes:
        raise InputError("a program needs at least one mode")
    names = [m.name for m in modes]
    if len(set(names)) != len(names):
        raise InputError(f"mode names must be unique, got {names}")
    return modes


class Program:
    """A mode register and a time-ordered tuple of operations.

    Parameters
    ----------
    modes
        Number of modes, or their names / :class:`Mode` objects.
    ops
        Operations in time order.
    name
        Optional label.
    """

    __slots__ = ("_labels", "_measured", "_modes", "_name", "_ops")

    def __init__(self, modes: int | Sequence[str | Mode], ops: Iterable[Op] = (), name: str = ""):
        self._modes = _modes(modes)
        self._ops = tuple(ops)
        self._name = str(name)
        self._validate()

    def _validate(self) -> None:
        """Check every operation in time order; record the modes measured at the end and the labels."""
        M = len(self._modes)
        consumed: list[int] = []  # measured and not prepared again, in the order they were measured
        labels: dict[str, Op] = {}  # label -> the earlier measurement that carries it
        for k, o in enumerate(self._ops):
            if not isinstance(o, Op):
                raise InputError(f"operation {k} is not an Op: {o!r}")
            if o.spec.register != self._ops[0].spec.register:
                raise InputError(
                    f"operation {k} ({o.name}) acts on a {o.spec.register}, operation 0 ({self._ops[0].name}) on a "
                    f"{self._ops[0].spec.register}: a program holds qubit operations (q…) or mode operations, not both"
                )
            bad = [m for m in o.modes if m >= M]
            if bad:
                raise InputError(f"operation {k} ({o.name}) acts on mode(s) {bad}, the program has {M}")
            for r in sorted(o.references):
                source = labels.get(r.label)
                if source is None:
                    raise InputError(
                        f"operation {k} ({o.name}) refers to outcome {r.label!r}, which no earlier measurement carries"
                    )
                needs_quadrature = source.name == "Heterodyne"
                if needs_quadrature != bool(r.quadrature):
                    hint = (
                        "ref(label, 'x') or ref(label, 'p')" if needs_quadrature else "ref(label) without a quadrature"
                    )
                    raise InputError(
                        f"operation {k} ({o.name}): outcome {r.label!r} of {source.name} must be referred to as {hint}"
                    )
            if o.label:
                if o.label in labels:
                    raise InputError(f"operation {k} ({o.name}): label {o.label!r} is already used")
                labels[o.label] = o
            if o.kind == "prepare":
                consumed = [m for m in consumed if m not in o.modes]
                continue
            used = sorted(set(consumed).intersection(o.modes))
            if used:
                raise InputError(f"operation {k} ({o.name}) acts on measured mode(s) {used}; prepare them again first")
            if o.kind == "measure":
                consumed.extend(o.modes)
        self._measured = tuple(consumed)
        self._labels = tuple(labels)

    # ------------------------------------------------------------------------- access
    @property
    def modes(self) -> tuple[Mode, ...]:
        """The register."""
        return self._modes

    @property
    def num_modes(self) -> int:
        """Number of modes."""
        return len(self._modes)

    @property
    def ops(self) -> tuple[Op, ...]:
        """The operations, in time order."""
        return self._ops

    @property
    def name(self) -> str:
        """Label."""
        return self._name

    def mode_index(self, name: str) -> int:
        """Index of the mode called ``name``.

        Parameters
        ----------
        name
            Mode name.
        """
        for k, m in enumerate(self._modes):
            if m.name == name:
                return k
        raise InputError(f"no mode named {name!r}; modes: {[m.name for m in self._modes]}")

    @property
    def parameters(self) -> frozenset[str]:
        """Names of the free parameters."""
        return frozenset().union(*(o.free_parameters for o in self._ops))

    @property
    def is_bound(self) -> bool:
        """No free parameter left."""
        return not self.parameters

    @property
    def is_gaussian(self) -> bool:
        """Every operation keeps Gaussian states Gaussian."""
        return all(o.spec.gaussian for o in self._ops)

    @property
    def measured_modes(self) -> tuple[int, ...]:
        """Modes measured at the end of the program (not prepared again afterwards)."""
        return self._measured

    @property
    def labels(self) -> tuple[str, ...]:
        """Labels of the measurements, in time order."""
        return self._labels

    @property
    def has_feedforward(self) -> bool:
        """Some parameter depends on an earlier outcome."""
        return any(o.references for o in self._ops)

    @property
    def feedforward_is_affine(self) -> bool:
        """Every outcome-dependent parameter is an affine expression and shifts a quadrature (``X``, ``Z``).

        This is the feed-forward of Gaussian measurement-based computing, for which a whole program is a
        Gaussian map (decision D18); it is true for a program without feed-forward.
        """
        return all(
            o.name in ("X", "Z") and all(v.is_affine for v in o.params.values() if isinstance(v, Poly))
            for o in self._ops
            if o.references
        )

    def __len__(self) -> int:
        return len(self._ops)

    def __iter__(self) -> Iterator[Op]:
        return iter(self._ops)

    def __repr__(self) -> str:
        label = f" {self._name!r}" if self._name else ""
        return f"Program{label}(modes={self.num_modes}, ops={len(self._ops)}, free={sorted(self.parameters)})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Program):
            return NotImplemented
        return self._modes == other._modes and self._name == other._name and self._ops == other._ops

    __hash__ = None  # type: ignore[assignment]

    # ------------------------------------------------------------------------- building
    def __rshift__(self, other: Op | Program | Iterable[Op]) -> Program:
        """``self`` then ``other`` (an op, ops, or a program on the same register)."""
        if isinstance(other, Op):
            new: tuple[Op, ...] = (other,)
        elif isinstance(other, Program):
            if other.num_modes != self.num_modes:
                raise InputError(f"programs have {self.num_modes} and {other.num_modes} modes")
            new = other.ops
        else:
            new = tuple(other)
        return Program(self._modes, self._ops + new, self._name)

    def bind(self, values: Mapping[str, Any] | None = None, **kwargs: Any) -> Program:
        """Replace free parameters by values (validated against each operation's spec).

        Parameters
        ----------
        values
            ``{name: value}``.
        **kwargs
            The same, as keywords.
        """
        vals = {**(values or {}), **kwargs}
        unknown = set(vals) - self.parameters
        if unknown:
            raise InputError(f"no free parameter(s) {sorted(unknown)}; free: {sorted(self.parameters)}")
        return Program(self._modes, (o.bind(vals) for o in self._ops), self._name)

    # ------------------------------------------------------------------------- JSON
    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary (see :meth:`to_json`)."""
        return {
            "schema": SCHEMA,
            "name": self._name,
            "modes": [{"name": m.name, "description": m.description} for m in self._modes],
            "ops": [
                {
                    "name": o.name,
                    "modes": list(o.modes),
                    "params": {k: _encode(v) for k, v in o.params.items()},
                    **({"component": o.component} if o.component else {}),
                    **({"noise_kind": o.noise_kind} if o.noise_kind else {}),
                    **({"label": o.label} if o.label else {}),
                }
                for o in self._ops
            ],
        }

    def to_json(self, indent: int | None = 2) -> str:
        """Text form, versioned by :data:`SCHEMA`.

        Parameters
        ----------
        indent
            JSON indentation (``None`` for one line).
        """
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Program:
        """Inverse of :meth:`to_dict`; reads the schemas of :data:`READABLE_SCHEMAS`.

        Parameters
        ----------
        data
            Dictionary in the form written by :meth:`to_dict`.
        """
        if not isinstance(data, Mapping):
            raise InputError(f"a program is a JSON object, got {type(data).__name__}")
        if data.get("schema") not in READABLE_SCHEMAS:
            raise InputError(f"unsupported program schema {data.get('schema')!r}; readable: {list(READABLE_SCHEMAS)}")
        modes = [
            Mode(_field(m, "name", str, f"mode {j}"), m.get("description", ""))
            for j, m in enumerate(_items(data, "modes"))
        ]
        ops = []
        for k, o in enumerate(_items(data, "ops")):
            where = f"operation {k}"
            name = _field(o, "name", str, where)
            if name not in SPECS:
                raise InputError(f"{where}: unknown name {name!r}")
            params = _field(o, "params", Mapping, where, default={})
            ops.append(
                Op(
                    name,
                    {p: _decode(v) for p, v in params.items()},
                    tuple(_field(o, "modes", list, where)),
                    _field(o, "component", str, where, default=""),
                    _field(o, "noise_kind", str, where, default=""),
                    _field(o, "label", str, where, default=""),
                )
            )
        return cls(modes, ops, _field(data, "name", str, "program", default=""))

    @classmethod
    def from_json(cls, text: str) -> Program:
        """Inverse of :meth:`to_json`.

        Parameters
        ----------
        text
            JSON text.
        """
        try:
            data = json.loads(text)
        except json.JSONDecodeError as err:
            raise InputError(f"not valid JSON: {err}") from err
        return cls.from_dict(data)


def _items(data: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    """The list ``data[key]`` of JSON objects, or an ``InputError`` saying what is wrong."""
    items = data.get(key)
    if not isinstance(items, list) or not all(isinstance(x, Mapping) for x in items):
        raise InputError(f"program: {key!r} must be a list of objects, got {items!r}")
    return items


_MISSING = object()


def _field(obj: Mapping[str, Any], key: str, kind: Any, where: str, default: Any = _MISSING) -> Any:
    """``obj[key]`` checked to be of type ``kind`` (``default`` when absent, if given)."""
    if key not in obj:
        if default is _MISSING:
            raise InputError(f"{where}: missing {key!r}")
        return default
    value = obj[key]
    if not isinstance(value, kind):
        raise InputError(f"{where}: {key!r} has the wrong type ({type(value).__name__})")
    return value


def _encode(v: Any) -> Any:
    if isinstance(v, Free):
        return v.to_json()
    if isinstance(v, Poly):
        return {"poly": v.to_json()}
    if isinstance(v, np.ndarray):
        if np.iscomplexobj(v):
            return {"re": v.real.tolist(), "im": v.imag.tolist()}
        return {"re": v.tolist()}
    if isinstance(v, complex):
        return {"re": v.real, "im": v.imag}
    return v


def _decode(v: Any) -> Any:
    if isinstance(v, dict):
        free = free_from_json(v)
        if free is not None:
            return free
        if set(v) == {"poly"}:
            return Poly.from_json(v["poly"])
        if "re" in v:
            re = v["re"]
            if isinstance(re, list):
                a = np.asarray(re, dtype=float)
                return a + 1j * np.asarray(v["im"], dtype=float) if "im" in v else a
            return complex(re, v.get("im", 0.0))
        raise InputError(f"cannot decode parameter value {v!r}")
    return v
