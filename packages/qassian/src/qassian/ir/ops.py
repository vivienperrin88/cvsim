"""Operations of the intermediate representation: what to do, not how (no physics here).

An :class:`Op` is a frozen value: a registered ``name``, its ``params`` (numbers, complex numbers,
arrays, free :class:`Parameter` placeholders, or polynomials of earlier outcomes,
:class:`~qassian.ir.expr.Poly`), the ``modes`` it acts on, provenance used by the noise ledger
(``component``, ``noise_kind``) and, for a measurement, a ``label`` by which later operations refer to
its outcome. The registry :data:`SPECS` fixes, for every name,
its kind, number of modes, parameter names, defaults and checks; constructing an :class:`Op`
validates against it. Backends (``qassian.backends``) decide what each name *means*; parameter
conventions are those of CONVENTIONS.md (the gate table, channels, measurements).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import InputError, ShapeError
from .expr import Poly, Ref

__all__ = ["KINDS", "PLANES", "SPECS", "Op", "OpSpec", "Parameter", "op"]

#: Kinds of operation, in the order a backend usually meets them.
KINDS = ("prepare", "gate", "channel", "measure")

#: Planes of a qubit measurement (``qMeasure``), as in :mod:`qassian.qubit.gates`.
PLANES = ("XY", "YZ", "XZ")


@dataclass(frozen=True)
class Parameter:
    """A free, named parameter, bound later with :meth:`qassian.ir.Program.bind`.

    Parameters
    ----------
    name
        A Python identifier (letters, digits and ``_``, not starting with a digit; non-ASCII letters
        such as ``θ`` are allowed).
    """

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise InputError(f"parameter name must be a Python identifier, got {self.name!r}")

    def __repr__(self) -> str:
        return f"Parameter({self.name!r})"


Check = Callable[[Any], str | None]  # returns an error message or None


def _real(lo: float = -math.inf, hi: float = math.inf, lo_open: bool = False) -> Check:
    def check(v: Any) -> str | None:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
            return f"must be a real number, got {type(v).__name__}"
        x = float(v)
        if not math.isfinite(x) or x < lo or x > hi or (lo_open and x == lo):
            bound = f"({lo}, {hi}]" if lo_open else f"[{lo}, {hi}]"
            return f"must be finite and in {bound}, got {x}"
        return None

    return check


def _complex(v: Any) -> str | None:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, complex, np.number)):
        return f"must be a number, got {type(v).__name__}"
    return None if math.isfinite(abs(complex(v))) else "must be finite"


def _matrix(kind: str) -> Check:
    def check(v: Any) -> str | None:
        a = np.asarray(v)
        if a.ndim != 2 or a.shape[0] != a.shape[1] or a.size == 0:
            return f"must be a square matrix, got shape {a.shape}"
        if not np.all(np.isfinite(a)):
            return "has non-finite entries"
        if kind == "real" and np.iscomplexobj(a) and np.abs(a.imag).max() > 0:
            return "must be real"
        return None

    return check


def _mode_function(v: Any) -> str | None:
    a = np.asarray(v)
    if a.ndim != 1 or a.size == 0:
        return f"must be a non-empty vector, got shape {a.shape}"
    if not np.all(np.isfinite(a)):
        return "has non-finite entries"
    norm = float(np.sqrt(np.sum(np.abs(a) ** 2)))
    return None if abs(norm - 1.0) <= 1e-10 else f"must have unit norm, got {norm:.6g}"


def _optional(check: Check) -> Check:
    return lambda v: None if v is None else check(v)


def _int(lo: int) -> Check:
    def check(v: Any) -> str | None:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) < lo:
            return f"must be an integer >= {lo}, got {v!r}"
        return None

    return check


@dataclass(frozen=True)
class OpSpec:
    """Registry entry: ``kind``, number of modes (``None``: any, fixed by an array parameter),
    parameter checks and defaults, whether the operation keeps states Gaussian, the parameters
    that may depend on earlier outcomes (``controlled``, decision D18), and the ``register`` it acts on:
    ``"mode"`` (continuous variables) or ``"qubit"`` (the operations named ``q…``, roadmap Q1)."""

    kind: str
    num_modes: int | None
    checks: Mapping[str, Check]
    defaults: Mapping[str, Any] = field(default_factory=dict)
    gaussian: bool = True
    doc: str = ""
    controlled: tuple[str, ...] = ()
    register: str = "mode"


def _plane(v: Any) -> str | None:
    return None if v in PLANES else f"must be one of {list(PLANES)}, got {v!r}"


def _bit(v: Any) -> str | None:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) not in (0, 1):
        return f"must be 0 or 1, got {v!r}"
    return None


def _integral(v: Any) -> str | None:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        return f"must be an integer, got {type(v).__name__}"
    return None if math.isfinite(float(v)) and float(v).is_integer() else f"must be an integer, got {v!r}"


def _clifford_index(v: Any) -> str | None:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or not 0 <= int(v) < 24:
        return f"must be an integer in [0, 23], got {v!r}"
    return None


def _kraus(v: Any) -> str | None:
    a = np.asarray(v)
    if a.ndim == 2:
        a = a[np.newaxis]
    d = a.shape[-1] if a.ndim == 3 else 0
    if a.ndim != 3 or a.shape[0] == 0 or a.shape[1] != d or d < 2 or d & (d - 1):
        return f"must be d x d matrices with d a power of two, got shape {np.shape(v)}"
    if not np.all(np.isfinite(a)):
        return "has non-finite entries"
    return None


_ANGLE = _real()
_R = _real()
_ETA = _real(0.0, 1.0)
_NBAR = _real(0.0)
_EFF = _real(0.0, 1.0, lo_open=True)

#: Every operation name the IR knows (CONVENTIONS.md gives the meaning of each parameter).
SPECS: Mapping[str, OpSpec] = {
    # preparations (reset the listed modes)
    "Vacuum": OpSpec("prepare", 1, {}, doc="|0⟩"),
    "Coherent": OpSpec("prepare", 1, {"alpha": _complex}, doc="|α⟩"),
    "Squeezed": OpSpec("prepare", 1, {"r": _R, "phi": _ANGLE}, {"phi": 0.0}, doc="S(r, φ)|0⟩"),
    "Thermal": OpSpec("prepare", 1, {"nbar": _NBAR}, doc="thermal state, n̄ photons"),
    "Fock": OpSpec("prepare", 1, {"n": _int(0)}, gaussian=False, doc="|n⟩"),
    # gates
    "D": OpSpec("gate", 1, {"alpha": _complex}, doc="displacement D(α)"),
    "X": OpSpec("gate", 1, {"s": _R}, doc="quadrature shift exp(−i s p): x → x + s", controlled=("s",)),
    "Z": OpSpec("gate", 1, {"t": _R}, doc="quadrature shift exp(i t x): p → p + t", controlled=("t",)),
    "R": OpSpec("gate", 1, {"theta": _ANGLE}, doc="rotation exp(iθn)", controlled=("theta",)),
    "S": OpSpec("gate", 1, {"r": _R, "phi": _ANGLE}, {"phi": 0.0}, doc="squeezing S(r, φ)", controlled=("r", "phi")),
    "P": OpSpec("gate", 1, {"s": _R}, doc="shear exp(i s x²/2)", controlled=("s",)),
    "F": OpSpec("gate", 1, {}, doc="Fourier R(π/2)"),
    "BS": OpSpec(
        "gate",
        2,
        {"theta": _ANGLE, "phi": _ANGLE},
        {"phi": 0.0},
        doc="beam splitter BS(θ, φ)",
        controlled=("theta", "phi"),
    ),
    "S2": OpSpec(
        "gate", 2, {"r": _R, "phi": _ANGLE}, {"phi": 0.0}, doc="two-mode squeezing S2(r, φ)", controlled=("r", "phi")
    ),
    "CZ": OpSpec("gate", 2, {"g": _R}, doc="exp(i g x_a x_b)", controlled=("g",)),
    "CX": OpSpec("gate", 2, {"g": _R}, doc="exp(−i g x_a p_b)", controlled=("g",)),
    "Interferometer": OpSpec("gate", None, {"U": _matrix("complex")}, doc="a_j → Σ U_jk a_k"),
    "Symplectic": OpSpec("gate", None, {"S": _matrix("real")}, doc="general Gaussian unitary"),
    "Kerr": OpSpec("gate", 1, {"kappa": _R}, gaussian=False, doc="exp(iκ n²)", controlled=("kappa",)),
    # channels
    "Loss": OpSpec("channel", 1, {"eta": _ETA, "nbar": _NBAR}, {"nbar": 0.0}, doc="transmissivity η"),
    "Amplifier": OpSpec("channel", 1, {"gain": _real(1.0), "nbar": _NBAR}, {"nbar": 0.0}, doc="gain G"),
    "AdditiveNoise": OpSpec("channel", 1, {"sigma2": _real(0.0)}, doc="random displacements, variance σ²"),
    "PhaseNoise": OpSpec("channel", 1, {"sigma": _real(0.0)}, doc="random phase φ ~ N(0, σ²)"),
    # measurements (consume their modes)
    "Homodyne": OpSpec(
        "measure",
        1,
        {"phi": _ANGLE, "efficiency": _EFF, "electronic": _real(0.0), "outcome": _optional(_real())},
        {"phi": 0.0, "efficiency": 1.0, "electronic": 0.0, "outcome": None},
        doc="x_φ",
        controlled=("phi",),
    ),
    "HomodyneLO": OpSpec(
        "measure",
        None,
        {
            "lo": _mode_function,
            "phi": _ANGLE,
            "efficiency": _EFF,
            "electronic": _real(0.0),
            "outcome": _optional(_real()),
        },
        {"phi": 0.0, "efficiency": 1.0, "electronic": 0.0, "outcome": None},
        doc="x_φ of the mode Σ conj(lo_j) a_j of its modes (a shaped local oscillator); consumes all its modes",
        controlled=("phi",),
    ),
    "Heterodyne": OpSpec(
        "measure",
        1,
        {"efficiency": _EFF, "electronic": _real(0.0), "outcome": _optional(_complex)},
        {"efficiency": 1.0, "electronic": 0.0, "outcome": None},
        doc="coherent-state projection",
    ),
    "PNR": OpSpec(
        "measure",
        1,
        {"efficiency": _EFF, "dark_counts": _real(0.0), "outcome": _optional(_int(0))},
        {"efficiency": 1.0, "dark_counts": 0.0, "outcome": None},
        gaussian=False,
        doc="photon-number-resolving detector (Poissonian dark counts, mean ν)",
    ),
    "Threshold": OpSpec(
        "measure",
        1,
        {"efficiency": _EFF, "dark_prob": _real(0.0, 0.999999), "outcome": _optional(_int(0))},
        {"efficiency": 1.0, "dark_prob": 0.0, "outcome": None},
        gaussian=False,
        doc="click detector (outcome 0 or 1; dark-click probability)",
    ),
    # qubits (roadmap Q1): names start with "q"; a program uses qubit or mode operations, not both
    **{
        name: OpSpec("prepare", 1, {}, gaussian=False, doc=doc, register="qubit")
        for name, doc in (("qZero", "|0⟩"), ("qPlus", "|+⟩"))
    },
    "qPlanar": OpSpec(
        "prepare",
        1,
        {"plane": _plane, "angle": _ANGLE},
        gaussian=False,
        doc="the +1 eigenstate of cos α A + sin α B in the plane (qubit.gates.plane_state)",
        register="qubit",
    ),
    **{
        name: OpSpec(
            "gate",
            1,
            {"power": _integral},
            {"power": 1},
            gaussian=False,
            doc=doc,
            controlled=("power",),
            register="qubit",
        )
        for name, doc in (
            ("qX", "Pauli X^power: X when power is odd, I when even (a correction X^s)"),
            ("qY", "Pauli Y^power"),
            ("qZ", "Pauli Z^power: Z when power is odd, I when even (a correction Z^t)"),
        )
    },
    **{
        name: OpSpec("gate", 1, {}, gaussian=False, doc=doc, register="qubit")
        for name, doc in (
            ("qH", "Hadamard"),
            ("qS", "S = diag(1, i)"),
            ("qSDG", "S† = diag(1, −i)"),
        )
    },
    **{
        name: OpSpec("gate", 1, {"theta": _ANGLE}, gaussian=False, doc=doc, controlled=("theta",), register="qubit")
        for name, doc in (("qRX", "exp(−iθX/2)"), ("qRY", "exp(−iθY/2)"), ("qRZ", "exp(−iθZ/2)"))
    },
    "qClifford": OpSpec(
        "gate", 1, {"index": _clifford_index}, gaussian=False, doc="Clifford gate, graphix's index", register="qubit"
    ),
    **{
        name: OpSpec("gate", 2, {}, gaussian=False, doc=doc, register="qubit")
        for name, doc in (("qCZ", "controlled Z"), ("qCX", "controlled X, first qubit the control"), ("qSWAP", "swap"))
    },
    "qKraus": OpSpec(
        "channel", None, {"kraus": _kraus}, gaussian=False, doc="ρ → Σ K ρ K† (Σ K†K = I)", register="qubit"
    ),
    "qDepolarizing": OpSpec(
        "channel", 1, {"p": _real(0.0, 1.0)}, gaussian=False, doc="each Pauli with probability p/3", register="qubit"
    ),
    "qDephasing": OpSpec(
        "channel", 1, {"p": _real(0.0, 1.0)}, gaussian=False, doc="Z with probability p", register="qubit"
    ),
    "qAmplitudeDamping": OpSpec(
        "channel", 1, {"gamma": _real(0.0, 1.0)}, gaussian=False, doc="|1⟩ → |0⟩ with probability γ", register="qubit"
    ),
    "qMeasure": OpSpec(
        "measure",
        1,
        {"plane": _plane, "angle": _ANGLE, "outcome": _optional(_bit)},
        {"plane": "XY", "angle": 0.0, "outcome": None},
        gaussian=False,
        doc="cos α A + sin α B in the plane; outcome 0 for +1, 1 for −1",
        controlled=("angle",),
        register="qubit",
    ),
}

_ARRAY_MODES = {
    "Interferometer": lambda a: a.shape[0],
    "Symplectic": lambda a: a.shape[0] // 2,
    "HomodyneLO": lambda a: a.shape[0],
    "qKraus": lambda a: a.shape[-1].bit_length() - 1,
}


def _freeze(v: Any) -> Any:
    if isinstance(v, Poly) and not v.refs:  # a constant expression is just its value
        return v.constant
    if isinstance(v, (Parameter, Poly)) or v is None:
        return v
    if isinstance(v, (np.ndarray, list, tuple)):
        a = np.array(v)
        a.setflags(write=False)
        return a
    if isinstance(v, (bool, np.bool_)):
        return v
    if isinstance(v, (complex, np.complexfloating)):
        return complex(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


@dataclass(frozen=True)
class Op:
    """One operation: ``name`` from :data:`SPECS`, parameters, modes and provenance.

    Parameters
    ----------
    name
        Registered operation name.
    params
        Parameter values (missing ones take the spec's defaults); a :class:`Parameter` leaves one
        free.
    modes
        Modes it acts on, in the order of the operation.
    component
        Hardware component it models (noise ledger), e.g. ``"OPO escape"``.
    noise_kind
        Kind of imperfection for the ledger (``"loss"``, ``"electronic"``, …).
    label
        For a measurement: the name by which later operations refer to its outcome
        (:func:`~qassian.ir.ref`); a Python identifier.
    """

    name: str
    params: Mapping[str, Any]
    modes: tuple[int, ...]
    component: str = ""
    noise_kind: str = ""
    label: str = ""

    def __post_init__(self) -> None:
        spec = SPECS.get(self.name)
        if spec is None:
            raise InputError(f"unknown operation {self.name!r}; known: {sorted(SPECS)}")
        given = dict(self.params)
        unknown = set(given) - set(spec.checks)
        if unknown:
            raise InputError(f"{self.name}: unknown parameter(s) {sorted(unknown)}; expected {sorted(spec.checks)}")
        values = {**spec.defaults, **given}
        missing = set(spec.checks) - set(values)
        if missing:
            raise InputError(f"{self.name}: missing parameter(s) {sorted(missing)}")
        frozen = {}
        for key in spec.checks:  # registry order
            v = _freeze(values[key])
            if isinstance(v, Poly):
                if key not in spec.controlled:
                    allowed = f"; those of {self.name} that may: {list(spec.controlled)}" if spec.controlled else ""
                    raise InputError(f"{self.name}: parameter {key!r} cannot depend on measurement outcomes{allowed}")
            elif not isinstance(v, Parameter):
                msg = spec.checks[key](v)
                if msg:
                    raise InputError(f"{self.name}: parameter {key!r} {msg}")
            frozen[key] = v
        if any(isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer)) for m in self.modes):
            raise InputError(f"{self.name}: modes must be integers, got {self.modes}")
        modes = tuple(int(m) for m in self.modes)
        if any(m < 0 for m in modes) or len(set(modes)) != len(modes) or not modes:
            raise InputError(f"{self.name}: modes must be distinct non-negative integers, got {self.modes}")
        expected = spec.num_modes
        if expected is None:
            arr = next((v for v in frozen.values() if isinstance(v, np.ndarray)), None)
            if arr is None:  # the array fixes the number of modes, so it cannot be left free
                raise InputError(f"{self.name}: the array parameter cannot be a free Parameter")
            expected = _ARRAY_MODES[self.name](arr)
            if self.name == "Symplectic" and arr.shape[0] % 2:
                raise ShapeError("Symplectic: S must be 2m x 2m")
        if len(modes) != expected:
            raise ShapeError(f"{self.name} acts on {expected} mode(s), got modes {modes}")
        if self.label and (spec.kind != "measure" or not isinstance(self.label, str) or not self.label.isidentifier()):
            raise InputError(
                f"{self.name}: only a measurement has a label, and it must be an identifier; got {self.label!r}"
            )
        object.__setattr__(self, "params", frozen)
        object.__setattr__(self, "modes", modes)

    @property
    def spec(self) -> OpSpec:
        """Registry entry of this operation."""
        return SPECS[self.name]

    @property
    def kind(self) -> str:
        """``"prepare"``, ``"gate"``, ``"channel"`` or ``"measure"``."""
        return self.spec.kind

    @property
    def references(self) -> frozenset[Ref]:
        """The earlier outcomes that the parameters of this operation depend on."""
        return frozenset().union(*(v.refs for v in self.params.values() if isinstance(v, Poly)))

    def resolve(self, values: Mapping[Ref, float]) -> Op:
        """A copy with every expression replaced by its value for the given outcomes (and validated).

        Parameters
        ----------
        values
            ``{Ref: value}`` for every outcome in :attr:`references`.
        """
        params = {k: v.evaluate(values) if isinstance(v, Poly) else v for k, v in self.params.items()}
        return Op(self.name, params, self.modes, self.component, self.noise_kind, self.label)

    @property
    def free_parameters(self) -> frozenset[str]:
        """Names of the :class:`Parameter` placeholders still unbound."""
        return frozenset(v.name for v in self.params.values() if isinstance(v, Parameter))

    def bind(self, values: Mapping[str, Any]) -> Op:
        """A copy with the placeholders listed in ``values`` replaced (and validated).

        Parameters
        ----------
        values
            ``{parameter name: value}``; names this op does not use are ignored.
        """
        params = {
            k: values[v.name] if isinstance(v, Parameter) and v.name in values else v for k, v in self.params.items()
        }
        return Op(self.name, params, self.modes, self.component, self.noise_kind, self.label)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Op):
            return NotImplemented
        if (self.name, self.modes, self.component, self.noise_kind, self.label) != (
            other.name,
            other.modes,
            other.component,
            other.noise_kind,
            other.label,
        ):
            return False
        for k, v in self.params.items():
            w = other.params[k]
            if isinstance(v, np.ndarray) or isinstance(w, np.ndarray):
                if not (
                    isinstance(v, np.ndarray)
                    and isinstance(w, np.ndarray)
                    and v.shape == w.shape
                    and np.array_equal(v, w)
                ):
                    return False
            elif v != w:
                return False
        return True

    __hash__ = None  # type: ignore[assignment]  # contains arrays

    def __repr__(self) -> str:
        parts = []
        for k, v in self.params.items():
            parts.append(f"{k}=<{'x'.join(map(str, v.shape))}>" if isinstance(v, np.ndarray) else f"{k}={v!r}")
        tag = f", component={self.component!r}" if self.component else ""
        tag += f", label={self.label!r}" if self.label else ""
        return f"{self.name}({', '.join(parts)}) on {list(self.modes)}{tag}"


def op(
    name: str, modes: int | Sequence[int], component: str = "", noise_kind: str = "", label: str = "", **params: Any
) -> Op:
    """Build an :class:`Op`: ``op("S", 0, r=0.5)``, ``op("Homodyne", 1, label="m")``,
    ``op("X", 2, s=ref("m"))``.

    Parameters
    ----------
    name
        Registered operation name.
    modes
        Mode index or indices.
    component, noise_kind
        Provenance for the noise ledger.
    label
        Label of a measurement's outcome.
    **params
        Parameter values.
    """
    ms = tuple(modes) if isinstance(modes, (Sequence, np.ndarray)) else (modes,)
    return Op(name, params, ms, component, noise_kind, label)
