"""Free parameters: names that stand for numbers until they are bound (S08; expressions of them, Q5).

A :class:`Parameter` is a name. Arithmetic with real numbers and other parameters builds an
:class:`Affine`, a constant plus a linear combination of parameters:

    >>> from qassian import ir
    >>> theta, phi = ir.Parameter("theta"), ir.Parameter("phi")
    >>> ir.op("qRZ", 0, theta=-theta / 2 + phi + 1.5).params["theta"]
    Affine(phi - 0.5*theta + 1.5)

This is what the rewriting of circuits and patterns needs: it adds angles, changes their sign and shifts
them by multiples of ``π/2``, and never multiplies two of them. The results are kept in their simplest
form: a combination without any parameter is a number, and one that is a single parameter is that
:class:`Parameter`, so that equal expressions compare equal.

Free parameters are bound by the user before a program runs; they are not the measurement outcomes of
:mod:`~qassian.ir.expr`, which are known only while it runs, and the two do not mix in one expression.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..core import _checks
from ..errors import InputError

__all__ = ["Affine", "Free", "Parameter", "free_from_json", "values_to_bind"]


class _Expression:
    """The arithmetic shared by :class:`Parameter` and :class:`Affine`; a subclass gives its terms."""

    __slots__ = ()
    __array_ufunc__ = None  # a NumPy number on the left leaves the operation to this class

    def _parts(self) -> tuple[dict[str, float], float]:
        """``({name: coefficient}, constant)``."""
        raise NotImplementedError  # pragma: no cover - both subclasses define it

    @property
    def names(self) -> frozenset[str]:
        """Names of the parameters in the expression."""
        return frozenset(self._parts()[0])

    def __add__(self, other: Any) -> Affine | Parameter | float:
        terms, constant = self._parts()
        more, shift = other._parts() if isinstance(other, _Expression) else ({}, _number(other))
        for name, c in more.items():
            terms[name] = terms.get(name, 0.0) + c
        return simplest(terms, constant + shift)

    __radd__ = __add__

    def __mul__(self, factor: Any) -> Affine | Parameter | float:
        f = _number(factor)
        terms, constant = self._parts()
        return simplest({name: f * c for name, c in terms.items()}, f * constant)

    __rmul__ = __mul__

    def __truediv__(self, divisor: Any) -> Affine | Parameter | float:
        d = _number(divisor)
        if d == 0.0:
            raise InputError("division of an expression by zero")
        terms, constant = self._parts()
        return simplest({name: c / d for name, c in terms.items()}, constant / d)

    def __neg__(self) -> Affine | Parameter | float:
        return self * -1.0

    def __sub__(self, other: Any) -> Affine | Parameter | float:
        return self + (-other if isinstance(other, _Expression) else -_number(other))

    def __rsub__(self, other: Any) -> Affine | Parameter | float:
        difference: Affine | Parameter | float = -self + other
        return difference

    def __format__(self, spec: str) -> str:
        """The expression as text, each number written with ``spec`` (``"g"`` when empty)."""
        terms, constant = self._parts()
        spec = spec or "g"
        parts = [_term_text(name, c, spec) for name, c in terms.items()]
        if constant != 0.0:
            parts.append(format(constant, spec))
        return " + ".join(parts).replace("+ -", "- ")

    def __str__(self) -> str:
        return format(self, "g")


@dataclass(frozen=True)
class Parameter(_Expression):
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

    def _parts(self) -> tuple[dict[str, float], float]:
        return {self.name: 1.0}, 0.0

    def bind(self, values: Mapping[str, Any]) -> Any:
        """The value of the parameter in ``values`` (any parameter value), or itself when it is not there.

        Parameters
        ----------
        values
            ``{name: value}``.
        """
        return values.get(self.name, self)

    def to_json(self) -> dict[str, Any]:
        """``{"param": name}``."""
        return {"param": self.name}

    def __repr__(self) -> str:
        return f"Parameter({self.name!r})"


@dataclass(frozen=True)
class Affine(_Expression):
    """``constant + Σ coefficient · parameter``, made by arithmetic on :class:`Parameter`.

    Parameters
    ----------
    terms
        ``(name, coefficient)`` pairs sorted by name, the coefficients not zero.
    constant
        The constant term.
    """

    terms: tuple[tuple[str, float], ...]
    constant: float = 0.0

    def _parts(self) -> tuple[dict[str, float], float]:
        return dict(self.terms), self.constant

    def bind(self, values: Mapping[str, Any]) -> Affine | Parameter | float:
        """The expression with the parameters in ``values`` replaced; a number when none is left.

        Parameters
        ----------
        values
            ``{name: value}``, real numbers or expressions of parameters.

        Raises
        ------
        InputError
            A value is not a finite real number or an expression.
        """
        total: Affine | Parameter | float = self.constant
        for name, c in self.terms:
            value = values.get(name, Parameter(name))
            total += c * (value if isinstance(value, _Expression) else _checks.finite(name, value))
        return total

    def to_json(self) -> dict[str, Any]:
        """``{"affine": {"terms": {name: coefficient}, "constant": c}}``."""
        return {"affine": {"terms": dict(self.terms), "constant": self.constant}}

    def __repr__(self) -> str:
        return f"Affine({self})"


#: What a free parameter value can be.
Free = Parameter | Affine


def simplest(terms: Mapping[str, float], constant: float) -> Affine | Parameter | float:
    """The expression with these terms in its simplest form: a number, a :class:`Parameter` or an :class:`Affine`.

    Parameters
    ----------
    terms
        ``{name: coefficient}``; zeros are dropped.
    constant
        The constant term.

    Raises
    ------
    InputError
        A coefficient or the constant is not a finite real number, or a name is not an identifier.
    """
    constant = _checks.finite("a number in an expression", constant) + 0.0  # −0.0 becomes 0.0
    kept = {Parameter(name).name: _checks.finite("a coefficient", c) for name, c in terms.items()}
    kept = {name: c for name, c in sorted(kept.items()) if c != 0.0}
    if not kept:
        return constant
    if constant == 0.0 and list(kept.values()) == [1.0]:
        return Parameter(next(iter(kept)))
    return Affine(tuple(kept.items()), constant)


def values_to_bind(
    free: frozenset[str], values: Mapping[str, Any] | None, keywords: Mapping[str, Any]
) -> dict[str, Any]:
    """The arguments of a ``bind(values, **keywords)`` as one mapping, checked to name parameters of ``free``.

    Parameters
    ----------
    free
        Names of the free parameters of the object to bind.
    values, keywords
        The arguments of ``bind``.

    Raises
    ------
    InputError
        A name is not in ``free``.
    """
    given = {**(values or {}), **keywords}
    if unknown := set(given) - free:
        raise InputError(f"no free parameter(s) {sorted(unknown)}; free: {sorted(free)}")
    return given


def free_from_json(data: Mapping[str, Any]) -> Any:
    """The expression written by ``to_json``, or ``None`` when ``data`` is not one.

    Parameters
    ----------
    data
        A JSON object.

    Raises
    ------
    InputError
        ``data`` is an ``"affine"`` object that is malformed.
    """
    if set(data) == {"param"}:
        return Parameter(data["param"])
    if set(data) == {"affine"}:
        body = data["affine"]
        if (
            not isinstance(body, Mapping)
            or set(body) != {"terms", "constant"}
            or not isinstance(body["terms"], Mapping)
        ):
            raise InputError(f"cannot decode the expression {body!r}: it needs 'terms' and 'constant'")
        return simplest(body["terms"], body["constant"])
    return None


def _number(value: object) -> float:
    return _checks.finite("a number combined with a parameter", value)


def _term_text(name: str, c: float, spec: str) -> str:
    if abs(c) == 1.0:
        return name if c > 0 else f"-{name}"
    return f"{format(c, spec)}*{name}"
