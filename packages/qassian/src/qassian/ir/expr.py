"""Classical control: polynomials of earlier measurement outcomes (decisions D10 and D18).

A measurement op may carry a ``label``. :func:`ref` names its outcome, and arithmetic on references
and real numbers builds a :class:`Poly`, a polynomial with real coefficients, which can stand for a
real parameter of a gate or for the angle of a homodyne measurement:

    >>> from qassian import ir
    >>> m = ir.ref("m0")
    >>> correction = ir.op("X", 1, s=-2.0 * m + 0.5)
    >>> correction.params["s"]
    Poly(0.5 - 2*m0)

The value an outcome contributes is a real number in the units of the measurement:

* homodyne: the measured quadrature ``x_φ`` (ħ = 1), already rescaled by ``1/√η`` for an
  imperfect detector (CONVENTIONS.md, "Measurements");
* heterodyne: one of its two quadratures, ``ref(label, "x") = √2 Re α`` and
  ``ref(label, "p") = √2 Im α``, where ``α`` is the reported outcome;
* photon counting: the count; threshold detection: the click, 0 or 1.

A polynomial is data: it is compared, printed and written to JSON like any parameter, and a backend
evaluates it when the operation runs, once the outcomes it refers to are known.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..core import _checks as ck
from ..errors import InputError

__all__ = ["QUADRATURES", "Poly", "Ref", "ref"]

#: The quadratures of a heterodyne outcome that an expression may refer to.
QUADRATURES = ("x", "p")


@dataclass(frozen=True, order=True)
class Ref:
    """The outcome of the measurement labelled ``label`` (one quadrature of it for heterodyne).

    Parameters
    ----------
    label
        Label of an earlier measurement op (a Python identifier).
    quadrature
        ``""`` for homodyne, photon counting and threshold detection; ``"x"`` or ``"p"`` for
        heterodyne.
    """

    label: str
    quadrature: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.isidentifier():
            raise InputError(f"an outcome label must be a Python identifier, got {self.label!r}")
        if self.quadrature not in ("", *QUADRATURES):
            raise InputError(f"quadrature must be '', 'x' or 'p', got {self.quadrature!r}")

    def __str__(self) -> str:
        return f"{self.label}.{self.quadrature}" if self.quadrature else self.label


Monomial = tuple[tuple[Ref, int], ...]  # sorted by Ref, positive powers; () is the constant term


def _times(a: Monomial, b: Monomial) -> Monomial:
    powers: dict[Ref, int] = dict(a)
    for r, k in b:
        powers[r] = powers.get(r, 0) + k
    return tuple(sorted(powers.items()))


class Poly:
    """A polynomial of outcomes with real coefficients; build it with :func:`ref` and arithmetic.

    Supports ``+``, ``-``, ``*`` with numbers and other polynomials, division by a number, and
    non-negative integer powers. Terms with a zero coefficient are dropped.

    Parameters
    ----------
    terms
        ``{monomial: coefficient}``; a monomial is a tuple of ``(Ref, power)`` pairs, ``()`` for the
        constant term.
    """

    __slots__ = ("_terms",)

    def __init__(self, terms: Mapping[Monomial, float]):
        clean: dict[Monomial, float] = {}
        for mono, c in terms.items():
            coeff = ck.finite("a coefficient", c)
            if any(not isinstance(r, Ref) or not isinstance(k, int) or k < 1 for r, k in mono):
                raise InputError(f"a monomial is a tuple of (Ref, positive power) pairs, got {mono!r}")
            key = tuple(sorted(mono))
            if coeff != 0.0:
                clean[key] = clean.get(key, 0.0) + coeff
        self._terms = tuple(sorted((m, c) for m, c in clean.items() if c != 0.0))

    # ------------------------------------------------------------------------- access
    @property
    def terms(self) -> tuple[tuple[Monomial, float], ...]:
        """``(monomial, coefficient)`` pairs, sorted; the constant term has the empty monomial."""
        return self._terms

    @property
    def refs(self) -> frozenset[Ref]:
        """The outcomes this polynomial depends on."""
        return frozenset(r for mono, _ in self._terms for r, _ in mono)

    @property
    def degree(self) -> int:
        """Total degree (0 for a constant)."""
        return max((sum(k for _, k in mono) for mono, _ in self._terms), default=0)

    @property
    def is_affine(self) -> bool:
        """Degree at most one: ``c₀ + Σ cₖ mₖ``."""
        return self.degree <= 1

    @property
    def constant(self) -> float:
        """The constant term."""
        return dict(self._terms).get((), 0.0)

    def evaluate(self, values: Mapping[Ref, float]) -> float:
        """The value of the polynomial for the given outcomes.

        Parameters
        ----------
        values
            ``{Ref: value}`` for every outcome in :attr:`refs`.
        """
        missing = self.refs - set(values)
        if missing:
            raise InputError(f"no value for outcome(s) {sorted(str(r) for r in missing)}")
        total = 0.0
        try:
            for mono, coeff in self._terms:
                term = coeff
                for r, k in mono:
                    term *= float(values[r]) ** k
                total += term
        except OverflowError as err:
            raise InputError(f"the expression {self} overflows for these outcomes") from err
        return total

    def substitute(self, values: Mapping[Ref, Poly | float]) -> Poly:
        """The polynomial with each outcome in ``values`` replaced by a number or another polynomial.

        Outcomes not in ``values`` are kept. Signal shifting (:meth:`qassian.mbqc.Pattern.shift_signals`)
        uses it to rewrite later expressions in terms of new outcomes.

        Parameters
        ----------
        values
            ``{Ref: replacement}``.
        """
        total = Poly({})
        for mono, coeff in self._terms:
            term = Poly({(): coeff})
            for r, k in mono:
                term = term * (self._lift(values[r]) if r in values else Poly({((r, 1),): 1.0})) ** k
            total = total + term
        return total

    # ------------------------------------------------------------------------- arithmetic
    @staticmethod
    def _lift(other: Any) -> Poly:
        if isinstance(other, Poly):
            return other
        return Poly({(): ck.finite("a number in an expression", other)})

    def __add__(self, other: Any) -> Poly:
        terms = dict(self._terms)
        for mono, c in self._lift(other)._terms:
            terms[mono] = terms.get(mono, 0.0) + c
        return Poly(terms)

    __radd__ = __add__

    def __neg__(self) -> Poly:
        return Poly({mono: -c for mono, c in self._terms})

    def __sub__(self, other: Any) -> Poly:
        return self + (-self._lift(other))

    def __rsub__(self, other: Any) -> Poly:
        return self._lift(other) + (-self)

    def __mul__(self, other: Any) -> Poly:
        terms: dict[Monomial, float] = {}
        for ma, ca in self._terms:
            for mb, cb in self._lift(other)._terms:
                mono = _times(ma, mb)
                terms[mono] = terms.get(mono, 0.0) + ca * cb
        return Poly(terms)

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> Poly:
        d = ck.finite("a divisor", other)
        if d == 0.0:
            raise InputError("division of an expression by zero")
        return self * (1.0 / d)

    def __pow__(self, power: int) -> Poly:
        if isinstance(power, bool) or not isinstance(power, int) or power < 0:
            raise InputError(f"an expression can only be raised to a non-negative integer power, got {power!r}")
        result = Poly({(): 1.0})
        for _ in range(power):
            result = result * self
        return result

    # ------------------------------------------------------------------------- comparison, text, JSON
    def __eq__(self, other: object) -> bool:
        if isinstance(other, Poly):
            return self._terms == other._terms
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._terms)

    def __repr__(self) -> str:
        return f"Poly({self})"

    def __str__(self) -> str:
        if not self._terms:
            return "0"
        parts = []
        for mono, c in self._terms:
            factors = "*".join(f"{r}^{k}" if k > 1 else str(r) for r, k in mono)
            if not factors:
                parts.append(f"{c:g}")
            elif c == 1.0:
                parts.append(factors)
            elif c == -1.0:
                parts.append(f"-{factors}")
            else:
                parts.append(f"{c:g}*{factors}")
        text = " + ".join(parts)
        return text.replace("+ -", "- ")

    def to_json(self) -> list[list[Any]]:
        """``[[coefficient, [[label, quadrature, power], …]], …]``, one entry per term."""
        return [[c, [[r.label, r.quadrature, k] for r, k in mono]] for mono, c in self._terms]

    @classmethod
    def from_json(cls, data: Any) -> Poly:
        """Inverse of :meth:`to_json`.

        Parameters
        ----------
        data
            The list written by :meth:`to_json`.
        """
        try:
            terms: dict[Monomial, float] = {}
            for coeff, mono in data:
                key = tuple(sorted((Ref(label, quad), int(k)) for label, quad, k in mono))
                terms[key] = terms.get(key, 0.0) + ck.finite("a coefficient", coeff)
        except (TypeError, ValueError) as err:
            raise InputError(f"cannot decode the expression {data!r}: {err}") from err
        return cls(terms)


def ref(label: str, quadrature: str = "") -> Poly:
    """The outcome of the measurement labelled ``label``, as a polynomial to compute with.

    Parameters
    ----------
    label
        Label of an earlier measurement.
    quadrature
        ``"x"`` or ``"p"`` for one quadrature of a heterodyne outcome; ``""`` otherwise.
    """
    return Poly({((Ref(label, quadrature), 1),): 1.0})
