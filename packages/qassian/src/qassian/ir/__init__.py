"""Intermediate representation (layer 1): programs as data, independent of any backend.

* :class:`Op` — one operation from the registry :data:`SPECS` (preparations, gates, channels,
  measurements), with parameters, modes and noise-ledger provenance; :func:`op` builds one. The
  operations named ``q…`` act on qubits (roadmap Q1, measurement planes :data:`PLANES`); a program
  holds qubit operations or mode operations, not both;
* :class:`Parameter` — a free parameter, bound later; arithmetic on parameters gives an :class:`Affine`
  expression (:data:`Free` is either);
* :func:`ref`, :class:`Poly`, :class:`Ref` — outcomes of labelled measurements and polynomials of
  them, the classical control (feed-forward) of decisions D10 and D18;
* :class:`Program` — an immutable mode register and operation sequence, composed with ``>>``,
  bound with :meth:`Program.bind`, serialised to versioned JSON (schema ``qassian.ir/2``, which
  also reads ``/1``).

What the operations *do* is decided by the backends (``qassian.backends``, S09).
"""

from __future__ import annotations

from .expr import QUADRATURES, Poly, Ref, ref
from .ops import KINDS, PLANES, SPECS, Op, OpSpec, op
from .parameters import Affine, Free, Parameter, free_from_json, values_to_bind
from .program import READABLE_SCHEMAS, SCHEMA, Mode, Program

__all__ = [
    "KINDS",
    "PLANES",
    "QUADRATURES",
    "READABLE_SCHEMAS",
    "SCHEMA",
    "SPECS",
    "Affine",
    "Free",
    "Mode",
    "Op",
    "OpSpec",
    "Parameter",
    "Poly",
    "Program",
    "Ref",
    "free_from_json",
    "op",
    "ref",
    "values_to_bind",
]
