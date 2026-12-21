"""Logical circuits: Gaussian gates on modes, the object a measurement-based computation implements (roadmap S17).

A :class:`Circuit` is the *logical* computation (decision D20): gates on numbered modes, with no
device, no squeezing and no measurement. It is written with the gate operations of the IR, in
qassian's conventions (CONVENTIONS.md, "Continuous variables"):

* single-mode: ``R(θ)``, ``S(r, φ)``, ``P(s)``, ``F``, ``D(α)``, ``X(s)``, ``Z(t)``;
* two-mode: ``CZ(g)``, ``CX(g)``, ``BS(θ, φ)``.

Its parameters are numbers: a logical circuit has no feed-forward and no free parameters. Two
things are done with it:

* :meth:`Circuit.to_program` lowers it gate by gate to an ``ir.Program`` on modes ``c0, c1, …``,
  the reference that any measurement-based implementation of the circuit is compared with;
* :func:`qassian.mbqc.transpile` turns it into a pattern.

:meth:`Circuit.gaussian_map` gives its ideal map ``x → S x + d`` in the xxpp order of its modes.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import ClassVar, Self

import numpy as np

from ..core import _checks
from ..core import conventions as cv
from ..core._types import FloatArray
from ..errors import InputError
from ..gaussian.program_ops import op_alpha, op_symplectic
from ..ir import Op, Program

__all__ = ["GATES", "Circuit", "GateSequence", "mode_name"]

#: The gates a circuit may hold (names of ``ir.op``).
GATES = ("R", "S", "P", "F", "D", "X", "Z", "CZ", "CX", "BS")
SHIFTS = ("D", "X", "Z")


def mode_name(mode: int) -> str:
    """The name of logical mode ``mode`` in a lowered circuit.

    Parameters
    ----------
    mode
        Mode index.
    """
    return f"c{mode}"


class GateSequence:
    """Gates on numbered wires, first gate first: what :class:`Circuit` and
    :class:`~qassian.mbqc.qubit_circuits.QubitCircuit` share. A subclass names its gates and its wires.

    Parameters
    ----------
    size
        Number of wires, ``>= 1``.
    gates
        Operations made with ``ir.op``, each named in :attr:`allowed`.
    """

    __slots__ = ("_gates", "_size")
    allowed: ClassVar[tuple[str, ...]] = ()
    wire: ClassVar[str] = ""

    def __init__(self, size: int, gates: Iterable[Op] = ()):
        self._size = _checks.integer(f"num_{self.wire}s", size, 1)
        self._gates = tuple(gates)
        for k, g in enumerate(self._gates):
            if not isinstance(g, Op) or g.name not in self.allowed:
                raise InputError(f"gate {k} must be an ir.op among {self.allowed}, got {g!r}")
            if any(m >= self._size for m in g.modes):
                raise InputError(
                    f"gate {k} ({g.name}) acts on {self.wire}s {list(g.modes)}, the circuit has {self._size}"
                )
            self._check_parameters(k, g)

    def _check_parameters(self, k: int, g: Op) -> None:
        """Raise ``InputError`` when the parameters of gate ``k`` are not allowed in this kind of circuit."""
        raise NotImplementedError  # pragma: no cover - both subclasses define it

    @property
    def gates(self) -> tuple[Op, ...]:
        """The gates, first gate first."""
        return self._gates

    def __rshift__(self, gate: Op) -> Self:
        return type(self)(self._size, (*self._gates, gate))

    def __len__(self) -> int:
        return len(self._gates)

    def __iter__(self) -> Iterator[Op]:
        return iter(self._gates)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, type(self)):
            return NotImplemented
        return self._size == other._size and self._gates == other._gates

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.wire}s={self._size}, gates={len(self._gates)})"

    def to_program(self, inputs: Sequence[Op] = ()) -> Program:
        """The circuit lowered gate by gate, after the operations ``inputs`` that prepare its wires.

        Parameters
        ----------
        inputs
            Preparations and gates (``ir.op``) on the circuit's wires, run first; without them
            modes start in vacuum and qubits in ``|0⟩``.

        Raises
        ------
        InputError
            An input operation is not a preparation or a gate.
        """
        for o in inputs:
            if o.kind not in ("prepare", "gate"):
                raise InputError(f"inputs must be preparations or gates, got {o!r}")
        return Program([mode_name(k) for k in range(self._size)], [*inputs, *self._gates])


class Circuit(GateSequence):
    """Gaussian gates on ``num_modes`` logical modes, first gate first.

    Parameters
    ----------
    num_modes
        Number of modes, ``>= 1``.
    gates
        Operations made with ``ir.op``, each a gate of :data:`GATES` with numeric parameters.

    Raises
    ------
    InputError
        A gate is not in :data:`GATES`, acts outside the modes, or has an outcome-dependent or free
        parameter.

    Example
    -------
    >>> from qassian import ir
    >>> from qassian.mbqc import Circuit
    >>> c = Circuit(2, [ir.op("S", 0, r=0.5), ir.op("CZ", (0, 1), g=1.0)])
    >>> c >> ir.op("F", 1)
    Circuit(modes=2, gates=3)
    """

    __slots__ = ()
    allowed = GATES
    wire = "mode"

    def __init__(self, num_modes: int, gates: Iterable[Op] = ()):
        super().__init__(num_modes, gates)

    def _check_parameters(self, k: int, g: Op) -> None:
        if g.references or g.free_parameters:
            raise InputError(f"gate {k} ({g.name}) has outcome-dependent or free parameters; a circuit takes numbers")

    @property
    def num_modes(self) -> int:
        """Number of logical modes."""
        return self._size

    def gaussian_map(self) -> tuple[FloatArray, FloatArray]:
        """The ideal map ``x → S x + d`` of the whole circuit (xxpp order of its modes).

        Each gate's symplectic matrix comes from ``core.conventions``; a displacement adds
        ``(√2 Re α, √2 Im α)`` to its mode's quadratures.
        """
        M = self._size
        S, d = np.eye(2 * M), np.zeros(2 * M)
        for g in self._gates:
            if g.name in SHIFTS:
                dq, dp = cv.shift_from_alpha(op_alpha(g))
                d[g.modes[0]] += dq
                d[M + g.modes[0]] += dp
            else:
                G = cv.embed(op_symplectic(g), list(g.modes), M)
                S, d = G @ S, G @ d
        return S, d
