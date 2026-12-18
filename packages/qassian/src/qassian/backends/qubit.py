"""Qubit backends (roadmap Q1, Q4): state-vector, density-matrix and stabiliser simulators of qubit programs.

They run the IR operations whose names start with ``q`` (:data:`qassian.ir.SPECS`, register
``"qubit"``) with the states of :mod:`qassian.qubit`:

* :class:`StateVectorBackend` (registered as ``"statevector"``): preparations, gates and
  measurements, on pure states;
* :class:`DensityMatrixBackend` (``"density_matrix"``): the same, plus the channels ``qKraus``,
  ``qDepolarizing``, ``qDephasing`` and ``qAmplitudeDamping``;
* :class:`StabilizerBackend` (``"stabilizer"``): Clifford programs on any number of qubits. The angles of
  its rotations, preparations and measurements are multiples of ``π/2``; one that depends on outcomes
  is checked when the program runs.

Every qubit starts in ``|0⟩``. It joins the state when an operation first uses it (the qubits that no
operation uses join at the end), so that the memory follows the number of qubits held at once and not
the size of the register. A measurement ``qMeasure(plane, angle)`` reports 0 for the eigenvalue
``+1`` of ``cos α A + sin α B`` and 1 for ``−1`` (:mod:`qassian.qubit.gates`), with its probability as
the density, and consumes its qubit; preparing a qubit again first removes it: the density matrix
traces it out, the two others require it to be in a product state with the others (otherwise the
result would not be pure) and raises ``InputError`` if it is not. Feed-forward is evaluated as in every
backend: a measurement's label gives its bit, and ``qRX``/``qRY``/``qRZ`` angles and ``qMeasure`` angles
may depend on earlier bits, and so may the ``power`` of the Paulis ``qX``, ``qY``, ``qZ``: the
correction ``X^s`` is ``qX(power=s)``, applied when the power is odd. A post-selected outcome of
probability zero (below ``1e-14``, round-off) raises ``InputError``.
"""

from __future__ import annotations

import numpy as np

from ..errors import InputError
from ..ir import Op, Program, Ref
from ..qubit import DensityMatrix, StabilizerState, StateVector, channels, clifford, gates
from ..qubit.states import NORM_ATOL
from .base import (
    Capabilities,
    Outcome,
    OutcomePolicy,
    Result,
    check_runnable,
    labelled_values,
    non_clifford_angle,
    require_rng,
    resolve,
    with_outcomes,
)

__all__ = ["DensityMatrixBackend", "StabilizerBackend", "StateVectorBackend"]

_PREPARE = ("qZero", "qPlus", "qPlanar")
_GATES = ("qX", "qY", "qZ", "qH", "qS", "qSDG", "qRX", "qRY", "qRZ", "qClifford", "qCZ", "qCX", "qSWAP")
_CHANNELS = ("qKraus", "qDepolarizing", "qDephasing", "qAmplitudeDamping")
_MEASURE = ("qMeasure",)
_PAULIS = {"qX": gates.X, "qY": gates.Y, "qZ": gates.Z}
_FIXED = {
    "qH": gates.H,
    "qS": gates.S,
    "qSDG": gates.SDG,
    "qCZ": gates.CZ,
    "qCX": gates.CX,
    "qSWAP": gates.SWAP,
}
_ZERO = np.array([1, 0], dtype=complex)
_ROTATIONS = {"qRX": gates.rx, "qRY": gates.ry, "qRZ": gates.rz}

State = StateVector | DensityMatrix | StabilizerState

#: A post-selected outcome less likely than this is impossible: an exact zero comes out of the
#: projection as round-off of order 1e-32 to 1e-17 (products of entries such as cos(π/2) ~ 6e-17).
IMPOSSIBLE = 1e-14


def gate_matrix(o: Op) -> np.ndarray:
    """The matrix of a qubit gate operation (its expressions already evaluated).

    Parameters
    ----------
    o
        A gate ``q…`` of the IR.
    """
    if o.name in _PAULIS:  # P^power: the Pauli when the power is odd, the identity when even
        return _PAULIS[o.name] if int(o.params["power"]) % 2 else gates.I
    if o.name in _FIXED:
        return _FIXED[o.name]
    if o.name in _ROTATIONS:
        return _ROTATIONS[o.name](o.params["theta"])
    return clifford.clifford(o.params["index"])


def kraus_operators(o: Op) -> np.ndarray:
    """The Kraus operators of a qubit channel operation (checked: ``Σ K†K = I``).

    Parameters
    ----------
    o
        A channel ``q…`` of the IR.
    """
    p = o.params
    if o.name == "qDepolarizing":
        return channels.depolarizing(p["p"])
    if o.name == "qDephasing":
        return channels.dephasing(p["p"])
    if o.name == "qAmplitudeDamping":
        return channels.amplitude_damping(p["gamma"])
    return channels.check_kraus(p["kraus"])


def prepared_state(o: Op) -> np.ndarray:
    """The single-qubit state of a preparation operation.

    Parameters
    ----------
    o
        ``qZero``, ``qPlus`` or ``qPlanar``.
    """
    if o.name == "qZero":
        return _ZERO
    if o.name == "qPlus":
        return gates.plane_state("XY", 0.0)
    return gates.plane_state(o.params["plane"], o.params["angle"])


class _QubitBackend:
    """The run loop shared by the qubit backends; a subclass fixes the state type and the operations."""

    name = ""
    max_qubits: int | None = None
    clifford_only = False
    _operations: tuple[str, ...] = ()

    @property
    def capabilities(self) -> Capabilities:
        """The qubit operations it runs; ``qMeasure`` can be sampled; feed-forward; holds at most ``max_qubits``
        qubits at once."""
        return Capabilities(
            frozenset(self._operations),
            sampled=frozenset(_MEASURE),
            max_modes=self.max_qubits,
            clifford_only=self.clifford_only,
        )

    def check(self, program: Program, outcomes: OutcomePolicy = None) -> None:
        """Raise ``InputError`` naming the first thing in ``program`` this backend cannot do, or the first Kraus set
        that is not trace preserving.

        Parameters
        ----------
        program
            Bound program.
        outcomes
            Outcomes chosen at run time (:func:`~qassian.backends.base.with_outcomes`).
        """
        program = with_outcomes(program, outcomes)
        check_runnable(program, self.capabilities, self.name)
        for k, o in enumerate(program.ops):
            if o.name == "qKraus":
                try:
                    channels.check_kraus(o.params["kraus"])
                except InputError as err:
                    raise InputError(f"operation {k} (qKraus): {err}") from err

    def _channel(self, state: State, o: Op, local: list[int]) -> State:  # pragma: no cover - overridden
        raise NotImplementedError

    def _remove(self, state: State, local: int, k: int) -> State | None:  # pragma: no cover - overridden
        raise NotImplementedError

    def run(self, program: Program, rng: np.random.Generator | None = None, outcomes: OutcomePolicy = None) -> Result:
        """Execute ``program`` from ``|0…0⟩``.

        Parameters
        ----------
        program
            Bound qubit program.
        rng
            Generator for sampled measurement outcomes.
        outcomes
            Outcomes chosen at run time (:func:`~qassian.backends.base.with_outcomes`).

        Raises
        ------
        InputError
            The program cannot run here, a post-selected outcome has probability zero, or (pure states) a
            qubit entangled with others is prepared again.
        """
        program = with_outcomes(program, outcomes)
        self.check(program)
        require_rng(program, rng)
        state: State | None = None
        live: list[int] = []  # register qubits held by `state`, in its order (sorted)
        unused = set(range(program.num_modes))  # still in |0⟩, not in `state`
        records: list[Outcome] = []
        values: dict[Ref, float] = {}
        for k, o in enumerate(program.ops):
            o = resolve(o, k, values)
            if self.clifford_only and (angle := non_clifford_angle(o)) is not None:
                raise InputError(f"operation {k} ({o.name}): its angle {angle:.6g} is not a multiple of π/2")
            q = o.modes[0]
            if o.kind == "prepare":
                if q in live:
                    state = None if len(live) == 1 else self._remove(state, live.index(q), k)  # type: ignore[arg-type]
                    live.remove(q)
                state = self._add(state, live, q, prepared_state(o))
                unused.discard(q)
                continue
            for m in sorted(unused.intersection(o.modes)):
                state = self._add(state, live, m, _ZERO)
                unused.discard(m)
            assert state is not None  # a measured qubit is only used again after a preparation (IR check)
            local = [live.index(m) for m in o.modes]
            if o.kind == "gate":
                state = state.apply(gate_matrix(o), local)
            elif o.kind == "channel":
                state = self._channel(state, o, local)
            else:
                state, bit, probability = self._measure(state, o, local[0], k, rng)
                given = o.params["outcome"] is not None
                records.append(Outcome(k, o.name, o.modes, bit, probability, given, o.label))
                values.update(labelled_values(o, bit))
                live.remove(q)
        for m in sorted(unused):
            state = self._add(state, live, m, _ZERO)
        if state is None:
            return Result(None, (), tuple(records), self.name)
        return Result(state, tuple(live), tuple(records), self.name)

    def _add(self, state: State | None, live: list[int], q: int, vector: np.ndarray) -> State:
        """``state`` with register qubit ``q`` in ``vector``; ``q`` joins ``live`` at its place."""
        position = sum(x < q for x in live)
        live.insert(position, q)
        return self._single(vector) if state is None else state.insert(position, vector)

    def _single(self, vector: np.ndarray) -> State:  # pragma: no cover - overridden
        raise NotImplementedError

    def _measure(
        self, state: State, o: Op, local: int, k: int, rng: np.random.Generator | None
    ) -> tuple[State | None, int, float]:
        """Project ``local`` on the basis of ``o``; sample the bit unless the operation fixes it."""
        basis = gates.measurement_basis(o.params["plane"], o.params["angle"])
        given = o.params["outcome"]
        if given is None:
            p0, rest0 = state.project(local, basis[0])
            assert rng is not None  # require_rng
            bit = 0 if rng.random() < p0 else 1
            if bit == 0:
                return rest0, 0, p0
        else:
            bit = int(given)
        probability, rest = state.project(local, basis[bit])
        if probability <= IMPOSSIBLE:
            raise InputError(f"operation {k} (qMeasure): outcome {bit} has probability 0 and cannot be post-selected")
        return rest, bit, probability


def _without_product_qubit(state: State, local: int, k: int) -> State:
    """The other qubits of a pure state, when ``local`` is in a product state with them; ``InputError`` otherwise."""
    p0, rest0 = state.project(local, [1, 0])
    p1, rest1 = state.project(local, [0, 1])
    if p0 > NORM_ATOL and p1 > NORM_ATOL:
        assert rest0 is not None and rest1 is not None
        if not rest0.isclose(rest1):  # type: ignore[arg-type]
            raise InputError(
                f"operation {k} prepares a qubit entangled with others: measure it first, or use the "
                "density-matrix backend, which traces it out"
            )
    rest = rest0 if p0 >= p1 else rest1
    assert rest is not None
    return rest


class StateVectorBackend(_QubitBackend):
    """Pure states of up to 20 qubits held at once (``2^20`` amplitudes); no channels."""

    name = "statevector"
    max_qubits = 20
    _operations = _PREPARE + _GATES + _MEASURE

    def _single(self, vector: np.ndarray) -> StateVector:
        return StateVector(vector)

    def _remove(self, state: State, local: int, k: int) -> State:
        return _without_product_qubit(state, local, k)


class StabilizerBackend(_QubitBackend):
    """Stabiliser states of any number of qubits: Clifford gates, Pauli measurements and feed-forward Paulis."""

    name = "stabilizer"
    clifford_only = True
    _operations = _PREPARE + _GATES + _MEASURE

    def _single(self, vector: np.ndarray) -> StabilizerState:
        return StabilizerState.single(vector)

    def _remove(self, state: State, local: int, k: int) -> State:
        return _without_product_qubit(state, local, k)


class DensityMatrixBackend(_QubitBackend):
    """Mixed states of up to 10 qubits held at once (``2^20`` entries), with the qubit channels."""

    name = "density_matrix"
    max_qubits = 10
    _operations = _PREPARE + _GATES + _CHANNELS + _MEASURE

    def _single(self, vector: np.ndarray) -> DensityMatrix:
        return StateVector(vector).density_matrix()

    def _channel(self, state: State, o: Op, local: list[int]) -> DensityMatrix:
        assert isinstance(state, DensityMatrix)
        kraus = kraus_operators(o)
        if kraus.shape[-1] != 2 ** len(local):  # pragma: no cover - the IR fixes the qubits from the shape
            raise InputError(f"{o.name}: Kraus operators of size {kraus.shape[-1]} on {len(local)} qubit(s)")
        return state.apply_kraus(kraus, local)

    def _remove(self, state: State, local: int, k: int) -> DensityMatrix:
        """The partial trace over ``local``: ``Σ_b ⟨b|ρ|b⟩``."""
        assert isinstance(state, DensityMatrix)
        p0, rest0 = state.project(local, [1, 0])
        p1, rest1 = state.project(local, [0, 1])
        parts = [p * r.matrix for p, r in ((p0, rest0), (p1, rest1)) if r is not None]
        return DensityMatrix(sum(parts), check=False)
