"""Stabiliser states of any number of qubits: :class:`StabilizerState` (roadmap Q4, decision D16).

The states reached from ``|0…0⟩`` by Clifford gates (``H``, ``S``, ``CZ`` and their products) and
measurements of Paulis. They are stored as a graph and one Clifford per qubit
(:mod:`~qassian.qubit.graph_form`), which takes memory proportional to the qubits and edges where a
:class:`~qassian.qubit.StateVector` takes ``2^n`` amplitudes.

The class has the operations of :class:`~qassian.qubit.StateVector`, with the same conventions (qubit 0
the most significant, outcome 0 for the eigenvalue ``+1``), restricted to Clifford gates and to the six
eigenstates of the Paulis. States never change: every operation returns a new one.

**Expectation of a product of Paulis.** On the graph state the product becomes ``± ⊗_k Q_k`` with
``Q_k = C_k† P_k C_k``. Let ``x`` be the qubits where ``Q_k`` is ``X`` or ``Y``. The only stabiliser with that ``X``
part is ``Π_{a ∈ x} K_a = (−1)^e Π_a X_a Π_k Z_k^{|N(k) ∩ x|}``, ``e`` the number of edges inside ``x``: moving an
``X_b`` to the left of the ``Z_b`` of an earlier ``K_a`` gives one sign per edge. The expectation is therefore 0
unless ``Q_k`` has a ``Z`` part exactly where ``|N(k) ∩ x|`` is odd. With ``XZ = −iY`` at the ``y`` qubits where
both parts are present, ``⟨⊗ Q_k⟩ = (−1)^e i^y = (−1)^{e + y/2}`` (``y``, the number of vertices of odd
degree in a graph, is even).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import numpy.typing as npt

from ..core import _checks
from ..errors import InputError
from . import clifford, gates
from .graph_form import GraphForm
from .states import StateVector, checked_position, checked_qubits, one_qubit_state

__all__ = ["StabilizerState"]

_H, _S, _SDG = (clifford.NAMES.index(name) for name in ("H", "S", "SDG"))
_TWO_QUBIT = {"CZ": gates.CZ, "CX": gates.CX, "SWAP": gates.SWAP}
_PAULIS = {"X": gates.X, "Y": gates.Y, "Z": gates.Z}
#: The Clifford that prepares the eigenstate of a signed Pauli from ``|+⟩``: ``C X C† = sign · P``.
_FROM_PLUS = {image["X"]: k for k, image in reversed(list(enumerate(clifford.PAULI_IMAGE)))}
_ATOL = 1e-10  # on matrices and states given by the user

#: Largest number of qubits that :meth:`StabilizerState.to_state_vector` expands.
MAX_EXPANDED = 20


def _signed_pauli(state: npt.ArrayLike) -> tuple[int, str]:
    """``(sign, P)`` for the eigenstate of ``sign · P``; ``InputError`` for any other state."""
    v = one_qubit_state(state)
    for name, pauli in _PAULIS.items():
        value = float(np.vdot(v, pauli @ v).real)
        if abs(abs(value) - 1) < _ATOL:
            return (1 if value > 0 else -1), name
    raise InputError("a stabiliser state holds only eigenstates of X, Y and Z, and the state given is none of them")


class StabilizerState:
    """A stabiliser state ``⊗_k C_k Π_{(i,j)} CZ_ij |+…+⟩`` of ``n >= 1`` qubits.

    Parameters
    ----------
    num_qubits
        ``n``.
    edges
        Pairs of distinct qubits, each at most once.
    cliffords
        ``n`` indices into :data:`~qassian.qubit.clifford.CLIFFORDS` (default: the identity on each qubit).

    Raises
    ------
    InputError
        ``num_qubits`` is not a positive integer, an edge is not a pair of distinct qubits or is repeated,
        or the Cliffords are not ``n`` indices in ``[0, 23]``.
    """

    __slots__ = ("_form",)

    def __init__(
        self, num_qubits: int, edges: Iterable[Sequence[int]] = (), cliffords: Sequence[int] | None = None
    ) -> None:
        n = _checks.integer("num_qubits", num_qubits, 1)
        indices = [0] * n if cliffords is None else list(cliffords)
        if len(indices) != n:
            raise InputError(f"cliffords must hold {n} indices, one per qubit, got {len(indices)}")
        for index in indices:
            clifford.clifford(index)  # checks the index
        form = GraphForm({q: frozenset() for q in range(n)}, {q: int(c) for q, c in enumerate(indices)})
        for edge in edges:
            pair = checked_qubits(edge, n)
            if len(pair) != 2 or pair[1] in form.adjacency[pair[0]]:
                raise InputError(f"edges must be different pairs of qubits, got {tuple(edge)}")
            form.toggle_edge(*pair)
        self._form = form

    @classmethod
    def _from_form(cls, form: GraphForm) -> StabilizerState:
        state = cls.__new__(cls)
        state._form = form
        return state

    @classmethod
    def zero(cls, n: int = 1) -> StabilizerState:
        """``|0…0⟩`` on ``n`` qubits."""
        return cls(n, cliffords=[_H] * n)

    @classmethod
    def plus(cls, n: int = 1) -> StabilizerState:
        """``|+…+⟩`` on ``n`` qubits."""
        return cls(n)

    @classmethod
    def single(cls, state: npt.ArrayLike) -> StabilizerState:
        """One qubit in ``state``, an eigenstate of ``X``, ``Y`` or ``Z``."""
        return cls(1, cliffords=[_FROM_PLUS[_signed_pauli(state)]])

    # ------------------------------------------------------------------------- views
    @property
    def num_qubits(self) -> int:
        """Number of qubits."""
        return len(self._form.cliffords)

    @property
    def edges(self) -> tuple[tuple[int, int], ...]:
        """The edges of the graph, sorted."""
        return tuple(sorted((a, b) for a, around in self._form.adjacency.items() for b in around if a < b))

    @property
    def cliffords(self) -> tuple[int, ...]:
        """The index of the Clifford on each qubit (applied after the edges)."""
        return tuple(self._form.cliffords[q] for q in range(self.num_qubits))

    def stabilizers(self) -> tuple[str, ...]:
        """``n`` independent generators ``C K_a C†`` of the stabiliser group, such as ``"+XZI"`` (qubit 0 first)."""
        generators = []
        for a in range(self.num_qubits):
            sign, letters = 1, ["I"] * self.num_qubits
            for q in (a, *self._form.adjacency[a]):
                s, letters[q] = clifford.PAULI_IMAGE[self._form.cliffords[q]]["X" if q == a else "Z"]
                sign *= s
            generators.append(("+" if sign > 0 else "-") + "".join(letters))
        return tuple(generators)

    def to_state_vector(self) -> StateVector:
        """The ``2^n`` amplitudes.

        Raises
        ------
        InputError
            More than 20 qubits.
        """
        n = self.num_qubits
        if n > MAX_EXPANDED:
            raise InputError(f"a state vector of {n} qubits is too large (at most {MAX_EXPANDED})")
        state = StateVector.plus(n)
        for edge in self.edges:
            state = state.apply(gates.CZ, edge)
        for q, index in enumerate(self.cliffords):
            state = state.apply(clifford.CLIFFORDS[index], [q])
        return state

    # ------------------------------------------------------------------------- operations
    def _copy(self) -> GraphForm:
        return GraphForm(self._form.adjacency, self._form.cliffords)

    def local_complement(self, qubit: int) -> StabilizerState:
        """The same state (up to a global phase) written on the graph complemented at ``qubit``.

        Parameters
        ----------
        qubit
            The qubit whose neighbours are joined when they were not, and separated when they were.
        """
        form = self._copy()
        form.local_complement(*checked_qubits([qubit], self.num_qubits))
        return self._from_form(form)

    def apply(self, gate: npt.ArrayLike, qubits: Sequence[int]) -> StabilizerState:
        """The state after ``gate`` on ``qubits``: any single-qubit Clifford, ``CZ``, ``CX`` or ``SWAP``.

        Parameters
        ----------
        gate
            The matrix (:mod:`~qassian.qubit.gates`, :data:`~qassian.qubit.clifford.CLIFFORDS`), up to a global
            phase for one qubit.
        qubits
            The qubits it acts on; the first is the control of ``CX``.

        Raises
        ------
        InputError
            The gate is not one of these.
        """
        qs = checked_qubits(qubits, self.num_qubits)
        form = self._copy()
        if len(qs) == 1:
            form.act_last(qs[0], clifford.index_of(np.asarray(gate)))
            return self._from_form(form)
        m = np.asarray(gate, dtype=complex)
        name = next((k for k, g in _TWO_QUBIT.items() if m.shape == g.shape and np.abs(m - g).max() < _ATOL), None)
        if name is None or len(qs) != 2:
            raise InputError("a gate on several qubits of a stabiliser state must be CZ, CX or SWAP")
        a, b = qs
        if name == "CZ":
            form.cz(a, b)
        else:  # CX_ab = H_b CZ_ab H_b, and SWAP is three CX
            for target in [b] if name == "CX" else [b, a, b]:
                form.act_last(target, _H)
                form.cz(a, b)
                form.act_last(target, _H)
        return self._from_form(form)

    def project(self, qubit: int, outcome_state: npt.ArrayLike) -> tuple[float, StabilizerState | None]:
        """Probability of finding ``qubit`` in ``outcome_state``, and the state of the other qubits.

        Parameters
        ----------
        qubit
            Measured qubit.
        outcome_state
            An eigenstate of ``X``, ``Y`` or ``Z``.

        Returns
        -------
        tuple
            ``(probability, rest)``, the probability 0, 1/2 or 1 exactly; ``rest`` is ``None`` when no qubit is
            left or the probability is 0.

        Raises
        ------
        InputError
            ``outcome_state`` is not an eigenstate of a Pauli.
        """
        (q,) = checked_qubits([qubit], self.num_qubits)
        sign, pauli = _signed_pauli(outcome_state)
        outcome = int(sign < 0)
        certain = self._form.certain_outcome(q, pauli)
        if certain is not None and certain != outcome:
            return 0.0, None
        probability = 0.5 if certain is None else 1.0
        if self.num_qubits == 1:
            return probability, None
        form = self._copy()
        form.measure(q, pauli, outcome)
        return probability, self._from_form(_relabelled(form, {k: k - (k > q) for k in form.cliffords}))

    def insert(self, position: int, state: npt.ArrayLike) -> StabilizerState:
        """The state with a new qubit in ``state`` at index ``position`` (``0`` to ``n``); later qubits move up.

        Parameters
        ----------
        position
            Index of the new qubit.
        state
            An eigenstate of ``X``, ``Y`` or ``Z``.
        """
        checked_position(position, self.num_qubits)
        index = _FROM_PLUS[_signed_pauli(state)]
        form = _relabelled(self._form, {k: k + (k >= position) for k in self._form.cliffords})
        form.adjacency[position] = frozenset()
        form.cliffords[position] = index
        return self._from_form(form)

    # ------------------------------------------------------------------------- expectations
    def expectation(self, paulis: Mapping[int, str]) -> int:
        """``⟨⊗_q P_q⟩`` of a product of Paulis: exactly ``-1``, ``0`` or ``1``.

        Parameters
        ----------
        paulis
            ``{qubit: "X", "Y" or "Z"}``; the identity on the others.

        Raises
        ------
        InputError
            A qubit that does not exist or an unknown Pauli.
        """
        if paulis:
            checked_qubits(list(paulis), self.num_qubits)
        if unknown := [p for p in paulis.values() if p not in _PAULIS]:
            raise InputError(f"a Pauli is 'X', 'Y' or 'Z', got {unknown[0]!r}")
        images = {q: self._form.on_graph(q, p) for q, p in paulis.items()}
        x = {q for q, (_, name) in images.items() if name in ("X", "Y")}
        z = {q for q, (_, name) in images.items() if name in ("Z", "Y")}
        odd: set[int] = set()
        for q in x:
            odd ^= self._form.adjacency[q]
        if odd != z:
            return 0
        edges = sum(len(self._form.adjacency[q] & x) for q in x) // 2
        negative = sum(sign < 0 for sign, _ in images.values())
        return -1 if (edges + len(x & z) // 2 + negative) % 2 else 1

    def isclose(self, other: StabilizerState) -> bool:
        """Whether the two states are the same up to a global phase (exact: every generator of ``other`` has
        expectation 1 here).

        Parameters
        ----------
        other
            Another stabiliser state.
        """
        if other.num_qubits != self.num_qubits:
            return False
        return all(
            self.expectation({q: p for q, p in enumerate(g[1:]) if p != "I"}) == (1 if g[0] == "+" else -1)
            for g in other.stabilizers()
        )

    def __repr__(self) -> str:
        return f"StabilizerState({self.num_qubits} qubits, {len(self.edges)} edges)"


def _relabelled(form: GraphForm, new: Mapping[int, int]) -> GraphForm:
    """``form`` with node ``k`` renamed ``new[k]``."""
    adjacency = {new[k]: frozenset(new[b] for b in around) for k, around in form.adjacency.items()}
    return GraphForm(adjacency, {new[k]: c for k, c in form.cliffords.items()})
