"""Pure and mixed states of ``n`` qubits: :class:`StateVector` and :class:`DensityMatrix` (roadmap Q1).

Qubit ``0`` is the most significant bit: the amplitude of ``|b_0 b_1 … b_{n−1}⟩`` is entry
``Σ_k b_k 2^{n−1−k}`` of the vector, which is NumPy's C order when the vector is reshaped into one
axis of size 2 per qubit (graphix's order too). A gate on qubits ``(q_1, …, q_k)`` is a
``2^k x 2^k`` matrix whose first qubit is ``q_1``, the most significant. Operations return new states;
a state never changes.

A measurement in a plane (:mod:`qassian.qubit.gates`) is a projection on the state of its outcome:
:meth:`StateVector.project` returns the probability of the outcome and the state of the other
qubits, the measured one removed. Projecting on a state of probability zero gives probability 0 and
no state.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from ..core import linalg as la
from ..core._types import ComplexArray, FloatArray
from ..errors import InputError, ShapeError
from .channels import check_kraus

__all__ = ["DensityMatrix", "StateVector"]

NORM_ATOL = 1e-10  # tolerance on the norm or trace of a state given by the user


def _num_qubits(size: int, what: str) -> int:
    n = size.bit_length() - 1
    if size < 2 or 1 << n != size:
        raise ShapeError(f"{what} must have 2^n entries per axis for n >= 1 qubits, got {size}")
    return n


def checked_qubits(qubits: Sequence[int], n: int) -> list[int]:
    """``qubits`` as a list of distinct indices in ``[0, n)``, or ``InputError``."""
    qs = [int(q) for q in qubits]
    if not qs or len(set(qs)) != len(qs) or any(q < 0 or q >= n for q in qs):
        raise InputError(f"qubits must be distinct indices in [0, {n}), got {list(qubits)}")
    return qs


def checked_position(position: int, n: int) -> None:
    """``InputError`` unless a new qubit can take index ``position`` among ``n`` others."""
    if not 0 <= position <= n:
        raise InputError(f"position must be in [0, {n}], got {position}")


def _gate(matrix: npt.ArrayLike, k: int) -> ComplexArray:
    m = np.asarray(matrix, dtype=complex)
    if m.shape != (2**k, 2**k):
        raise ShapeError(f"a gate on {k} qubit(s) is a {2**k} x {2**k} matrix, got shape {m.shape}")
    return m.reshape((2,) * (2 * k))


def apply_to_axes(tensor: np.ndarray, gate: np.ndarray, axes: list[int]) -> np.ndarray:
    """``gate`` (one axis of size 2 per output and per input qubit) contracted with ``tensor`` on ``axes``."""
    k = len(axes)
    out = np.tensordot(gate, tensor, axes=(list(range(k, 2 * k)), axes))
    return np.moveaxis(out, list(range(k)), axes)


def one_qubit_state(vector: npt.ArrayLike) -> ComplexArray:
    """``vector`` as a normalised state of one qubit, or ``ShapeError`` or ``InputError``."""
    v = np.asarray(vector, dtype=complex)
    if v.shape != (2,):
        raise ShapeError(f"a single-qubit state is a vector of 2 entries, got shape {v.shape}")
    norm = float(np.vdot(v, v).real)
    if abs(norm - 1) > NORM_ATOL:
        raise InputError(f"a single-qubit state must have unit norm, got {norm:.6g}")
    return v


class StateVector:
    """A pure state of ``n >= 1`` qubits.

    Parameters
    ----------
    vector
        ``2^n`` amplitudes, qubit 0 the most significant bit; normalised to 1e-10.

    Raises
    ------
    ShapeError
        The length is not a power of two (at least 2).
    InputError
        The vector is not normalised or has non-finite entries.
    """

    __slots__ = ("_tensor",)

    def __init__(self, vector: npt.ArrayLike):
        v = np.array(vector, dtype=complex).reshape(-1)
        n = _num_qubits(v.size, "a state vector")
        if not np.all(np.isfinite(v)):
            raise InputError("a state vector has non-finite entries")
        norm = float(np.vdot(v, v).real)
        if abs(norm - 1) > NORM_ATOL:
            raise InputError(f"a state vector must have unit norm, got {norm:.6g}")
        self._tensor = v.reshape((2,) * n)
        self._tensor.setflags(write=False)

    @classmethod
    def _from_tensor(cls, tensor: np.ndarray) -> StateVector:
        return cls(tensor.reshape(-1))

    @classmethod
    def zero(cls, n: int = 1) -> StateVector:
        """``|0…0⟩`` on ``n`` qubits."""
        v = np.zeros(2**n, dtype=complex)
        v[0] = 1
        return cls(v)

    @classmethod
    def plus(cls, n: int = 1) -> StateVector:
        """``|+…+⟩`` on ``n`` qubits."""
        return cls(np.full(2**n, 2 ** (-n / 2), dtype=complex))

    @property
    def num_qubits(self) -> int:
        """Number of qubits."""
        return self._tensor.ndim

    @property
    def vector(self) -> ComplexArray:
        """The ``2^n`` amplitudes (a read-only view)."""
        return self._tensor.reshape(-1)

    def apply(self, gate: npt.ArrayLike, qubits: Sequence[int]) -> StateVector:
        """The state after ``gate`` on ``qubits`` (the first of them the most significant bit of the gate).

        Parameters
        ----------
        gate
            ``2^k x 2^k`` unitary for ``k`` qubits (not checked: a gate matrix comes from :mod:`.gates`).
        qubits
            The ``k`` qubits it acts on.
        """
        qs = checked_qubits(qubits, self.num_qubits)
        return StateVector._from_tensor(apply_to_axes(self._tensor, _gate(gate, len(qs)), qs))

    def project(self, qubit: int, outcome_state: npt.ArrayLike) -> tuple[float, StateVector | None]:
        """Probability of finding ``qubit`` in ``outcome_state``, and the normalised state of the other qubits.

        Parameters
        ----------
        qubit
            Measured qubit.
        outcome_state
            The single-qubit state of the outcome (:func:`~qassian.qubit.gates.measurement_basis`).

        Returns
        -------
        tuple
            ``(probability, rest)``; ``rest`` is ``None`` when no qubit is left or the probability is 0.
        """
        (q,) = checked_qubits([qubit], self.num_qubits)
        bra = one_qubit_state(outcome_state).conj()
        rest = np.tensordot(bra, self._tensor, axes=([0], [q]))
        probability = float(np.vdot(rest, rest).real)
        if self.num_qubits == 1 or probability == 0.0:
            return probability, None
        return probability, StateVector._from_tensor(rest / np.sqrt(probability))

    def insert(self, position: int, state: npt.ArrayLike) -> StateVector:
        """The state with a new qubit in ``state`` at index ``position`` (``0`` to ``n``); later qubits move up.

        Parameters
        ----------
        position
            Index of the new qubit.
        state
            Its single-qubit state.
        """
        checked_position(position, self.num_qubits)
        product = np.multiply.outer(self._tensor, one_qubit_state(state))
        return StateVector._from_tensor(np.moveaxis(product, -1, position))

    def expectation(self, observable: npt.ArrayLike, qubits: Sequence[int]) -> float:
        """``⟨ψ|O|ψ⟩`` for a Hermitian ``O`` on ``qubits`` (real part).

        Parameters
        ----------
        observable
            ``2^k x 2^k`` Hermitian matrix.
        qubits
            The ``k`` qubits it acts on.
        """
        qs = checked_qubits(qubits, self.num_qubits)
        image = apply_to_axes(self._tensor, _gate(observable, len(qs)), qs)
        return float(np.vdot(self._tensor, image).real)

    def density_matrix(self) -> DensityMatrix:
        """``|ψ⟩⟨ψ|``."""
        v = self.vector
        return DensityMatrix(np.outer(v, v.conj()))

    def isclose(self, other: StateVector, atol: float = 1e-10) -> bool:
        """Equal up to a global phase: ``|⟨φ|ψ⟩| = 1`` within ``atol``.

        Parameters
        ----------
        other
            Another state vector.
        atol
            Tolerance on ``1 − |⟨φ|ψ⟩|``.
        """
        if other.num_qubits != self.num_qubits:
            return False
        return bool(1 - abs(np.vdot(other.vector, self.vector)) <= atol)

    def __repr__(self) -> str:
        return f"StateVector({self.num_qubits} qubits)"


class DensityMatrix:
    """A mixed state of ``n >= 1`` qubits.

    Parameters
    ----------
    matrix
        ``2^n x 2^n`` Hermitian, positive semi-definite matrix of trace 1 (each to 1e-10).

    Raises
    ------
    ShapeError
        The matrix is not square of a power-of-two size.
    InputError
        It is not Hermitian, not positive semi-definite or not of trace 1.
    """

    __slots__ = ("_tensor",)

    def __init__(self, matrix: npt.ArrayLike, *, check: bool = True):
        rho = np.array(matrix, dtype=complex)
        if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
            raise ShapeError(f"a density matrix is square, got shape {rho.shape}")
        n = _num_qubits(rho.shape[0], "a density matrix")
        if check:
            if not np.all(np.isfinite(rho)):
                raise InputError("a density matrix has non-finite entries")
            if np.abs(rho - rho.conj().T).max() > NORM_ATOL:
                raise InputError("a density matrix must be Hermitian")
            trace = float(np.trace(rho).real)
            if abs(trace - 1) > NORM_ATOL:
                raise InputError(f"a density matrix must have trace 1, got {trace:.6g}")
            lowest = float(la.eigvalsh(rho)[0])
            if lowest < -NORM_ATOL:
                raise InputError(f"a density matrix must be positive semi-definite, lowest eigenvalue {lowest:.3g}")
        self._tensor = rho.reshape((2,) * (2 * n))
        self._tensor.setflags(write=False)

    @classmethod
    def _from_tensor(cls, tensor: np.ndarray) -> DensityMatrix:
        """A density matrix computed by an operation of this class (positivity and trace kept by construction)."""
        d = 2 ** (tensor.ndim // 2)
        return cls(tensor.reshape(d, d), check=False)

    @classmethod
    def zero(cls, n: int = 1) -> DensityMatrix:
        """``|0…0⟩⟨0…0|`` on ``n`` qubits."""
        return StateVector.zero(n).density_matrix()

    @classmethod
    def plus(cls, n: int = 1) -> DensityMatrix:
        """``|+…+⟩⟨+…+|`` on ``n`` qubits."""
        return StateVector.plus(n).density_matrix()

    @property
    def num_qubits(self) -> int:
        """Number of qubits."""
        return self._tensor.ndim // 2

    @property
    def matrix(self) -> ComplexArray:
        """The ``2^n x 2^n`` matrix (a read-only view)."""
        d = 2**self.num_qubits
        return self._tensor.reshape(d, d)

    def _sandwich(self, ket: np.ndarray, qs: list[int]) -> np.ndarray:
        """``A ρ A†`` with ``A`` = ``ket`` (as a tensor) on ``qs``."""
        n = self.num_qubits
        out = apply_to_axes(self._tensor, ket, qs)
        return apply_to_axes(out, ket.conj(), [n + q for q in qs])

    def apply(self, gate: npt.ArrayLike, qubits: Sequence[int]) -> DensityMatrix:
        """``U ρ U†`` for a gate ``U`` on ``qubits``.

        Parameters
        ----------
        gate
            ``2^k x 2^k`` unitary.
        qubits
            The ``k`` qubits it acts on.
        """
        qs = checked_qubits(qubits, self.num_qubits)
        return DensityMatrix._from_tensor(self._sandwich(_gate(gate, len(qs)), qs))

    def apply_kraus(self, kraus: Sequence[npt.ArrayLike] | npt.ArrayLike, qubits: Sequence[int]) -> DensityMatrix:
        """``Σ_k K_k ρ K_k†`` on ``qubits``.

        Parameters
        ----------
        kraus
            Kraus operators, ``2^k x 2^k`` each, with ``Σ K†K = I`` (checked).
        qubits
            The ``k`` qubits they act on.
        """
        qs = checked_qubits(qubits, self.num_qubits)
        ks = check_kraus(kraus)
        total = sum(self._sandwich(_gate(k, len(qs)), qs) for k in ks)
        return DensityMatrix._from_tensor(np.asarray(total))

    def project(self, qubit: int, outcome_state: npt.ArrayLike) -> tuple[float, DensityMatrix | None]:
        """Probability ``⟨v|ρ_q|v⟩`` of finding ``qubit`` in ``outcome_state`` and the normalised state of the others.

        Parameters
        ----------
        qubit
            Measured qubit.
        outcome_state
            The single-qubit state of the outcome.

        Returns
        -------
        tuple
            ``(probability, rest)``; ``rest`` is ``None`` when no qubit is left or the probability is 0.
        """
        n = self.num_qubits
        (q,) = checked_qubits([qubit], n)
        v = one_qubit_state(outcome_state)
        rest = np.tensordot(v.conj(), self._tensor, axes=([0], [q]))  # ket axis of q removed
        rest = np.tensordot(rest, v, axes=([n - 1 + q], [0]))  # bra axis of q (now at n − 1 + q)
        d = 2 ** (n - 1)
        probability = float(np.real(np.trace(rest.reshape(d, d)))) if n > 1 else float(np.real(rest))
        if n == 1 or probability <= 0.0:
            return max(probability, 0.0), None
        return probability, DensityMatrix._from_tensor(rest / probability)

    def insert(self, position: int, state: npt.ArrayLike) -> DensityMatrix:
        """The state with a new qubit in the pure ``state`` at index ``position`` (``0`` to ``n``).

        Parameters
        ----------
        position
            Index of the new qubit.
        state
            Its single-qubit state vector.
        """
        n = self.num_qubits
        checked_position(position, n)
        v = one_qubit_state(state)
        product = np.multiply.outer(self._tensor, np.outer(v, v.conj()))  # new ket axis 2n, bra axis 2n + 1
        axes = list(range(2 * n))
        order = [*axes[:position], 2 * n, *axes[position:n], *axes[n : n + position], 2 * n + 1, *axes[n + position :]]
        return DensityMatrix._from_tensor(np.transpose(product, order))

    def expectation(self, observable: npt.ArrayLike, qubits: Sequence[int]) -> float:
        """``tr(ρ O)`` for a Hermitian ``O`` on ``qubits`` (real part).

        Parameters
        ----------
        observable
            ``2^k x 2^k`` Hermitian matrix.
        qubits
            The ``k`` qubits it acts on.
        """
        qs = checked_qubits(qubits, self.num_qubits)
        image = apply_to_axes(self._tensor, _gate(observable, len(qs)), qs)
        d = 2**self.num_qubits
        return float(np.real(np.trace(image.reshape(d, d))))

    def purity(self) -> float:
        """``tr ρ²``."""
        rho = self.matrix
        return float(np.real(np.vdot(rho, rho)))

    def eigenvalues(self) -> FloatArray:
        """Eigenvalues of ``ρ``, ascending."""
        return la.eigvalsh(self.matrix)

    def isclose(self, other: DensityMatrix, atol: float = 1e-10) -> bool:
        """Entry-wise equal within ``atol``.

        Parameters
        ----------
        other
            Another density matrix.
        atol
            Absolute tolerance.
        """
        return other.num_qubits == self.num_qubits and bool(np.abs(other.matrix - self.matrix).max() <= atol)

    def __repr__(self) -> str:
        return f"DensityMatrix({self.num_qubits} qubits)"
