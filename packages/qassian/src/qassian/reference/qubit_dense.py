"""Dense qubit oracle: full ``2^n x 2^n`` operators built entry by entry (independent of ``qassian.qubit``).

Nothing here uses tensor contractions or the matrices of qassian. Every gate is written from its
definition (``exp(−iθP/2)`` with SciPy's ``expm``, controlled gates from projectors) and embedded in
the full space by looping over basis states; a measurement in a plane takes the eigenvectors of its
observable ``cos α A + sin α B`` from ``numpy.linalg.eigh``; a measured qubit is removed by summing
amplitudes over its value. Qubit ``0`` is the most significant bit. Slow, small and plain: for tests.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm

__all__ = ["apply", "embed", "gate", "kraus", "measure", "plane_observable", "prepare", "zero"]

_PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
_P0 = np.array([[1, 0], [0, 0]], dtype=complex)  # |0⟩⟨0|
_P1 = np.array([[0, 0], [0, 1]], dtype=complex)  # |1⟩⟨1|


def gate(name: str, **params: float) -> np.ndarray:
    """The matrix of a gate from its definition.

    Parameters
    ----------
    name
        ``I``, ``X``, ``Y``, ``Z``, ``H``, ``S``, ``SDG``, ``RX``, ``RY``, ``RZ``, ``CZ``, ``CX`` (first qubit the
        control), ``SWAP``, ``RZZ`` or ``CCX`` (third qubit the target).
    **params
        ``theta`` for the rotations and ``RZZ``.
    """
    if name in _PAULI:
        return _PAULI[name]
    if name == "H":
        return np.asarray((_PAULI["X"] + _PAULI["Z"]) / math.sqrt(2))
    if name == "S":
        return np.asarray(expm(-1j * math.pi / 4 * _PAULI["Z"]) * np.exp(1j * math.pi / 4))  # diag(1, i)
    if name == "SDG":
        return np.asarray(expm(1j * math.pi / 4 * _PAULI["Z"]) * np.exp(-1j * math.pi / 4))
    if name in ("RX", "RY", "RZ"):
        return np.asarray(expm(-0.5j * params["theta"] * _PAULI[name[1]]))
    if name == "CZ":
        return np.asarray(np.kron(_P0, _PAULI["I"]) + np.kron(_P1, _PAULI["Z"]))
    if name == "CX":
        return np.asarray(np.kron(_P0, _PAULI["I"]) + np.kron(_P1, _PAULI["X"]))
    if name == "SWAP":
        return np.asarray(sum(np.kron(_PAULI[p], _PAULI[p]) for p in "IXYZ")) / 2
    if name == "RZZ":
        return np.asarray(expm(-0.5j * params["theta"] * np.kron(_PAULI["Z"], _PAULI["Z"])))
    if name == "CCX":  # I, plus X − I on the target when both controls are 1
        return np.asarray(np.eye(8) + np.kron(np.kron(_P1, _P1), _PAULI["X"] - _PAULI["I"]))
    raise KeyError(name)


def zero(n: int) -> np.ndarray:
    """``|0…0⟩`` as a vector of ``2^n`` amplitudes.

    Parameters
    ----------
    n
        Number of qubits.
    """
    v = np.zeros(2**n, dtype=complex)
    v[0] = 1
    return v


def _bits(index: int, n: int) -> list[int]:
    return [(index >> (n - 1 - q)) & 1 for q in range(n)]


def _index(bits: list[int]) -> int:
    n = len(bits)
    return sum(b << (n - 1 - q) for q, b in enumerate(bits))


def embed(matrix: np.ndarray, qubits: list[int], n: int) -> np.ndarray:
    """The ``2^n x 2^n`` operator of ``matrix`` acting on ``qubits`` (the first the most significant).

    Parameters
    ----------
    matrix
        ``2^k x 2^k`` operator.
    qubits
        The ``k`` qubits it acts on.
    n
        Number of qubits of the register.
    """
    k = len(qubits)
    full = np.zeros((2**n, 2**n), dtype=complex)
    for col in range(2**n):
        bits = _bits(col, n)
        sub_in = sum(bits[q] << (k - 1 - j) for j, q in enumerate(qubits))
        for sub_out in range(2**k):
            amplitude = matrix[sub_out, sub_in]
            if amplitude == 0:
                continue
            out = list(bits)
            for j, q in enumerate(qubits):
                out[q] = (sub_out >> (k - 1 - j)) & 1
            full[_index(out), col] += amplitude
    return full


def apply(psi: np.ndarray, matrix: np.ndarray, qubits: list[int]) -> np.ndarray:
    """``U ψ`` for a state vector, or ``U ρ U†`` for a density matrix.

    Parameters
    ----------
    psi
        State vector (1-D) or density matrix (2-D).
    matrix
        The gate.
    qubits
        The qubits it acts on.
    """
    n = int(math.log2(psi.shape[0]))
    U = embed(matrix, qubits, n)
    return np.asarray(U @ psi if psi.ndim == 1 else U @ psi @ U.conj().T)


def kraus(rho: np.ndarray, operators: list[np.ndarray], qubits: list[int]) -> np.ndarray:
    """``Σ K ρ K†`` on ``qubits``.

    Parameters
    ----------
    rho
        Density matrix.
    operators
        Kraus operators.
    qubits
        The qubits they act on.
    """
    n = int(math.log2(rho.shape[0]))
    full = [embed(K, qubits, n) for K in operators]
    return np.asarray(sum(K @ rho @ K.conj().T for K in full))


def plane_observable(plane: str, angle: float) -> np.ndarray:
    """``cos α A + sin α B`` with ``(A, B) = (X, Y)``, ``(Z, Y)``, ``(Z, X)`` for ``XY``, ``YZ``, ``XZ``.

    Parameters
    ----------
    plane
        ``"XY"``, ``"YZ"`` or ``"XZ"``.
    angle
        ``α`` in radians.
    """
    a, b = {"XY": ("X", "Y"), "YZ": ("Z", "Y"), "XZ": ("Z", "X")}[plane]
    return math.cos(angle) * _PAULI[a] + math.sin(angle) * _PAULI[b]


def _outcome_vector(plane: str, angle: float, bit: int) -> np.ndarray:
    _, V = np.linalg.eigh(plane_observable(plane, angle))  # eigenvalues −1, +1 ascending
    return V[:, 1] if bit == 0 else V[:, 0]


def measure(psi: np.ndarray, qubit: int, plane: str, angle: float, bit: int) -> tuple[float, np.ndarray | None]:
    """Probability of ``bit`` and the normalised state of the other qubits (``None`` if none is left).

    Outcome 0 is the eigenvalue ``+1`` of the plane's observable.

    Parameters
    ----------
    psi
        State vector or density matrix.
    qubit
        Measured qubit.
    plane, angle
        The measurement.
    bit
        The outcome.
    """
    n = int(math.log2(psi.shape[0]))
    v = _outcome_vector(plane, angle, bit)
    if psi.ndim == 1:
        rest = np.zeros(2 ** (n - 1), dtype=complex)
        for index in range(2**n):
            bits = _bits(index, n)
            b = bits.pop(qubit)
            rest[_index(bits)] += np.conj(v[b]) * psi[index]  # _index([]) is 0 when no qubit is left
        p = float(np.vdot(rest, rest).real)
        return p, (rest / math.sqrt(p) if n > 1 and p > 0 else None)
    rest_m = np.zeros((2 ** (n - 1), 2 ** (n - 1)), dtype=complex)
    for i in range(2**n):
        bi = _bits(i, n)
        a = bi.pop(qubit)
        for j in range(2**n):
            bj = _bits(j, n)
            c = bj.pop(qubit)
            rest_m[_index(bi), _index(bj)] += np.conj(v[a]) * psi[i, j] * v[c]
    p = float(np.trace(rest_m).real)
    return p, (rest_m / p if n > 1 and p > 0 else None)


def prepare(psi: np.ndarray, qubit: int, single: np.ndarray) -> np.ndarray:
    """A new qubit in ``single`` inserted at index ``qubit`` (the later ones move up).

    Parameters
    ----------
    psi
        State vector or density matrix.
    qubit
        Index of the new qubit.
    single
        Its single-qubit state vector.
    """
    n = int(math.log2(psi.shape[0]))
    if psi.ndim == 1:
        out = np.zeros(2 ** (n + 1), dtype=complex)
        for index in range(2**n):
            bits = _bits(index, n)
            for b in (0, 1):
                out[_index([*bits[:qubit], b, *bits[qubit:]])] += single[b] * psi[index]
        return out
    out_m = np.zeros((2 ** (n + 1), 2 ** (n + 1)), dtype=complex)
    for i in range(2**n):
        bi = _bits(i, n)
        for j in range(2**n):
            bj = _bits(j, n)
            for a in (0, 1):
                for c in (0, 1):
                    out_m[_index([*bi[:qubit], a, *bi[qubit:]]), _index([*bj[:qubit], c, *bj[qubit:]])] += (
                        single[a] * np.conj(single[c]) * psi[i, j]
                    )
    return out_m
