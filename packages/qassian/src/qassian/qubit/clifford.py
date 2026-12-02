"""The 24 single-qubit Clifford gates, in graphix's order, and their tables (roadmap Q1).

A single-qubit Clifford gate maps the Paulis to signed Paulis under conjugation; up to a global
phase there are 24 of them. Clifford ``k`` here is graphix's ``Clifford(k)`` (graphix 0.4.1, so that a
pattern's Clifford commands compare index for index; owner's decision for Q1). Each is defined by the
word in ``I, X, Y, Z, S, S†, H`` that graphix gives for it, multiplied with the matrices of
:mod:`qassian.qubit.gates`: ``WORDS[k] = ("S", "H", "S")`` means ``S H S`` as a matrix product. The
global phase of each matrix is therefore that of its word, which may differ from graphix's matrix
(graphix's tests and ours compare up to phase).

The tables are computed here from the matrices, not copied:

* :data:`MULTIPLY` ``[i][j]`` is the index of ``C_i C_j`` (up to phase);
* :data:`INVERSE` ``[i]`` the index of ``C_i†``;
* :data:`PAULI_IMAGE` ``[i][P]`` the signed Pauli ``C_i P C_i†`` for ``P`` in ``"X"``, ``"Y"``, ``"Z"``,
  as ``(sign, name)``.
"""

from __future__ import annotations

from functools import reduce

import numpy as np

from ..core._types import ComplexArray
from ..errors import InputError
from . import gates

__all__ = ["CLIFFORDS", "INVERSE", "MULTIPLY", "NAMES", "PAULI_IMAGE", "WORDS", "clifford", "index_of"]

#: graphix's word for each Clifford, in graphix's order (index 0 to 23).
WORDS: tuple[tuple[str, ...], ...] = (
    ("I",),
    ("X",),
    ("Y",),
    ("Z",),
    ("S",),
    ("SDG",),
    ("H",),
    ("SDG", "H", "SDG"),
    ("H", "Z"),
    ("SDG", "X"),
    ("S", "X"),
    ("H", "Y"),
    ("H", "X"),
    ("SDG", "H", "S"),
    ("S", "H", "SDG"),
    ("S", "H", "S"),
    ("H", "SDG"),
    ("H", "SDG", "X"),
    ("H", "S", "X"),
    ("H", "S"),
    ("S", "H"),
    ("SDG", "H"),
    ("S", "H", "Y"),
    ("SDG", "H", "Y"),
)

#: Names of the Cliffords: the gate for a word of one letter, the word otherwise (``"S H S"``).
NAMES: tuple[str, ...] = tuple(" ".join(w) for w in WORDS)

_LETTERS = {"I": gates.I, "X": gates.X, "Y": gates.Y, "Z": gates.Z, "S": gates.S, "SDG": gates.SDG, "H": gates.H}
_PAULIS = {"X": gates.X, "Y": gates.Y, "Z": gates.Z}


def _matrix(word: tuple[str, ...]) -> ComplexArray:
    m = reduce(np.matmul, (_LETTERS[letter] for letter in word))
    m = np.array(m, dtype=complex)
    m.setflags(write=False)
    return m


#: The 24 matrices, ``CLIFFORDS[k]`` the product of ``WORDS[k]``.
CLIFFORDS: tuple[ComplexArray, ...] = tuple(_matrix(w) for w in WORDS)


def _equal_up_to_phase(a: ComplexArray, b: ComplexArray) -> bool:
    """``a = e^{iφ} b`` for unitary ``a``, ``b``: ``|tr(b† a)| = 2``."""
    return bool(abs(abs(np.trace(b.conj().T @ a)) - 2.0) < 1e-9)


def index_of(matrix: ComplexArray) -> int:
    """The index of the Clifford equal to ``matrix`` up to a global phase.

    Parameters
    ----------
    matrix
        A ``2 x 2`` unitary.

    Raises
    ------
    InputError
        ``matrix`` is not a single-qubit Clifford gate.
    """
    m = np.asarray(matrix, dtype=complex)
    if m.shape != (2, 2):
        raise InputError(f"a single-qubit gate is a 2 x 2 matrix, got shape {m.shape}")
    for k, c in enumerate(CLIFFORDS):
        if _equal_up_to_phase(m, c):
            return k
    raise InputError("the matrix is not a single-qubit Clifford gate (up to a global phase)")


def clifford(index: int) -> ComplexArray:
    """The matrix of Clifford ``index`` (graphix's order).

    Parameters
    ----------
    index
        0 to 23.

    Raises
    ------
    InputError
        ``index`` is not an integer in ``[0, 23]``.
    """
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < 24:
        raise InputError(f"a Clifford index is an integer in [0, 23], got {index!r}")
    return CLIFFORDS[int(index)]


def _pauli_image(c: ComplexArray, pauli: ComplexArray) -> tuple[int, str]:
    image = c @ pauli @ c.conj().T
    for name, p in _PAULIS.items():
        for sign in (1, -1):
            if np.allclose(image, sign * p, rtol=0, atol=1e-12):
                return sign, name
    raise AssertionError("a Clifford maps a Pauli to a signed Pauli")  # pragma: no cover - checked by the tests


#: ``MULTIPLY[i][j]``: the index of ``C_i C_j``.
MULTIPLY: tuple[tuple[int, ...], ...] = tuple(tuple(index_of(a @ b) for b in CLIFFORDS) for a in CLIFFORDS)
#: ``INVERSE[i]``: the index of ``C_i†``.
INVERSE: tuple[int, ...] = tuple(index_of(c.conj().T) for c in CLIFFORDS)
#: ``PAULI_IMAGE[i][P]``: ``C_i P C_i† = sign · Q`` as ``(sign, Q)``.
PAULI_IMAGE: tuple[dict[str, tuple[int, str]], ...] = tuple(
    {name: _pauli_image(c, p) for name, p in _PAULIS.items()} for c in CLIFFORDS
)
