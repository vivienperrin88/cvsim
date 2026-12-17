"""Linear algebra over GF(2), the field of two elements (roadmap Q3).

Vectors and matrices hold 0 and 1; addition is exclusive or, multiplication is *and*. Nothing is
rounded, so ranks and solutions are exact. The corrections of qubit measurement patterns are the
solutions of such systems (:mod:`qassian.mbqc.qubit_flows`).

Everything rests on one elimination, :func:`_reduce`, which brings a matrix to reduced row echelon
form (each pivot is the only 1 of its column) with ``O(m n r)`` bit operations for an ``m x n`` matrix of
rank ``r``; NumPy does each row update at once.

Example
-------
>>> from qassian.core import gf2
>>> solutions, solvable = gf2.solve([[1, 1], [1, 1]], [[1, 1], [1, 0]])
>>> solvable.tolist()      # x0 + x1 = 1 has a solution; x0 + x1 = 1 and = 0 has none
[True, False]
>>> solutions[:, 0].tolist()
[1, 0]
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..errors import InputError, ShapeError

__all__ = ["null_space", "rank", "solve"]


def _bits(name: str, matrix: npt.ArrayLike) -> np.ndarray:
    """``matrix`` as a new 2-D ``uint8`` array of 0 and 1."""
    a = np.asarray(matrix)
    if a.ndim != 2:
        raise ShapeError(f"{name} must be a 2-D matrix, got shape {a.shape}")
    if a.size and not np.all((a == 0) | (a == 1)):
        raise InputError(f"{name} must hold only 0 and 1")
    return a.astype(np.uint8)


def _reduce(a: np.ndarray, columns: int) -> list[int]:
    """Bring ``a`` to reduced row echelon form in its first ``columns`` columns, in place; return the pivot columns.

    Row ``k`` of the result holds the pivot of column ``pivots[k]``.
    """
    pivots: list[int] = []
    for column in range(columns):
        row = len(pivots)
        candidates = np.flatnonzero(a[row:, column])
        if candidates.size == 0:
            continue
        pivot = row + int(candidates[0])
        a[[row, pivot]] = a[[pivot, row]]
        others = np.flatnonzero(a[:, column])
        a[others[others != row]] ^= a[row]
        pivots.append(column)
    return pivots


def rank(matrix: npt.ArrayLike) -> int:
    """The rank of ``matrix`` over GF(2).

    Parameters
    ----------
    matrix
        ``m x n`` matrix of 0 and 1.

    Raises
    ------
    ShapeError, InputError
        ``matrix`` is not 2-D, or holds something else than 0 and 1.
    """
    a = _bits("matrix", matrix)
    return len(_reduce(a, a.shape[1]))


def null_space(matrix: npt.ArrayLike) -> np.ndarray:
    """A basis of the solutions of ``A x = 0`` over GF(2), one per row.

    Parameters
    ----------
    matrix
        ``m x n`` matrix of 0 and 1.

    Returns
    -------
    numpy.ndarray
        ``(n - rank) x n`` matrix: row ``k`` sets the ``k``-th free variable to 1 and the others to 0.

    Raises
    ------
    ShapeError, InputError
        ``matrix`` is not 2-D, or holds something else than 0 and 1.
    """
    a = _bits("matrix", matrix)
    n = a.shape[1]
    pivots = _reduce(a, n)
    free = [c for c in range(n) if c not in pivots]
    basis = np.zeros((len(free), n), dtype=np.uint8)
    for k, column in enumerate(free):
        basis[k, column] = 1
        basis[k, pivots] = a[: len(pivots), column]  # each pivot variable equals the free one's entry
    return basis


def solve(matrix: npt.ArrayLike, targets: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """One solution of ``A x = b`` over GF(2) for every column ``b`` of ``targets``, with a single elimination.

    Parameters
    ----------
    matrix
        ``m x n`` matrix ``A`` of 0 and 1.
    targets
        ``m x k`` matrix whose columns are the right-hand sides.

    Returns
    -------
    solutions, solvable
        The ``n x k`` matrix of solutions, in which every free variable is 0, and ``k`` booleans: column
        ``j`` of ``solutions`` is a solution when ``solvable[j]``, and zero otherwise.

    Raises
    ------
    ShapeError, InputError
        The matrices are not 2-D with the same number of rows, or hold something else than 0 and 1.
    """
    a, b = _bits("matrix", matrix), _bits("targets", targets)
    if a.shape[0] != b.shape[0]:
        raise ShapeError(f"matrix and targets must have the same number of rows, got {a.shape[0]} and {b.shape[0]}")
    n = a.shape[1]
    augmented = np.hstack([a, b])
    pivots = _reduce(augmented, n)
    reduced = augmented[:, n:]
    solvable = ~np.any(reduced[len(pivots) :], axis=0)  # a row 0 = 1 is left when b is out of reach
    solutions = np.zeros((n, b.shape[1]), dtype=np.uint8)
    solutions[pivots] = reduced[: len(pivots)]
    solutions[:, ~solvable] = 0
    return solutions, solvable
