"""qassian.core.gf2 (Q3): rank, null space and linear systems over GF(2).

Independent reference: **enumeration**. For small matrices every vector of ``{0, 1}ⁿ`` is tried with
integer arithmetic modulo 2: the image has ``2^rank`` elements, the null space ``2^{n − rank}``, and a
target is solvable exactly when it is in the image. Results are exact, so no tolerance appears.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from qassian.core import gf2
from qassian.errors import InputError, ShapeError


def every_vector(n: int) -> np.ndarray:
    """The ``2ⁿ`` vectors of ``{0, 1}ⁿ``, one per row."""
    return np.array(list(itertools.product([0, 1], repeat=n)), dtype=int).reshape(2**n, n)


@pytest.mark.parametrize("seed", range(30))
def test_rank_null_space_and_solutions_agree_with_enumeration(seed):
    """Random matrices up to 6 x 7 (half of them made rank deficient): sizes of the image and of the null space,
    every vector of the null space, and every solvable and unsolvable target."""
    rng = np.random.default_rng(seed)
    m, n = int(rng.integers(1, 7)), int(rng.integers(1, 8))
    A = rng.integers(0, 2, (m, n))
    if seed % 2:  # each row a combination of at most two rows
        A = rng.integers(0, 2, (m, 2)) @ rng.integers(0, 2, (2, n)) % 2
    vectors = every_vector(n)
    image = {tuple(b) for b in vectors @ A.T % 2}
    assert len(image) == 2 ** gf2.rank(A)

    basis = gf2.null_space(A).astype(int)
    spanned = {tuple(v) for v in every_vector(len(basis)) @ basis % 2}
    assert spanned == {tuple(x) for x in vectors if not np.any(A @ x % 2)}
    assert len(basis) == n - gf2.rank(A)

    targets = every_vector(m).T
    solutions, solvable = gf2.solve(A, targets)
    assert [tuple(b) in image for b in targets.T] == solvable.tolist()
    assert np.array_equal((A @ solutions.astype(int) % 2)[:, solvable], targets[:, solvable])
    assert not solutions[:, ~solvable].any()


def test_gf2_differs_from_the_reals():
    """Three vectors with one 1 removed from (1, 1, 1): independent over the reals (determinant 2), of sum 0 over
    GF(2)."""
    A = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    assert round(np.linalg.det(np.array(A))) == 2
    assert gf2.rank(A) == 2 and gf2.null_space(A).tolist() == [[1, 1, 1]]


def test_empty_systems():
    """No equation: every target (of length 0) is solvable by 0. No unknown: only the target 0 is."""
    solutions, solvable = gf2.solve(np.zeros((0, 3)), np.zeros((0, 2)))
    assert solutions.shape == (3, 2) and not solutions.any() and solvable.all()
    _, solvable = gf2.solve(np.zeros((2, 0)), [[0, 1], [0, 0]])
    assert solvable.tolist() == [True, False]
    assert gf2.rank(np.zeros((2, 0))) == 0


def test_inputs_are_not_modified():
    """The elimination works on a copy."""
    A = np.array([[0, 1], [1, 1]], dtype=np.uint8)
    before = A.copy()
    gf2.rank(A), gf2.null_space(A), gf2.solve(A, A)
    assert np.array_equal(A, before)


def test_invalid_inputs():
    """A matrix that is not 2-D, entries other than 0 and 1, and sizes that do not match."""
    with pytest.raises(ShapeError, match="matrix must be a 2-D matrix"):
        gf2.rank([1, 0])
    with pytest.raises(InputError, match="only 0 and 1"):
        gf2.null_space([[2, 0]])
    with pytest.raises(InputError, match="targets must hold only 0 and 1"):
        gf2.solve([[1, 0]], [[0.5]])
    with pytest.raises(ShapeError, match="same number of rows, got 1 and 2"):
        gf2.solve([[1, 0]], [[1], [0]])
