"""Stabiliser oracle: the generators of the stabiliser group as bit strings (independent of ``qassian.qubit``).

The method of D. Gottesman (Heisenberg picture), without the destabilisers of S. Aaronson and
D. Gottesman, Phys. Rev. A 70, 052328 (2004): ``n`` commuting Paulis ``i^p Π_k X_k^{x_k} Z_k^{z_k}`` that fix the
state, as integers ``x`` and ``z`` (bit ``k`` for qubit ``k``) and ``p`` modulo 4. A gate conjugates every
generator; a measurement replaces the generators that anticommute with the measured Pauli, or, when
all commute, finds its sign by Gaussian elimination. No graph and no local Cliffords, so it shares
no step with :mod:`qassian.qubit.graph_form`. Slow and plain: for tests.
"""

from __future__ import annotations

__all__ = ["Tableau"]

Row = tuple[int, int, int]  # x, z, p


def _times(a: Row, b: Row) -> Row:
    """The product ``a b``: ``X_b`` passes ``Z_a`` with the sign ``(−1)^{|z_a ∧ x_b|}``."""
    return a[0] ^ b[0], a[1] ^ b[1], (a[2] + b[2] + 2 * (a[1] & b[0]).bit_count()) % 4


def _anticommute(a: Row, b: Row) -> bool:
    return bool(((a[0] & b[1]).bit_count() + (a[1] & b[0]).bit_count()) % 2)


class Tableau:
    """The stabiliser group of ``n`` qubits, ``|0…0⟩`` at the start (generators ``Z_k``). Changed in place."""

    def __init__(self, n: int):
        self.n = n
        self.rows: list[Row] = [(0, 1 << k, 0) for k in range(n)]

    def h(self, q: int) -> None:
        """``H``: exchanges ``X`` and ``Z``; ``XZ → ZX = −XZ``."""
        bit = 1 << q
        rows = []
        for x, z, p in self.rows:
            xq, zq = x & bit, z & bit
            rows.append((x ^ xq ^ zq, z ^ zq ^ xq, (p + (2 if xq and zq else 0)) % 4))
        self.rows = rows

    def s(self, q: int) -> None:
        """``S``: ``X → Y = iXZ``, ``Z → Z``; so ``X^x Z^z → i^x X^x Z^{z+x}``."""
        bit = 1 << q
        self.rows = [(x, z ^ (x & bit), (p + (1 if x & bit else 0)) % 4) for x, z, p in self.rows]

    def cz(self, a: int, b: int) -> None:
        """``CZ``: ``X_a → X_a Z_b``, ``X_b → Z_a X_b``; with both ``X``, one ``Z`` passes one ``X``."""
        rows = []
        for x, z, p in self.rows:
            xa, xb = x >> a & 1, x >> b & 1
            rows.append((x, z ^ (xa << b) ^ (xb << a), (p + 2 * (xa & xb)) % 4))
        self.rows = rows

    def measure(self, q: int, pauli: str, outcome: int) -> float:
        """Probability of ``outcome`` (0 for ``+1``) of ``pauli`` on ``q``; projects the state when it is possible."""
        bit = 1 << q
        x, z, p = {"X": (bit, 0, 0), "Y": (bit, bit, 1), "Z": (0, bit, 0)}[pauli]
        wanted = (x, z, (p + 2 * outcome) % 4)
        odd = [k for k, row in enumerate(self.rows) if _anticommute(row, wanted)]
        if odd:
            first = self.rows[odd[0]]
            for k in odd[1:]:
                self.rows[k] = _times(self.rows[k], first)
            self.rows[odd[0]] = wanted
            return 0.5
        return 1.0 if self._contains(wanted) else 0.0

    def _contains(self, wanted: Row) -> bool:
        """Whether ``wanted`` (which commutes with the group, so ``±wanted`` is in it) is in it with its sign."""
        rows = list(self.rows)
        rest = wanted
        for part in (0, 1):
            for k in range(self.n):
                pivot = next((r for r in rows if r[part] >> k & 1 and (part == 0 or r[0] == 0)), None)
                if pivot is None:
                    continue
                rows.remove(pivot)
                rows = [_times(r, pivot) if r[part] >> k & 1 else r for r in rows]
                if rest[part] >> k & 1:
                    rest = _times(rest, pivot)
        assert rest[:2] == (0, 0)
        return rest[2] == 0
