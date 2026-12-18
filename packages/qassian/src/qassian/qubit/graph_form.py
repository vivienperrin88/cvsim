"""The graph form of a stabiliser state: a graph and one Clifford gate per qubit (roadmap Q4, decision D16).

Every stabiliser state is ``⊗_k C_k |G⟩`` up to a global phase (M. Van den Nest, J. Dehaene and
B. De Moor, Phys. Rev. A 69, 022316 (2004)), with ``C_k`` single-qubit Cliffords and
``|G⟩ = Π_{(i,j) ∈ G} CZ_ij |+…+⟩`` the state stabilised by ``K_a = X_a Π_{b ∈ N(a)} Z_b``. S. Anders and
H. J. Briegel, Phys. Rev. A 73, 022334 (2006), arXiv:quant-ph/0504117, simulate Clifford circuits and
Pauli measurements in this form. :class:`GraphForm` does the same with fewer tables: one rewriting
rule, used in two ways. All states are up to a global phase.

**Local complementation** (Anders and Briegel, Theorem 3). Let ``G*a`` be ``G`` with every edge between
two neighbours of ``a`` added if absent and removed if present. Then

``|G⟩ = RX(−π/2)_a Π_{b ∈ N(a)} S_b |G*a⟩``.

Proof. ``K_a |G⟩ = |G⟩`` gives ``exp(iπ/4 X_a) |G⟩ = exp(iπ/4 Π_b Z_b) |G⟩`` (``X_a`` and ``Π_b Z_b`` act alike
on ``|G⟩`` and commute with the series). On a bit string with ``w`` ones among the neighbours of ``a`` the
right-hand side is the phase ``exp(iπ/4 (−1)^w)``, which equals ``e^{iπ/4} i^{−w} (−1)^{w(w−1)/2}`` for
every ``w mod 4``: an ``S†`` on each neighbour and a ``CZ`` on each pair of them. Hence
``RX(−π/2)_a |G⟩ = Π_b S†_b |G*a⟩`` up to a phase; applied to ``G*a``, whose complementation at ``a`` gives
``G`` back, this is the rule. Only ``K_a`` is used, so the rule holds for any state of the other
qubits: a node that was not prepared in ``|+⟩`` (an input of a pattern) may be a neighbour of ``a``,
but not ``a`` itself.

**Turning a Pauli into Z.** On the qubit ``a`` of the graph state, a Pauli ``P`` acts as ``C_a† P C_a``. A
complementation at ``a`` multiplies ``C_a`` on the right by ``RX(−π/2)`` and exchanges ``Y`` and ``Z`` (up to
signs); one at a neighbour multiplies it by ``S`` and exchanges ``X`` and ``Y``. So at most two of them
make ``C_a† P C_a = ±Z``. This one procedure prepares both operations:

* **measuring** ``P`` on ``a``: once it acts as ``±Z``, the outcome ``z`` of ``Z`` has probability 1/2 (``K_a``
  anticommutes with ``Z_a``) and ``⟨z|_a |G⟩ ∝ Π_{b ∈ N(a)} Z_b^z |G − a⟩``. When ``P`` acts as ``±X`` and ``a`` has no
  neighbour, the qubit is in an eigenstate and the outcome is certain;
* **CZ** on ``a`` and ``b``: with ``P = Z``, ``C_a`` becomes diagonal up to an ``X`` and passes the ``CZ`` (an ``X``
  leaves a ``Z`` on the other qubit); when both do, ``CZ`` toggles the edge. A qubit with no neighbour but the
  other one cannot always be turned; the new form of the pair is then found among the 1152 forms of a
  two-qubit stabiliser state (:func:`_pair_after_cz`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import cache

import numpy as np

from . import clifford, gates
from .clifford import INVERSE, MULTIPLY, PAULI_IMAGE

__all__ = ["GraphForm"]

_I, _X, _Z, _S = (clifford.NAMES.index(name) for name in ("I", "X", "Z", "S"))
_SQRT_X = clifford.index_of(gates.rx(-np.pi / 2))

#: Cliffords with ``C Z C† = ±Z``: they pass a ``CZ``, the flipping ones leaving a ``Z`` on the other qubit.
KEEP_Z = frozenset(k for k in range(24) if PAULI_IMAGE[k]["Z"][1] == "Z")


class GraphForm:
    """A graph with labelled nodes and a Clifford gate on each: ``⊗_k C_k Π CZ |+…+⟩``. Changed in place.

    The public, immutable state is :class:`~qassian.qubit.StabilizerState`; this class is the engine it
    shares with the removal of Pauli measurements from a pattern, where some nodes are not prepared in
    ``|+⟩``.

    Parameters
    ----------
    adjacency
        ``{node: neighbours}``, symmetric, without loops.
    cliffords
        ``{node: index}`` of the Clifford on each node (:data:`~qassian.qubit.clifford.CLIFFORDS`).
    free
        Nodes whose state before the edges is not ``|+⟩`` but anything, entangled or not: the graph is
        never complemented at them and they are never measured.
    """

    __slots__ = ("adjacency", "cliffords", "free")

    def __init__(self, adjacency: Mapping[int, frozenset[int]], cliffords: Mapping[int, int], free: Iterable[int] = ()):
        self.adjacency = dict(adjacency)
        self.cliffords = dict(cliffords)
        self.free = frozenset(free)

    def toggle_edge(self, a: int, b: int) -> None:
        """Add the edge ``(a, b)``, or remove it if it is there."""
        self.adjacency[a] ^= {b}
        self.adjacency[b] ^= {a}

    def act_first(self, node: int, index: int) -> None:
        """``C_node → C_node C_index``: the new Clifford acts on the graph state before the old one."""
        self.cliffords[node] = MULTIPLY[self.cliffords[node]][index]

    def act_last(self, node: int, index: int) -> None:
        """``C_node → C_index C_node``: apply a Clifford gate to the state."""
        self.cliffords[node] = MULTIPLY[index][self.cliffords[node]]

    def local_complement(self, a: int) -> None:
        """Write the same state on the graph ``G*a`` (module docstring)."""
        around = self.adjacency[a]
        for b in around:
            self.adjacency[b] ^= around - {b}
            self.act_first(b, _S)
        self.act_first(a, _SQRT_X)

    def on_graph(self, node: int, pauli: str) -> tuple[int, str]:
        """``C_node† P C_node`` as ``(sign, name)``: how ``P`` on ``node`` acts on the graph state."""
        return PAULI_IMAGE[INVERSE[self.cliffords[node]]][pauli]

    def turn_to_z(self, a: int, pauli: str, avoid: Iterable[int] = ()) -> bool:
        """Change the graph, not the state, so that ``pauli`` on ``a`` acts as ``±Z`` on the graph state.

        Returns ``False``, with nothing changed, when it acts as ``±X`` and ``a`` has no neighbour where the
        graph may be complemented (``avoid`` and the free nodes are left out).
        """
        _, name = self.on_graph(a, pauli)
        if name == "X":
            partners = self.adjacency[a] - self.free - set(avoid)
            if not partners:
                return False
            self.local_complement(min(partners, key=lambda n: (len(self.adjacency[n]), n)))  # toggles the fewest edges
            name = "Y"
        if name == "Y":
            self.local_complement(a)
        return True

    def certain_outcome(self, a: int, pauli: str) -> int | None:
        """The outcome of measuring ``pauli`` on ``a`` when there is only one, else ``None``."""
        sign, name = self.on_graph(a, pauli)
        if name == "X" and not self.adjacency[a]:
            return int(sign < 0)
        return None

    def measure(self, a: int, pauli: str, outcome: int) -> bool:
        """Remove ``a``, measured in ``pauli`` with ``outcome`` (0 for the eigenvalue ``+1``), which must be possible.

        Returns ``False``, with nothing changed, when no rule applies: ``pauli`` acts as ``±X`` and every
        neighbour of ``a`` is free.
        """
        if self.certain_outcome(a, pauli) is None:
            if not self.turn_to_z(a, pauli):
                return False
            sign, _ = self.on_graph(a, pauli)
            if outcome ^ (sign < 0):
                for b in self.adjacency[a]:
                    self.act_first(b, _Z)
        for b in self.adjacency.pop(a):
            self.adjacency[b] -= {a}
        del self.cliffords[a]
        return True

    def cz(self, a: int, b: int) -> None:
        """Apply ``CZ`` to ``a`` and ``b``, neither of them free."""
        # Turning one node can give or take neighbours of the other, so a is tried again after b.
        for node, other in ((a, b), (b, a), (a, b)):
            if self.cliffords[node] not in KEEP_Z:
                self.turn_to_z(node, "Z", avoid=[other])
        if self.cliffords[a] in KEEP_Z and self.cliffords[b] in KEEP_Z:
            for node, other in ((a, b), (b, a)):
                if PAULI_IMAGE[self.cliffords[node]]["Z"][0] < 0:  # CZ X_a = X_a Z_b CZ
                    self.act_last(other, _Z)
            self.toggle_edge(a, b)
            return
        joined = b in self.adjacency[a]
        edge, self.cliffords[a], self.cliffords[b] = _pair_after_cz(joined, self.cliffords[a], self.cliffords[b])
        if edge != joined:
            self.toggle_edge(a, b)


_PLUS = np.full((2, 2), 0.5, dtype=complex)
_PAIRS = {False: _PLUS, True: _PLUS * np.array([[1, 1], [1, -1]])}


def _pair(edge: bool, i: int, j: int) -> np.ndarray:
    """The amplitudes of ``(C_i ⊗ C_j) CZ^edge |++⟩``, as a 2 x 2 array."""
    return np.asarray(clifford.CLIFFORDS[i] @ _PAIRS[edge] @ clifford.CLIFFORDS[j].T)


@cache
def _pair_after_cz(edge: bool, i: int, j: int) -> tuple[bool, int, int]:
    """``(edge', i', j')`` with ``CZ (C_i ⊗ C_j) CZ^edge |++⟩ = (C_i' ⊗ C_j') CZ^edge' |++⟩`` up to a phase.

    A node may have other neighbours only if its Clifford keeps ``Z`` up to a sign. That Clifford maps
    ``|x⟩`` to ``|x ⊕ f⟩`` times a phase, and so does its replacement, with the same ``f``
    (:func:`_allowed`). Both sides are then equal for each ``x``, not only for the sum ``|+⟩``, and stay
    equal after the ``CZ`` of the other edges, which are diagonal in ``x``.
    """
    target = _pair(edge, i, j) * np.array([[1, 1], [1, -1]])
    for new_edge in (False, True):
        for a in _allowed(i):
            for b in _allowed(j):
                if abs(np.vdot(_pair(new_edge, a, b), target)) > 1 - 1e-9:
                    return new_edge, a, b
    raise AssertionError("a Clifford gate maps a stabiliser state to a stabiliser state")  # pragma: no cover


def _allowed(index: int) -> tuple[int, ...]:
    """The Cliffords that may replace ``index``: those that keep ``Z`` with the same sign if it keeps ``Z``."""
    if index not in KEEP_Z:
        return tuple(range(24))
    sign, _ = PAULI_IMAGE[index]["Z"]
    return tuple(k for k in sorted(KEEP_Z) if PAULI_IMAGE[k]["Z"][0] == sign)
