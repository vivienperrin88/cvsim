"""CV flow: when and how the measurement errors of a graph can be corrected (roadmap S16).

Source: R. I. Booth and D. Markham, "Flow conditions for continuous variable measurement-based
quantum computing", Quantum 7, 1146 (2023), arXiv:2104.00572 (equation numbers of the accepted
version). Their conventions are qassian's: ``[q, p] = i``, ``X(s) = e^{−isp}``, ``Z(t) = e^{itq}``,
the graph state made by ``exp(i A_jk q_j q_k)`` on ``p``-squeezed nodes, the measurement of ``p``
after ``U(α, β, γ)``.

**Measurement error.** Measuring node ``j`` with outcome ``m_j`` leaves the state that measuring it
after ``Z_j(−m_j)`` with outcome 0 would leave; the correction undoes that ``Z_j(−m_j)`` through the
approximate stabilisers ``X_k(s) Π_l Z_l(A_kl s)`` of the unmeasured nodes ``k`` (eq. 31). Applying
``X_k(−c_k m_j) Π_l Z_l(−A_kl c_k m_j)`` for a vector ``c`` on the nodes that can still be corrected
leaves the back-action ``Z_l(−(A c)_l m_j)`` on the nodes ``l`` already measured, so ``c`` must solve

    ``A[P, C] c = e_j``                                            (Booth and Markham, eq. 36)

where ``P`` is the past of ``j`` (``j`` and every node measured before it), ``C`` the nodes that are
neither in the past nor inputs (an input has no stabiliser), and ``A[P, C]`` the *correction matrix*
(Def. 5). The correction applied after the measurement is then the reduced form (eq. 39)

    ``Π_k X_k(−c_k m_j) · Π_l Z_l(−(A c)_l m_j)``  over unmeasured ``l``,

the ``Z`` on ``j`` itself being the intended back-action, which needs no operation.

**CV flow** (Def. 6). An open graph has a CV flow when its measured nodes can be ordered so that the
equation has a solution for every node. Nodes measured together (a layer) need the equation to hold
with all of them in the past (eq. 40); qassian stores a flow by layers, as Mhalla and Perdrix (2008),
qlustrix and graphix do: layer 0 holds the outputs and layer ``k + 1`` is measured before layer ``k``.

**Search** (Appendix B, after Mhalla and Perdrix, "Finding optimal flows efficiently", ICALP 2008).
Starting from the outputs, each round puts into the next layer every unresolved node whose equation
can be solved with the resolved non-input nodes as corrections and all unresolved nodes as the past;
the search fails when a round adds no node. Correcting is easier with a smaller past and more
correction nodes, so a node that can be corrected stays correctable in later rounds: the search
finds a flow whenever one exists (checked by brute force over all orders in the tests).

**Choice of correction.** When the correction matrix has more columns than rank, the equation has
many solutions. ``method="l2"`` takes the minimum-norm one (unique, from the SVD); ``method="l1"`` the
one of least ``Σ |c_k|`` (linear programming, HiGHS), usually with fewer non-zero entries, i.e. fewer
feed-forward operations; it is then solved again exactly on its support. Both are offered by
qlustrix, the reference of the contract tests.

**Errata** (CONVENTIONS.md, "Sources and errata"): the published Sec. 1.2 and Prop. 1 give the
teleported output ``S(w) F U`` and the correction ``X(−w m)``; the paper's own proof (eqs. 74-75)
and eq. (30) give ``S(1/w) F U`` and ``X(−m/w)``, which is what qassian implements and tests. Eq. (39)
sums the ``Z`` corrections over all of ``V``: the measured nodes must be left out. The pseudocode of
Appendix B stores one correction per layer (``flow(k)``) where one per node is meant.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import scipy.optimize

from ..core import _checks
from ..core import linalg as la
from ..errors import ConvergenceError, InputError
from .open_graphs import OpenGraph
from .patterns import E, M, N, Pattern, X, Z, outcome

__all__ = ["METHODS", "CVFlow", "causal_flow", "check_order", "correction_matrix", "find_cv_flow"]

#: Ways of choosing a correction when several solve the flow equation.
METHODS = ("l2", "l1")

# Singular values below RANK_RTOL·σ_max count as zero; a solution is accepted when ``|A c − e|`` is below
# RESIDUAL_RTOL times the size of the terms of ``A c`` (round-off of a well-posed solution is ~1e-15).
RANK_RTOL = 1e-12
RESIDUAL_RTOL = 1e-9
# Entries of a correction below ZERO_RTOL·max|c| are round-off of an exact zero and are dropped.
ZERO_RTOL = 1e-12


# ----------------------------------------------------------------------------- the equation
def _adjacency(og: OpenGraph) -> np.ndarray:
    """The real adjacency matrix of ``og``, or :class:`InputError` for weights the flow does not cover."""
    A = og.graph.adjacency
    if not og.graph.is_real:
        raise InputError("a CV flow needs real edge weights; this graph has complex weights")
    if np.any(np.diag(A) != 0):
        raise InputError("a CV flow needs a graph without self-loops (Booth and Markham, Sec. 1.3)")
    return np.asarray(A, dtype=float)


def correction_matrix(og: OpenGraph, past: Sequence[int]) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
    """The correction matrix ``A[P, (P ∪ I)ᶜ]`` of a past ``P`` (Booth and Markham, Def. 5).

    Parameters
    ----------
    og
        Open graph with real weights and no self-loops.
    past
        Nodes measured so far, the node being corrected included.

    Returns
    -------
    matrix, rows, cols
        The matrix and the node labels of its rows (``past``, as given) and columns (sorted).

    Raises
    ------
    InputError
        A label is not a node, or the graph has complex weights or self-loops.
    """
    A = _adjacency(og)
    index = {n: k for k, n in enumerate(og.nodes)}
    rows = tuple(int(n) for n in past)
    if any(n not in index for n in rows):
        raise InputError(f"past must be nodes among {list(og.nodes)}, got {list(past)}")
    cols = tuple(n for n in og.nodes if n not in rows and n not in og.inputs)
    matrix = A[np.ix_([index[n] for n in rows], [index[n] for n in cols])]
    return matrix, rows, cols


def _factors(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The SVD ``A = U diag(s) Vᵀ`` kept to the singular values above ``RANK_RTOL·σ_max``: ``(U, s, Vᵀ)``.

    Computed once per correction matrix and used for each right-hand side.
    """
    U, s, Vh = la.svd(A)
    rank = int(np.sum(s > RANK_RTOL * s[0])) if s.size and s[0] > 0 else 0
    return U[:, :rank], s[:rank], Vh[:rank]


def _min_norm(factors: tuple[np.ndarray, np.ndarray, np.ndarray], b: np.ndarray) -> np.ndarray:
    """The minimum-norm least-squares solution ``V diag(1/s) Uᵀ b`` of ``A c = b``, from ``_factors(A)``."""
    U, s, Vh = factors
    return np.asarray(Vh.T @ ((U.T @ b) / s), dtype=float)


def _solves(A: np.ndarray, c: np.ndarray, b: np.ndarray) -> bool:
    scale = max(1.0, float(np.abs(A).max(initial=0.0) * np.abs(c).max(initial=0.0) * A.shape[1]))
    return float(np.abs(A @ c - b).max()) <= RESIDUAL_RTOL * scale


def _least_l1(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The solution of least ``Σ |c_k|``, solved again exactly on its support.

    Linear programme: ``c = u − v`` with ``u, v ≥ 0``, minimise ``Σ (u + v)`` under ``A (u − v) = b``.
    """
    n = A.shape[1]
    res = scipy.optimize.linprog(np.ones(2 * n), A_eq=np.hstack([A, -A]), b_eq=b, bounds=(0, None), method="highs")
    if not res.success:  # pragma: no cover - feasible and bounded once the minimum-norm solution solves A c = b
        raise ConvergenceError(f"the L1 correction was not found by linear programming: {res.message}")
    c = res.x[:n] - res.x[n:]
    support = np.flatnonzero(np.abs(c) > 1e-9 * max(1.0, float(np.abs(c).max())))
    exact = np.zeros(n)
    exact[support] = _min_norm(_factors(A[:, support]), b)
    return exact


def _correction(
    A: np.ndarray, factors: tuple[np.ndarray, np.ndarray, np.ndarray], row: int, method: str
) -> np.ndarray | None:
    """A solution of ``A c = e_row`` chosen by ``method``, or ``None`` when there is none; ``factors = _factors(A)``."""
    b = np.zeros(A.shape[0])
    b[row] = 1.0
    c = _min_norm(factors, b)
    if not _solves(A, c, b):
        return None
    if method == "l1":
        c = _least_l1(A, b)
    c[np.abs(c) <= ZERO_RTOL * float(np.abs(c).max())] = 0.0
    return c


def _method(method: str) -> str:
    if method not in METHODS:
        raise InputError(f"method must be one of {METHODS}, got {method!r}")
    return method


# ----------------------------------------------------------------------------- the flow
@dataclass(frozen=True)
class CVFlow:
    """A CV flow of an open graph: its layers and the correction of every measured node.

    Building one checks the flow equations (Booth and Markham, eq. 40): for every node ``j`` of layer
    ``k ≥ 1``, its correction acts only on non-input nodes of layers ``< k`` and leaves no back-action on
    the nodes of layers ``≥ k`` other than ``(A c_j)_j = 1``.

    Parameters
    ----------
    open_graph
        Open graph with real weights and no self-loops.
    layers
        ``layers[0]`` is the outputs; ``layers[k + 1]`` is measured before ``layers[k]``; every node is in
        exactly one layer.
    corrections
        ``{j: {k: c_k}}`` for every measured node ``j``: the correction ``X_k(−c_k m_j)`` and the ``Z`` it
        brings (module docstring).

    Raises
    ------
    InputError
        The layers do not partition the nodes with the outputs first, a correction acts on a node it
        cannot act on, or a flow equation fails.
    """

    open_graph: OpenGraph
    layers: tuple[tuple[int, ...], ...]
    corrections: Mapping[int, Mapping[int, float]]

    def __init__(
        self,
        open_graph: OpenGraph,
        layers: Sequence[Sequence[int]],
        corrections: Mapping[int, Mapping[int, float]],
    ):
        layers_ = tuple(tuple(sorted(int(n) for n in layer)) for layer in layers)
        corrections_ = {
            int(j): {int(k): float(c) for k, c in sorted(cj.items()) if c != 0.0} for j, cj in corrections.items()
        }
        object.__setattr__(self, "open_graph", open_graph)
        object.__setattr__(self, "layers", layers_)
        object.__setattr__(self, "corrections", dict(sorted(corrections_.items())))
        self._check()

    def _check(self) -> None:
        og = self.open_graph
        _adjacency(og)  # real weights, no self-loops
        flat = [n for layer in self.layers for n in layer]
        if not self.layers or set(self.layers[0]) != set(og.outputs) or sorted(flat) != sorted(og.nodes):
            raise InputError(
                f"layers must start with the outputs {sorted(og.outputs)} and hold every node once,"
                f" got {list(self.layers)}"
            )
        if set(self.corrections) != set(og.measured):
            raise InputError(f"corrections must be given for the measured nodes {list(og.measured)} exactly")
        for k, layer in enumerate(self.layers[1:], start=1):
            later = {n for lay in self.layers[:k] for n in lay} - set(og.inputs)
            past = [n for lay in self.layers[k:] for n in lay]
            for j in layer:
                self._check_equation(j, later, past)

    def _check_equation(self, j: int, later: set[int], past: list[int]) -> None:
        """The correction of ``j`` acts on ``later`` only and gives ``(A c)_l = δ_jl`` on ``past`` (eq. 40)."""
        cj = self.corrections[j]
        if not set(cj) <= later:
            raise InputError(f"the correction of node {j} acts on {sorted(set(cj) - later)}, measured or inputs")
        index = {n: k for k, n in enumerate(self.open_graph.nodes)}
        c = np.zeros(len(index))
        for node, value in cj.items():
            c[index[node]] = value
        rows = _adjacency(self.open_graph)[[index[n] for n in past]]
        target = np.array([1.0 if n == j else 0.0 for n in past])
        if not _solves(rows, c, target):
            back = rows @ c
            worst = int(np.argmax(np.abs(back - target)))
            raise InputError(f"the correction of node {j} leaves (A c)_{past[worst]} = {back[worst]:.3g}")

    # ------------------------------------------------------------------------- views
    @property
    def depth(self) -> int:
        """Number of measurement rounds (layers other than the outputs)."""
        return len(self.layers) - 1

    @property
    def order(self) -> tuple[int, ...]:
        """A measurement order compatible with the flow: the layers from the first measured, each sorted."""
        return tuple(n for layer in reversed(self.layers[1:]) for n in layer)

    @property
    def is_causal(self) -> bool:
        """Whether every correction acts on a single node (a causal flow, Def. 3)."""
        return all(len(c) == 1 for c in self.corrections.values())

    def z_corrections(self, j: int) -> dict[int, float]:
        """``{l: (A c_j)_l}`` on the nodes not yet measured when ``j`` is: the ``Z_l(−(A c_j)_l m_j)`` of eq. (39).

        Parameters
        ----------
        j
            A measured node.
        """
        og = self.open_graph
        if j not in self.corrections:
            raise InputError(f"node {j} is not measured; measured nodes are {list(og.measured)}")
        A = _adjacency(og)
        index = {n: k for k, n in enumerate(og.nodes)}
        k = next(i for i, layer in enumerate(self.layers) if j in layer)
        later = [n for lay in self.layers[:k] for n in lay]
        z = {}
        for node in later:
            value = sum(A[index[node], index[kk]] * c for kk, c in self.corrections[j].items())
            if abs(value) > ZERO_RTOL * max(1.0, max(abs(c) for c in self.corrections[j].values())):
                z[node] = float(value)
        return dict(sorted(z.items()))

    # ------------------------------------------------------------------------- to a pattern
    def to_pattern(
        self,
        r: float | Mapping[int, float],
        measurements: Mapping[int, tuple[float, float]] | None = None,
    ) -> Pattern:
        """The pattern that runs the flow: ``N``, ``E``, then each layer's measurements and their corrections.

        Every non-input node is prepared squeezed in ``p`` (``N(node, r)``); the edges are entangled in
        the order of :attr:`Graph.edges`; the layers are measured from the first, each node ``j`` with
        ``M(j, α_j, β_j)``, and the corrections of the layer follow its measurements (eq. 42): for each
        ``j``, ``X_k(−c_k m_j)`` then ``Z_l(−(A c_j)_l m_j)``.

        Parameters
        ----------
        r
            Squeezing of the prepared nodes: one value, or ``{node: r}`` for each of them.
        measurements
            ``{node: (α, β)}``; nodes left out are measured with ``α = β = 0``.

        Raises
        ------
        InputError
            ``r`` misses a prepared node, or ``measurements`` names a node that is not measured.
        """
        og = self.open_graph
        settings = dict(measurements or {})
        if not set(settings) <= set(og.measured):
            raise InputError(
                f"measurements name nodes that are not measured: {sorted(set(settings) - set(og.measured))}"
            )
        if isinstance(r, Mapping):
            squeezing = {int(n): _checks.finite("r", v) for n, v in r.items()}
            if set(squeezing) != set(og.prepared):
                raise InputError(f"r must give the squeezing of the prepared nodes {list(og.prepared)} exactly")
        else:
            squeezing = dict.fromkeys(og.prepared, _checks.finite("r", r))
        commands: list[N | E | M | X | Z] = [N(n, squeezing[n]) for n in og.prepared]
        A = _adjacency(og)
        commands += [E(og.nodes[a], og.nodes[b], float(A[a, b])) for a, b, _ in og.graph.edges]
        for layer in reversed(self.layers[1:]):
            commands += [M(j, *settings.get(j, (0.0, 0.0))) for j in layer]
            for j in layer:
                m = outcome(j)
                commands += [X(k, -c * m) for k, c in self.corrections[j].items()]
                commands += [Z(node, -t * m) for node, t in self.z_corrections(j).items()]
        return Pattern(commands, og.inputs)


# ----------------------------------------------------------------------------- search and check
def find_cv_flow(og: OpenGraph, method: str = "l2") -> CVFlow | None:
    """A CV flow of ``og`` with the fewest layers, or ``None`` when it has none (Appendix B).

    Parameters
    ----------
    og
        Open graph with real weights and no self-loops.
    method
        ``"l2"`` (minimum-norm corrections) or ``"l1"`` (least ``Σ |c_k|``).

    Raises
    ------
    InputError
        Unknown ``method``, or the graph has complex weights or self-loops.
    """
    _method(method)
    _adjacency(og)
    resolved = list(og.outputs)
    layers: list[tuple[int, ...]] = [tuple(sorted(og.outputs))]
    corrections: dict[int, dict[int, float]] = {}
    while len(resolved) < len(og.nodes):
        past = [n for n in og.nodes if n not in resolved]
        matrix, rows, cols = correction_matrix(og, past)
        if not cols:  # nothing left to correct onto
            return None
        factors = _factors(matrix)
        layer = []
        for row, j in enumerate(rows):
            c = _correction(matrix, factors, row, method)
            if c is not None:
                layer.append(j)
                corrections[j] = {cols[k]: float(c[k]) for k in np.flatnonzero(c)}
        if not layer:
            return None
        layers.append(tuple(layer))
        resolved += layer
    return CVFlow(og, layers, corrections)


def check_order(og: OpenGraph, order: Sequence[int], method: str = "l2") -> CVFlow | None:
    """The CV flow that measures the nodes one by one in ``order``, or ``None`` if that order cannot be corrected.

    Parameters
    ----------
    og
        Open graph with real weights and no self-loops.
    order
        Every measured node once, first measured first.
    method
        ``"l2"`` or ``"l1"``, as in :func:`find_cv_flow`.

    Raises
    ------
    InputError
        ``order`` is not the measured nodes, each once; unknown ``method``; or the graph has complex
        weights or self-loops.
    """
    _method(method)
    order_ = [int(n) for n in order]
    if sorted(order_) != sorted(og.measured):
        raise InputError(f"order must hold the measured nodes {list(og.measured)} once each, got {list(order)}")
    corrections: dict[int, dict[int, float]] = {}
    for i, j in enumerate(order_):
        matrix, _, cols = correction_matrix(og, order_[: i + 1])
        c = _correction(matrix, _factors(matrix), i, method) if cols else None
        if c is None:
            return None
        corrections[j] = {cols[k]: float(c[k]) for k in np.flatnonzero(c)}
    layers = [tuple(og.outputs)] + [(j,) for j in reversed(order_)]
    return CVFlow(og, layers, corrections)


def causal_flow(og: OpenGraph) -> CVFlow | None:
    """A causal flow of ``og`` with the fewest layers, or ``None`` (Def. 3; Mhalla and Perdrix 2008).

    Each round looks at the resolved non-input nodes ``v`` with exactly one unresolved neighbour ``u``:
    ``u`` joins the next layer with ``f(u) = v``, corrected by ``X_v(−m_u / A_uv)`` (eq. 30). The result
    is returned as a :class:`CVFlow` whose corrections each act on one node.

    Parameters
    ----------
    og
        Open graph with real weights and no self-loops.

    Raises
    ------
    InputError
        The graph has complex weights or self-loops.
    """
    A = _adjacency(og)
    index = {n: k for k, n in enumerate(og.nodes)}
    resolved = set(og.outputs)
    layers: list[tuple[int, ...]] = [tuple(sorted(og.outputs))]
    corrections: dict[int, dict[int, float]] = {}
    while len(resolved) < len(og.nodes):
        layer: dict[int, int] = {}
        for v in sorted(resolved - set(og.inputs)):
            open_neighbours = [u for u in og.nodes if u not in resolved and A[index[u], index[v]] != 0]
            if len(open_neighbours) == 1 and open_neighbours[0] not in layer:
                layer[open_neighbours[0]] = v
        if not layer:
            return None
        for u, v in layer.items():
            corrections[u] = {v: 1.0 / float(A[index[u], index[v]])}
        layers.append(tuple(sorted(layer)))
        resolved |= set(layer)
    return CVFlow(og, layers, corrections)
