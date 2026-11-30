"""Gaussian pre-contraction: measure non-adaptive nodes on the resource before the input arrives (roadmap S17).

The CV counterpart of graphix's removal of Pauli measurements. A measured node ``j`` of a pattern can
be measured *before* the computation, on the resource state alone, when

* it is prepared (not an input) and none of its neighbours is an input, so that no command involving
  the input has to happen before its measurement;
* its measurement settings are fixed numbers with ``γ = 0`` (``M_j(α, β)``): they need no outcome.

After :meth:`~qassian.mbqc.Pattern.standardize` and :meth:`~qassian.mbqc.Pattern.shift_signals` every
measurement of a Gaussian pattern has fixed settings, so every node away from the inputs qualifies.
Measuring them first leaves a smaller resource: a Gaussian pure state on the remaining prepared nodes,
described by a Gaussian graph ``Z'`` with complex weights (Menicucci, Flammia and van Loock, Phys.
Rev. A 83, 042335, 2011 [MFvL]), whose mean depends linearly on the removed outcomes.

**Computation.** The resource is the state the pattern's ``N`` commands and the ``E`` commands among
prepared nodes make, with Gaussian graph ``Z`` [MFvL Eq. 2.27]. For each removed node, in time
order, the shear ``P(2β)`` of its setting is applied to ``Z`` (graph rule of a gate, [MFvL Eq. 2.24])
and its ``p`` is measured (graph rule of a homodyne, [MFvL Sec. III D]); ``α`` only shifts the
measured value. The mean of the remaining nodes is the Gaussian conditional
``μ = V_BA V_AA⁻¹ (m − α)`` of the resource covariance ``V`` (after the shears), ``A`` the removed
nodes' ``p``, ``B`` the remaining quadratures; its covariance ``V_BB − V_BA V_AA⁻¹ V_AB`` is computed
too and must be the covariance of ``Z'`` (two independent routes, compared on every call).

**The reduced pattern** keeps the ``E`` commands that touch an input, the other measurements and all
corrections; the remaining resource nodes become inputs, prepared from vacuum by the symplectic
matrix of ``Z'`` and displaced by ``μ`` (:meth:`Precontracted.resource_ops`). The removed outcomes are
known before the computation starts, so :meth:`Precontracted.pattern` substitutes their values into
the corrections and settings that use them. For the same outcomes it gives the same output state as the
original pattern (checked in the tests). Applying the remaining corrections in classical
post-processing on a device without fast feed-forward is a compiler pass (S23).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..core import conventions as cv
from ..core import linalg as la
from ..core._types import FloatArray
from ..errors import InputError
from ..gaussian import GaussianState
from ..gaussian import ops as gops
from ..ir import Op, Program, Ref, op
from . import graph_rules, graph_states
from .graphs import Graph
from .lowering import to_program
from .patterns import Command, E, M, N, Pattern, _substituted

__all__ = ["Precontracted", "precontract", "removable"]


def removable(pattern: Pattern) -> tuple[int, ...]:
    """The measured nodes that can be measured on the resource first, in measurement order (module docstring).

    Parameters
    ----------
    pattern
        Any pattern.
    """
    inputs = set(pattern.inputs)
    neighbours: dict[int, set[int]] = {}
    for c in pattern.commands:
        if isinstance(c, E):
            neighbours.setdefault(c.i, set()).add(c.j)
            neighbours.setdefault(c.j, set()).add(c.i)
    out = []
    for c in pattern.commands:
        if not isinstance(c, M) or c.node in inputs or neighbours.get(c.node, set()) & inputs:
            continue
        if all(isinstance(v, float) for v in (c.alpha, c.beta)) and c.gamma == 0.0:
            out.append(c.node)
    return tuple(out)


@dataclass(frozen=True)
class Precontracted:
    """A pattern split into a smaller resource, measured in advance, and the rest of the computation.

    Attributes
    ----------
    removed
        Nodes measured on the resource, in order; their outcomes are ``m<node>`` as before.
    resource_nodes
        Prepared nodes that remain, in increasing order: the rows of ``graph``.
    graph
        Gaussian graph ``Z'`` of the remaining resource (complex weights); ``None`` when no prepared
        node remains.
    gain, offset
        Mean of the remaining resource ``μ = gain · (m − offset)``, ``m`` the removed outcomes in the
        order of ``removed``, ``μ`` in the xxpp order of ``resource_nodes``.
    commands
        The rest of the computation, whose inputs are the original inputs and ``resource_nodes``; it may
        use the removed outcomes (see :meth:`pattern`).
    inputs
        The original input nodes.
    """

    removed: tuple[int, ...]
    resource_nodes: tuple[int, ...]
    graph: Graph | None
    gain: FloatArray
    offset: FloatArray
    commands: tuple[Command, ...]
    inputs: tuple[int, ...]

    def _values(self, outcomes: Mapping[str, float]) -> dict[Ref, float]:
        missing = [n for n in self.removed if f"m{n}" not in outcomes]
        if missing:
            raise InputError(f"outcomes of the removed nodes {missing} are needed")
        return {Ref(f"m{n}"): float(outcomes[f"m{n}"]) for n in self.removed}

    def pattern(self, outcomes: Mapping[str, float]) -> Pattern:
        """The rest of the computation with the removed outcomes replaced by their values.

        Parameters
        ----------
        outcomes
            ``{"m<node>": value}`` for every removed node.

        Raises
        ------
        InputError
            An outcome of a removed node is missing.
        """
        values = self._values(outcomes)
        return Pattern([_substituted(c, values) for c in self.commands], (*self.inputs, *self.resource_nodes))

    def resource_ops(self, outcomes: Mapping[str, float]) -> list[Op]:
        """Operations that prepare the remaining resource for the given removed outcomes (on node labels).

        The vacuum is mapped to the graph state of ``Z' = V + iU`` by
        ``S = [[U^{-1/2}, 0], [V U^{-1/2}, U^{1/2}]]``, whose covariance ``S Sᵀ/2`` is [MFvL Eq. 2.19],
        then displaced by ``μ``.

        Parameters
        ----------
        outcomes
            ``{"m<node>": value}`` for every removed node.

        Raises
        ------
        InputError
            An outcome of a removed node is missing.
        """
        values = self._values(outcomes)
        if self.graph is None:
            return []
        m = np.array([values[Ref(f"m{n}")] for n in self.removed])
        mean = self.gain @ (m - self.offset)
        Zm = graph_states.complex_adjacency(self.graph)
        root = la.sqrtm_psd(Zm.imag)
        root_inv = la.inv(root)
        n = len(self.resource_nodes)
        S = np.block([[root_inv, np.zeros((n, n))], [Zm.real @ root_inv, root]])
        ops = [op("Symplectic", list(self.resource_nodes), S=S)]
        for k, node in enumerate(self.resource_nodes):
            ops += [op("X", node, s=float(mean[k])), op("Z", node, t=float(mean[n + k]))]
        return ops

    def to_program(self, inputs: Sequence[Op], outcomes: Mapping[str, float]) -> Program:
        """The reduced pattern lowered after its inputs and its resource, for the given removed outcomes.

        Parameters
        ----------
        inputs
            Operations that prepare the original input nodes (as for :func:`~qassian.mbqc.to_program`).
        outcomes
            ``{"m<node>": value}`` for every removed node.
        """
        return to_program(self.pattern(outcomes), [*inputs, *self.resource_ops(outcomes)])


def _resource(pattern: Pattern) -> tuple[tuple[int, ...], GaussianState]:
    """The prepared nodes (sorted) and their state after their ``N`` and the ``E`` among them."""
    nodes = tuple(sorted(c.node for c in pattern.commands if isinstance(c, N)))
    index = {n: k for k, n in enumerate(nodes)}
    state = GaussianState.vacuum(len(nodes))
    for c in pattern.commands:
        if isinstance(c, N):
            state = gops.apply_symplectic(state, cv.squeezing(c.r, 2 * c.theta), [index[c.node]])
    A = np.zeros((len(nodes), len(nodes)))
    for c in pattern.commands:
        if isinstance(c, E) and c.i in index and c.j in index:
            A[index[c.i], index[c.j]] += c.w
            A[index[c.j], index[c.i]] += c.w
    return nodes, gops.apply_symplectic(state, cv.cz(A))


def precontract(pattern: Pattern, nodes: Sequence[int] | None = None) -> Precontracted:
    """Measure ``nodes`` (by default every :func:`removable` node) on the resource, before the computation.

    Parameters
    ----------
    pattern
        A pattern in standard form, so that its ``N`` and ``E`` commands come before every measurement.
    nodes
        Nodes to remove; each must be removable.

    Raises
    ------
    InputError
        The pattern is not in standard form, or a node cannot be removed.
    """
    if not pattern.is_standard:
        raise InputError("precontract needs a pattern in standard form: call standardize() first")
    allowed = removable(pattern)
    chosen = allowed if nodes is None else tuple(int(n) for n in nodes)
    if not set(chosen) <= set(allowed):
        raise InputError(
            f"nodes {sorted(set(chosen) - set(allowed))} cannot be measured first; removable: {list(allowed)}"
        )
    removed = tuple(n for n in allowed if n in chosen)  # measurement order
    prepared, state = _resource(pattern)
    index = {n: k for k, n in enumerate(prepared)}
    settings = {c.node: c for c in pattern.commands if isinstance(c, M)}
    Z = graph_states.gaussian_graph(state).adjacency
    current = list(prepared)
    for n in removed:
        shear = cv.shear(2 * float(settings[n].beta))  # type: ignore[arg-type]
        state = gops.apply_symplectic(state, shear, [index[n]])
        k = current.index(n)
        if len(current) > 1:  # measuring the last prepared node leaves no resource graph
            Z = graph_rules.homodyne(graph_rules.apply_gate(Z, shear, [k]), k, math.pi / 2).adjacency
        current.pop(k)
    rest = tuple(current)
    gain, cov = _conditional(state, [index[n] for n in removed], [index[n] for n in rest])
    graph = Graph(Z) if rest else None
    if graph is not None and not np.allclose(
        graph_states.covariance(graph), cov, rtol=0, atol=1e-9 * max(1.0, np.abs(cov).max())
    ):
        raise AssertionError("graph rules and Gaussian conditioning disagree")  # pragma: no cover - checked by tests
    offset = np.array([float(settings[n].alpha) for n in removed])  # type: ignore[arg-type]
    keep = [
        c
        for c in pattern.commands
        if not isinstance(c, N)
        and not (isinstance(c, E) and c.i in index and c.j in index)
        and not (isinstance(c, M) and c.node in removed)
    ]
    return Precontracted(removed, rest, graph, gain, offset, tuple(keep), pattern.inputs)


def _conditional(state: GaussianState, measured: list[int], rest: list[int]) -> tuple[FloatArray, FloatArray]:
    """``(gain, covariance)`` of the ``rest`` modes after measuring ``p`` of ``measured`` (a zero-mean state)."""
    n = state.num_modes
    a = [n + k for k in measured]
    b = [*rest, *(n + k for k in rest)]
    V = state.cov
    gain = V[np.ix_(b, a)] @ la.inv(V[np.ix_(a, a)]) if measured else np.zeros((len(b), 0))
    cov = V[np.ix_(b, b)] - gain @ V[np.ix_(a, b)]
    return np.asarray(gain), (cov + cov.T) / 2
