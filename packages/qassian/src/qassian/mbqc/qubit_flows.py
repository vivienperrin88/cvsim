"""Flows of qubit patterns: causal flow, generalised flow and Pauli flow (roadmap Q3).

A qubit pattern is deterministic when each random outcome can be undone on the qubits not yet
measured. A *flow* says how, for a whole open graph at once. Sources (equation and definition numbers
of these versions):

* [BKMP] D. E. Browne, E. Kashefi, M. Mhalla and S. Perdrix, "Generalized flow and determinism in
  measurement-based quantum computation", New J. Phys. 9, 250 (2007), arXiv:quant-ph/0702212;
* [S] W. Simmons, "Relating measurement patterns to circuits via Pauli flow", EPTCS 343, 50 (2021),
  arXiv:2109.05654;
* M. Mhalla and S. Perdrix, "Finding optimal flows efficiently", ICALP 2008, arXiv:0709.2670, for the
  search by layers (:mod:`qassian.mbqc._layers`, shared with CV flows).

**Correcting an outcome.** Every prepared node ``k`` gives the graph state a stabiliser
``K_k = X_k Π_{l ~ k} Z_l``. The product of ``K_k`` over a set ``p`` of prepared nodes is, up to a sign,

    ``Π_{k ∈ p} X_k · Π_{l ∈ Odd(p)} Z_l``,    ``Odd(p)`` = the nodes with an odd number of neighbours in ``p``.

If its factor on ``u`` anticommutes with the observable measured on ``u``, it exchanges the two
outcomes of ``u``: having found 1 instead of 0 is the same as having applied its other factors, so
applying them again after the measurement undoes the difference. A set ``p(u)`` therefore corrects ``u``
when its factor on ``u`` is the right Pauli and its factors on the nodes already measured do nothing.

**Labels.** What does nothing depends on how a node is measured, which its label says: a plane (``"XY"``,
``"YZ"``, ``"XZ"``, at an angle left open) or a Pauli axis (``"X"``, ``"Y"``, ``"Z"``). The conditions on
``p(u)`` are ([S] Defs. 2.6 and 4.1), with ``u ≺ v`` for "``u`` is measured before ``v``":

=========  =============================================  =========================================
label      on ``u`` itself                                on another node ``v``, else ``u ≺ v``
=========  =============================================  =========================================
``XY``     ``u ∉ p``, ``u ∈ Odd(p)``  (``Z_u``)              ``v ∉ p`` and ``v ∉ Odd(p)``
``XZ``     ``u ∈ p``, ``u ∈ Odd(p)``  (``Y_u``)              the same
``YZ``     ``u ∈ p``, ``u ∉ Odd(p)``  (``X_u``)              the same
``X``      ``u ∈ Odd(p)``                                 ``v ∉ Odd(p)``  (``X_v`` is absorbed)
``Y``      ``u`` in exactly one of ``p``, ``Odd(p)``         ``v`` in both or in neither (``Y_v`` is absorbed)
``Z``      ``u ∈ p``                                      ``v ∉ p``  (``Z_v`` is absorbed)
=========  =============================================  =========================================

With planes only this is a generalised flow (g-flow, [BKMP] Def. 3); with axes too it is a Pauli flow.
A causal flow is a g-flow in the ``XY`` plane with a single node in every ``p(u)``.

**Layers.** The last column is the whole order: it is fixed by ``p``. A flow is therefore stored as its
correction sets, and its layers are computed from them; a flow whose conditions ask a node to be
measured before itself is refused.

**Search.** Let the unresolved nodes be the past. Every condition is linear over GF(2) in the
indicator vector of ``p(u)``. The unknowns are the prepared nodes that are resolved or labelled ``X``
or ``Y``; row ``v`` is ``Odd(p)_v`` for a past node labelled ``X`` or with a plane, ``Odd(p)_v + p_v`` for ``Y``,
and there is none for ``Z``. **This matrix is the same for every** ``u``; only the right-hand side
depends on ``u``: 1 in row ``u`` for ``XY``, ``XZ``, ``X`` and ``Y``, plus the neighbours of ``u`` when ``u ∈ p(u)`` is
imposed (``XZ``, ``YZ``, ``Z``). So one elimination (:func:`qassian.core.gf2.solve`) answers for all nodes of a
round, and the search costs ``O(n³)`` per layer. [S] App. A solves one system per node and says that
a single elimination is not possible for Pauli flow; the tests compare the search above with a brute
force over all correction sets and orders, and with graphix.

**Pattern of a flow** ([BKMP] Theorems 2 and 4): after measuring ``u``, apply ``X`` on ``p(u)`` and ``Z`` on
``Odd(p(u))``, restricted to the nodes measured later. **Flow of a pattern**: the way back reads these
two sets from the domains of the standard form and solves for the part of ``p(u)`` that left no
trace, the nodes whose factor is absorbed.

**Errata** (CONVENTIONS.md, "Sources and errata"). [BKMP] Def. 5 (P3) asks only that a ``Y`` node of the
past in ``p`` be in ``Odd(p)``; the converse is missing, and a bare ``Z`` would be left on it: [S] has the
equivalence, used here. [BKMP] Theorem 2 writes ``Z`` on ``Odd(g(i))``, which contains ``i`` itself in two of
the planes: ``i``, already measured, must be left out. [S] Algorithm 1 puts the ``Z`` nodes in ``L_Y``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..core import gf2
from ..errors import InputError
from ..qubit.gates import PLANES, quarter_turns
from ._layers import Layers, causal_corrections, search_by_layers
from .open_graphs import OpenGraph
from .qubit_patterns import PLANE_AXES, Angle, Command, E, M, N, QubitPattern, X, Z

__all__ = ["AXES", "LABELS", "QubitFlow", "find_qubit_flow", "flow_of_pattern", "pauli_label", "qubit_causal_flow"]

#: Labels of the nodes measured along a Pauli axis.
AXES = ("X", "Y", "Z")
#: Every label of a measured node: a plane, or an axis.
LABELS = (*PLANES, *AXES)

# The measurement made for each label when a pattern gives none: the first axis of the plane, or the axis.
_DEFAULT = {
    **{plane: (plane, 0.0) for plane in PLANES},
    "X": ("XY", 0.0),
    "Y": ("XY", math.pi / 2),
    "Z": ("YZ", 0.0),
}
# An angle this close to a multiple of π/2 is a Pauli axis: the round-off of angles computed from π.


def pauli_label(plane: str, angle: Angle) -> str:
    """The label of a measurement: its Pauli axis when ``angle`` is a multiple of ``π/2``, else its plane.

    Parameters
    ----------
    plane
        ``"XY"``, ``"YZ"`` or ``"XZ"``.
    angle
        Angle in radians; within ``1e-12`` of a multiple of ``π/2`` it counts as one, with a free parameter it
        does not.

    Raises
    ------
    InputError
        Unknown plane.
    """
    if plane not in PLANES:
        raise InputError(f"plane must be one of {list(PLANES)}, got {plane!r}")
    quarter = quarter_turns(angle)
    return plane if quarter is None else PLANE_AXES[plane][quarter % 2]


# ----------------------------------------------------------------------------- checks
def _adjacency(og: OpenGraph) -> np.ndarray:
    """The adjacency matrix of ``og`` over GF(2), or :class:`InputError` when it is not a plain graph."""
    A = og.graph.adjacency
    if np.any((A != 0) & (A != 1)) or np.any(np.diag(A) != 0):
        raise InputError("a qubit flow needs a graph whose edges all have weight 1, without self-loops")
    return np.asarray(A.real, dtype=np.uint8)


def _labels(og: OpenGraph, labels: Mapping[int, str] | None) -> dict[int, str]:
    """The label of every measured node, in their order; ``"XY"`` where ``labels`` gives none."""
    given = {int(n): label for n, label in (labels or {}).items()}
    unknown = sorted(set(given) - set(og.measured))
    if unknown:
        raise InputError(f"labels name nodes that are not measured: {unknown}; measured nodes are {list(og.measured)}")
    for n, label in given.items():
        if label not in LABELS:
            raise InputError(f"the label of node {n} must be one of {list(LABELS)}, got {label!r}")
    return {n: given.get(n, "XY") for n in og.measured}


# ----------------------------------------------------------------------------- the flow
@dataclass(frozen=True)
class QubitFlow:
    """A generalised or Pauli flow of an open graph: the correction set ``p(u)`` of every measured node.

    Building one checks every condition of the module docstring and computes the layers.

    Parameters
    ----------
    open_graph
        Open graph whose edges all have weight 1.
    corrections
        ``{u: p(u)}`` for every measured node ``u``: the nodes whose stabilisers correct it. ``u`` itself
        belongs to ``p(u)`` in the ``XZ`` and ``YZ`` planes and for a ``Z`` measurement.
    labels
        ``{u: label}`` with a plane or a Pauli axis (:data:`LABELS`); ``"XY"`` for the nodes left out.

    Raises
    ------
    InputError
        A weight is not 1; a label is unknown; a correction set is missing, or names an input or an
        unknown node; a condition on the node itself fails; or no measurement order fits.
    """

    open_graph: OpenGraph
    corrections: Mapping[int, frozenset[int]]
    labels: Mapping[int, str]

    def __init__(
        self,
        open_graph: OpenGraph,
        corrections: Mapping[int, Iterable[int]],
        labels: Mapping[int, str] | None = None,
    ):
        object.__setattr__(self, "open_graph", open_graph)
        object.__setattr__(self, "labels", _labels(open_graph, labels))
        sets = {int(u): frozenset(int(v) for v in p) for u, p in corrections.items()}
        object.__setattr__(self, "corrections", dict(sorted(sets.items())))
        self._check()

    def _check(self) -> None:
        og = self.open_graph
        _adjacency(og)
        if set(self.corrections) != set(og.measured):
            raise InputError(f"corrections must be given for the measured nodes {list(og.measured)} exactly")
        for u, p in self.corrections.items():
            wrong = sorted(p - set(og.prepared))
            if wrong:
                raise InputError(f"the correction set of node {u} holds {wrong}, inputs or unknown nodes")
            label, in_p, in_odd = self.labels[u], u in p, u in self.odd(u)
            corrected = {
                "XY": not in_p and in_odd,
                "XZ": in_p and in_odd,
                "YZ": in_p and not in_odd,
                "X": in_odd,
                "Y": in_p != in_odd,
                "Z": in_p,
            }[label]
            if not corrected:
                pauli = {(False, False): "I", (True, False): "X", (False, True): "Z", (True, True): "Y"}[in_p, in_odd]
                raise InputError(
                    f"the correction set of node {u} puts {pauli} on it, which does not flip every {label} measurement"
                )
        _ = self.layers

    # ------------------------------------------------------------------------- views
    def odd(self, u: int) -> frozenset[int]:
        """``Odd(p(u))``: the nodes with an odd number of neighbours in the correction set of ``u``.

        Parameters
        ----------
        u
            A measured node.
        """
        self._measured(u)
        nodes = self.open_graph.nodes
        members = [k for k, n in enumerate(nodes) if n in self.corrections[u]]
        parity = _adjacency(self.open_graph)[:, members].sum(axis=1) % 2
        return frozenset(nodes[k] for k in np.flatnonzero(parity))

    def _later(self, u: int) -> set[int]:
        """The nodes that must be measured after ``u``: those where its correction is not absorbed."""
        p, odd = self.corrections[u], self.odd(u)
        absorbed = {"X": p - odd, "Y": p & odd, "Z": odd - p}
        return {v for v in p | odd if v != u and v not in absorbed.get(self.labels.get(v, ""), ())}

    @cached_property
    def layers(self) -> Layers:
        """``layers[0]`` is the outputs; ``layers[k + 1]`` is measured before ``layers[k]``, as late as possible."""
        later = {u: self._later(u) for u in self.corrections}
        found = search_by_layers(self.open_graph, lambda past: {u: None for u in past if not later[u] & set(past)})
        if found is None:
            raise InputError("the correction sets fit no measurement order: some node would be measured before itself")
        return found[0]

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
        """Whether this is a causal flow: every node measured in ``XY`` and corrected by a single node."""
        return all(len(p) == 1 for p in self.corrections.values()) and set(self.labels.values()) <= {"XY"}

    def x_corrections(self, u: int) -> frozenset[int]:
        """The nodes of later layers that get ``X`` when the outcome of ``u`` is 1: ``p(u)`` restricted to them.

        Parameters
        ----------
        u
            A measured node.
        """
        self._measured(u)
        return self.corrections[u] & self._after(u)

    def z_corrections(self, u: int) -> frozenset[int]:
        """The nodes of later layers that get ``Z`` when the outcome of ``u`` is 1: ``Odd(p(u))`` restricted to them.

        Parameters
        ----------
        u
            A measured node.
        """
        return self.odd(u) & self._after(u)

    def _measured(self, u: int) -> None:
        if u not in self.corrections:
            raise InputError(f"node {u} is not measured; measured nodes are {list(self.open_graph.measured)}")

    def _after(self, u: int) -> set[int]:
        """The nodes of the layers measured after the layer of ``u``."""
        k = next(i for i, layer in enumerate(self.layers) if u in layer)
        return {n for layer in self.layers[:k] for n in layer}

    # ------------------------------------------------------------------------- to a pattern
    def to_pattern(self, measurements: Mapping[int, tuple[str, Angle]] | None = None) -> QubitPattern:
        """The pattern that runs the flow: ``N``, ``E``, then each layer's measurements and their corrections.

        Every non-input node is prepared in ``|+⟩``; the layers are measured from the first; the
        corrections of a layer follow its measurements ([BKMP] Theorems 2 and 4): for each ``u``, ``X`` on
        :meth:`x_corrections` and ``Z`` on :meth:`z_corrections`, with the domain ``{u}``.

        Parameters
        ----------
        measurements
            ``{node: (plane, angle)}``, angles in radians or with free parameters. The plane must be the
            node's label, or the measurement must lie on its axis (:func:`pauli_label`), either way along
            it. A node left out is measured at angle 0 of its plane, or along its axis.

        Raises
        ------
        InputError
            ``measurements`` names a node that is not measured, or a measurement does not fit the label.
        """
        og = self.open_graph
        settings: dict[int, tuple[str, Angle]] = {u: _DEFAULT[label] for u, label in self.labels.items()}
        for u, (plane, angle) in (measurements or {}).items():
            self._measured(u)
            label = self.labels[u]
            if label != (pauli_label(plane, angle) if label in AXES else plane):
                raise InputError(
                    f"node {u} is labelled {label}, which the measurement ({plane}, {angle:g}) does not fit"
                )
            settings[u] = (plane, angle)
        commands: list[Command] = [N(n) for n in og.prepared]
        commands += [E(og.nodes[a], og.nodes[b]) for a, b, _ in og.graph.edges]
        for layer in reversed(self.layers[1:]):
            commands += [M(u, *settings[u]) for u in layer]
            for u in layer:
                commands += [X(v, frozenset({u})) for v in sorted(self.x_corrections(u))]
                commands += [Z(v, frozenset({u})) for v in sorted(self.z_corrections(u))]
        return QubitPattern(commands, og.inputs)


# ----------------------------------------------------------------------------- the linear system
def _correction_sets(
    og: OpenGraph,
    labels: Mapping[int, str],
    bound: list[int],
    x: Mapping[int, frozenset[int]],
    z: Mapping[int, frozenset[int]],
) -> dict[int, frozenset[int]]:
    """A correction set for each measured node of ``bound`` that has one, from a single elimination.

    The factor of the correction of ``u`` on every other node ``v`` of ``bound`` must be ``X`` if ``v ∈ x[u]``
    times ``Z`` if ``v ∈ z[u]``, up to what the label of ``v`` absorbs; the nodes outside ``bound`` are free.
    The search binds the past, with nothing on it; the way back binds every node, with what the pattern
    does there.
    """
    A = _adjacency(og)
    index = {n: k for k, n in enumerate(og.nodes)}
    measured = [u for u in bound if u in labels]
    unknown = [v for v in og.prepared if v not in bound or labels.get(v) in ("X", "Y")]
    rows = [index[v] for v in bound if labels.get(v) != "Z"]
    y_nodes = np.diag([labels.get(v) == "Y" for v in og.nodes]).astype(np.uint8)

    # columns: the measured nodes u; known[v, u] = the part of p(u) fixed in advance, target[v, u] = Odd(p(u))_v
    known = np.zeros((len(og.nodes), len(measured)), dtype=np.uint8)
    target = np.zeros_like(known)
    for column, u in enumerate(measured):
        for v in bound:
            in_x, in_z, label = v in x.get(u, ()), v in z.get(u, ()), labels.get(v)
            if v == u:
                known[index[v], column] = label in ("XZ", "YZ", "Z")
                target[index[v], column] = label in ("XY", "XZ", "X", "Y")
            elif label == "Y":
                target[index[v], column] = in_x != in_z
            else:
                known[index[v], column] = in_x and label != "X"
                target[index[v], column] = in_z
    onto_input = known[[index[n] for n in og.inputs]].any(axis=0)

    matrix = (A ^ y_nodes)[np.ix_(rows, [index[v] for v in unknown])]
    solutions, solvable = gf2.solve(matrix, (target ^ (A @ known) % 2)[rows])
    sets = {}
    for column, u in enumerate(measured):
        if solvable[column] and not onto_input[column]:
            fixed = {og.nodes[k] for k in np.flatnonzero(known[:, column])}
            sets[u] = frozenset(fixed | {unknown[k] for k in np.flatnonzero(solutions[:, column])})
    return sets


# ----------------------------------------------------------------------------- search and way back
def find_qubit_flow(og: OpenGraph, labels: Mapping[int, str] | None = None) -> QubitFlow | None:
    """A flow of ``og`` with the fewest layers, or ``None`` when it has none.

    With planes only, a generalised flow; with Pauli axes among the labels, a Pauli flow.

    Parameters
    ----------
    og
        Open graph whose edges all have weight 1.
    labels
        ``{u: label}`` for the measured nodes (:data:`LABELS`); ``"XY"`` for the nodes left out.

    Raises
    ------
    InputError
        A weight is not 1, or ``labels`` names a node that is not measured or an unknown label.
    """
    labels_ = _labels(og, labels)
    _adjacency(og)
    found = search_by_layers(og, lambda past: _correction_sets(og, labels_, past, {}, {}))
    return None if found is None else QubitFlow(og, found[1], labels_)


def qubit_causal_flow(og: OpenGraph) -> QubitFlow | None:
    """A causal flow of ``og`` with the fewest layers, or ``None``: every node in ``XY``, corrected by one neighbour.

    Parameters
    ----------
    og
        Open graph whose edges all have weight 1.

    Raises
    ------
    InputError
        A weight is not 1.
    """
    _adjacency(og)
    found = search_by_layers(og, lambda past: causal_corrections(og, past))
    return None if found is None else QubitFlow(og, {u: {v} for u, v in found[1].items()})


def flow_of_pattern(pattern: QubitPattern, pauli: bool = False) -> QubitFlow | None:
    """The flow whose corrections ``pattern`` applies, or ``None`` when they come from no flow.

    The pattern is put in standard form; ``X`` corrections are read from its ``s`` domains and ``X``
    commands, ``Z`` corrections from its ``t`` domains and ``Z`` commands. A flow found this way proves
    that the pattern is deterministic. ``None`` proves nothing for a pattern with Pauli measurements
    (try ``pauli=True``) or with special angles.

    Parameters
    ----------
    pattern
        A qubit pattern whose nodes are prepared in ``|+⟩``.
    pauli
        Whether to label the measurements at multiples of ``π/2`` with their Pauli axis
        (:func:`pauli_label`), which allows more corrections, instead of their plane.

    Raises
    ------
    InputError
        A node is prepared in another state than ``|+⟩``, or the pattern has no standard form.
    """
    for c in pattern.commands:
        if isinstance(c, N) and (c.plane, c.angle) != ("XY", 0.0):
            raise InputError(
                f"a flow needs nodes prepared in |+⟩; node {c.node} is prepared in ({c.plane}, {c.angle:g})"
            )
    standard = pattern.standardize()
    labels = {u: pauli_label(*m) if pauli else m[0] for u, m in standard.measurements.items()}
    x: dict[int, frozenset[int]] = dict.fromkeys(standard.measured, frozenset())
    z = dict(x)
    for c in standard.commands:
        if isinstance(c, M):
            s, t = c.s_domain, c.t_domain
        elif isinstance(c, X):
            s, t = c.domain, frozenset()
        elif isinstance(c, Z):
            s, t = frozenset(), c.domain
        else:
            continue
        for u in s:
            x[u] |= {c.node}
        for u in t:
            z[u] |= {c.node}
    og = standard.open_graph()
    sets = _correction_sets(og, labels, list(og.nodes), x, z)
    return QubitFlow(og, sets, labels) if len(sets) == len(labels) else None
