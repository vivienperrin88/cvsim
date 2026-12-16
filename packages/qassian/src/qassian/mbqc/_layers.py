"""The search by layers that CV and qubit flows share (decision D16).

A flow measures the nodes of an open graph in layers: layer 0 holds the outputs and layer ``k + 1``
is measured before layer ``k``. The search goes backwards in time from the outputs (Mhalla and
Perdrix, "Finding optimal flows efficiently", ICALP 2008): each round puts into the next layer
every unresolved node that can be corrected while all unresolved nodes count as its past. What
"can be corrected" means is the equation of each kind of flow, over the reals for CV modes and over
GF(2) for qubits, and is given as a function. When a past node becomes a future one, conditions
disappear and corrections appear, never the reverse; so a node that can be corrected stays
correctable, the search finds a flow whenever one exists, and no flow has fewer layers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from .open_graphs import OpenGraph

Layers = tuple[tuple[int, ...], ...]


def search_by_layers[T](
    og: OpenGraph, correctable: Callable[[list[int]], Mapping[int, T]]
) -> tuple[Layers, dict[int, T]] | None:
    """The layers of ``og`` and the correction of each measured node, or ``None`` when a round adds no node.

    Parameters
    ----------
    og
        Open graph; its outputs are layer 0.
    correctable
        Given the unresolved nodes (the past, in the order of ``og.nodes``), the corrections
        ``{node: correction}`` of those that can be corrected with that past.
    """
    layers = [tuple(sorted(og.outputs))]
    corrections: dict[int, T] = {}
    past = list(og.measured)
    while past:
        found = correctable(past)
        if not found:
            return None
        layers.append(tuple(sorted(found)))
        corrections.update(found)
        past = [n for n in past if n not in found]
    return tuple(layers), corrections


def causal_corrections(og: OpenGraph, past: list[int]) -> dict[int, int]:
    """``{u: f(u)}`` for the nodes of ``past`` that one resolved neighbour can correct (a causal flow).

    Each resolved non-input node ``v`` with exactly one neighbour ``u`` in the past corrects it:
    ``f(u) = v``. The smallest such ``v`` is kept.
    """
    index = {n: k for k, n in enumerate(og.nodes)}
    edges = og.graph.adjacency != 0
    found: dict[int, int] = {}
    for v in sorted(set(og.nodes) - set(past) - set(og.inputs)):
        neighbours = [u for u in past if edges[index[u], index[v]]]
        if len(neighbours) == 1:
            found.setdefault(neighbours[0], v)
    return found
