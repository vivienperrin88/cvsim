"""Open graphs: a weighted graph with input and output nodes (roadmap S15; flows use them in S16).

An open graph ``(G, I, O)`` is the resource of a pattern before any measurement angle is chosen: the
graph of its ``E`` commands, the nodes that receive the data (``I``) and the nodes left unmeasured
(``O``). Inputs and outputs may overlap (a node that is never measured and never prepared). Nodes
carry labels, the node numbers of the pattern; row ``k`` of the graph is node ``nodes[k]``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..errors import InputError
from .graphs import Graph

__all__ = ["OpenGraph"]


@dataclass(frozen=True)
class OpenGraph:
    """A graph with labelled nodes, inputs and outputs.

    Parameters
    ----------
    graph
        Weighted graph; row ``k`` is node ``nodes[k]``.
    inputs, outputs
        Labels of the input and output nodes.
    nodes
        Labels of the rows (default ``0, 1, …, N−1``).

    Raises
    ------
    InputError
        Labels are repeated or name no node, or ``nodes`` does not match the graph.
    """

    graph: Graph
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    nodes: tuple[int, ...]

    def __init__(self, graph: Graph, inputs: Sequence[int], outputs: Sequence[int], nodes: Sequence[int] | None = None):
        labels = tuple(range(graph.num_nodes)) if nodes is None else tuple(int(n) for n in nodes)
        if len(labels) != graph.num_nodes or len(set(labels)) != len(labels):
            raise InputError(f"nodes must be {graph.num_nodes} distinct labels, got {list(labels)}")
        for name, group in (("inputs", inputs), ("outputs", outputs)):
            values = [int(n) for n in group]
            if len(set(values)) != len(values) or any(n not in labels for n in values):
                raise InputError(f"{name} must be distinct labels among {list(labels)}, got {list(group)}")
        object.__setattr__(self, "graph", graph)
        object.__setattr__(self, "inputs", tuple(int(n) for n in inputs))
        object.__setattr__(self, "outputs", tuple(int(n) for n in outputs))
        object.__setattr__(self, "nodes", labels)

    @property
    def measured(self) -> tuple[int, ...]:
        """The nodes that are not outputs: those a pattern on this graph measures."""
        return tuple(n for n in self.nodes if n not in self.outputs)

    @property
    def prepared(self) -> tuple[int, ...]:
        """The nodes that are not inputs: those a pattern on this graph prepares with ``N``."""
        return tuple(n for n in self.nodes if n not in self.inputs)
