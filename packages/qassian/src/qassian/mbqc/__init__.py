"""Measurement-based quantum computing: the pattern language (layer 2, decisions D9, D16, D20).

Implemented (S14):

* :mod:`~qassian.mbqc.graphs` -- weighted graphs with real or complex weights and their
  generators (line, ring, star, complete, grid);
* :mod:`~qassian.mbqc.graph_states` -- finitely squeezed cluster states, made with CZ gates or with
  squeezers and one interferometer; the Gaussian graph ``Z`` of a pure state; nullifiers and their
  covariance;
* :mod:`~qassian.mbqc.graph_rules` -- Gaussian gates and homodyne measurements as transformations of
  ``Z``;
* :mod:`~qassian.mbqc.witnesses` -- entanglement witnesses from nullifier variances.

Implemented (S15):

* :mod:`~qassian.mbqc.patterns` -- the commands N, E, M, X, Z, patterns, their validation, standard
  form and JSON; :mod:`~qassian.mbqc.open_graphs` -- graphs with inputs and outputs;
* :mod:`~qassian.mbqc.lowering` -- the ideal lowering of a pattern to an ``ir.Program`` (D20);
* :mod:`~qassian.mbqc.gadgets` -- the wire, a chain of wires and the CZ gadget.

Implemented (S16):

* :mod:`~qassian.mbqc.flows` -- CV flow (Booth and Markham 2023): the correction matrix, the search by
  layers with least-squares or L1 corrections, the check of a given order, causal flow, and the
  pattern of a flow.

Planned: logical circuits (S17), the qubit patterns and flows (Q2–Q4) and the GKP
encoding (Q7).
"""

from __future__ import annotations

from . import flows, gadgets, graph_rules, graph_states, graphs, lowering, open_graphs, patterns, witnesses
from .flows import CVFlow, causal_flow, check_order, find_cv_flow
from .graphs import Graph
from .lowering import to_program
from .open_graphs import OpenGraph
from .patterns import E, M, N, Pattern, X, Z, outcome

__all__ = [
    "CVFlow",
    "E",
    "Graph",
    "M",
    "N",
    "OpenGraph",
    "Pattern",
    "X",
    "Z",
    "causal_flow",
    "check_order",
    "find_cv_flow",
    "flows",
    "gadgets",
    "graph_rules",
    "graph_states",
    "graphs",
    "lowering",
    "open_graphs",
    "outcome",
    "patterns",
    "to_program",
    "witnesses",
]
