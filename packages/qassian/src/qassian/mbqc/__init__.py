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

Planned: CV flow (S16), logical circuits (S17), the qubit patterns and flows (Q2–Q4) and the GKP
encoding (Q7).
"""

from __future__ import annotations

from . import gadgets, graph_rules, graph_states, graphs, lowering, open_graphs, patterns, witnesses
from .graphs import Graph
from .lowering import to_program
from .open_graphs import OpenGraph
from .patterns import E, M, N, Pattern, X, Z, outcome

__all__ = [
    "E",
    "Graph",
    "M",
    "N",
    "OpenGraph",
    "Pattern",
    "X",
    "Z",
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
