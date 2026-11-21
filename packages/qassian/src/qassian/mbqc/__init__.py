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

Planned: open graphs and patterns (S15), CV flow (S16), logical circuits (S17), the qubit patterns
and flows (Q2–Q4) and the GKP encoding (Q7).
"""

from __future__ import annotations

from . import graph_rules, graph_states, graphs, witnesses
from .graphs import Graph

__all__ = ["Graph", "graph_rules", "graph_states", "graphs", "witnesses"]
