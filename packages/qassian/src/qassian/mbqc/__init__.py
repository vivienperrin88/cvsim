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

Implemented (S17):

* :mod:`~qassian.mbqc.circuits` -- logical circuits of Gaussian gates and their gate-by-gate lowering;
* :mod:`~qassian.mbqc.transpilation` -- circuits to patterns, with the single-mode gadget of
  :mod:`~qassian.mbqc.gadgets`; :func:`~qassian.mbqc.lowering.pattern_map`, the exact Gaussian map
  of a pattern;
* :mod:`~qassian.mbqc.precontraction` -- non-adaptive homodyne nodes measured on the resource first.

Implemented (S18):

* :mod:`~qassian.mbqc.stepping` -- the Gaussian graph of the unmeasured nodes after each measurement
  (drawn by :func:`qassian.viz.steps`); samplers and sweeps are in :mod:`qassian.experiments`.

Implemented (Q2):

* :mod:`~qassian.mbqc.qubit_patterns` -- qubit patterns: the commands N, E, M (plane, angle, s and t
  domains), X, Z and C, validation, standard form, signal shifting, JSON and the lowering to a
  qubit program run by the state-vector and density-matrix backends.

Implemented (Q3):

* :mod:`~qassian.mbqc.qubit_flows` -- causal flow, generalised flow and Pauli flow of qubit open graphs
  (one linear system over GF(2) per layer), the pattern of a flow and the flow of a pattern.

Implemented (Q4):

* :mod:`~qassian.mbqc.pauli_removal` -- the Pauli measurements of a qubit pattern done in advance on its
  graph, which leaves a smaller pattern; :meth:`QubitPattern.minimize_space` reorders the rest.

Implemented (Q5):

* :mod:`~qassian.mbqc.qubit_circuits` -- logical circuits of qubit gates with free angles, their transpilation
  to patterns, and the circuit of a causal flow; :mod:`~qassian.mbqc.qasm` -- their OpenQASM 3 text.

Planned: qubit noise models (Q6) and the GKP encoding (Q7).
"""

from __future__ import annotations

from . import (
    circuits,
    flows,
    gadgets,
    graph_rules,
    graph_states,
    graphs,
    lowering,
    open_graphs,
    patterns,
    pauli_removal,
    precontraction,
    qasm,
    qubit_circuits,
    qubit_flows,
    qubit_patterns,
    stepping,
    transpilation,
    witnesses,
)
from .circuits import Circuit
from .flows import CVFlow, causal_flow, check_order, find_cv_flow
from .graphs import Graph
from .lowering import pattern_map, to_program
from .open_graphs import OpenGraph
from .patterns import E, M, N, Pattern, X, Z, outcome
from .pauli_removal import PauliRemoval, remove_pauli_measurements
from .precontraction import Precontracted, precontract, removable
from .qasm import to_qasm3
from .qubit_circuits import FlowCircuit, QubitCircuit, TranspiledQubits, circuit_of_flow, transpile_qubits
from .qubit_flows import QubitFlow, find_qubit_flow, flow_of_pattern, qubit_causal_flow
from .qubit_patterns import QubitPattern
from .transpilation import Transpiled, transpile

__all__ = [
    "CVFlow",
    "Circuit",
    "E",
    "FlowCircuit",
    "Graph",
    "M",
    "N",
    "OpenGraph",
    "Pattern",
    "PauliRemoval",
    "Precontracted",
    "QubitCircuit",
    "QubitFlow",
    "QubitPattern",
    "Transpiled",
    "TranspiledQubits",
    "X",
    "Z",
    "causal_flow",
    "check_order",
    "circuit_of_flow",
    "circuits",
    "find_cv_flow",
    "find_qubit_flow",
    "flow_of_pattern",
    "flows",
    "gadgets",
    "graph_rules",
    "graph_states",
    "graphs",
    "lowering",
    "open_graphs",
    "outcome",
    "pattern_map",
    "patterns",
    "pauli_removal",
    "precontract",
    "precontraction",
    "qasm",
    "qubit_causal_flow",
    "qubit_circuits",
    "qubit_flows",
    "qubit_patterns",
    "removable",
    "remove_pauli_measurements",
    "stepping",
    "to_program",
    "to_qasm3",
    "transpilation",
    "transpile",
    "transpile_qubits",
    "witnesses",
]
