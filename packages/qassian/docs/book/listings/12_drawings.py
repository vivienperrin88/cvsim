"""Drawings: a program as a circuit, a graph with its self-loops, read back by structure."""

import math

from qassian import ir, viz
from qassian.mbqc import graph_states, graphs

program = (
    ir.Program(["a", "b"])
    >> ir.op("Squeezed", 0, r=0.5)
    >> ir.op("Squeezed", 1, r=0.5, phi=math.pi)
    >> ir.op("CZ", (0, 1), g=1.0)
    >> ir.op("Homodyne", 0, phi=math.pi / 2, label="m")
    >> ir.op("X", 1, s=-1.0 * ir.ref("m"))  # a correction fed forward
)
drawing = viz.draw(program)
labels = [s.text for s in drawing.scene.shapes if s.role == "label"]
assert labels == ["sq(0.5)", "sq(0.5, 3.14)", "CZ(1)", "p", "X(-m)"]

# every operation is drawn, and the feed-forward line leaves the measurement
owners = {s.owner for s in drawing.scene.shapes if s.owner is not None}
assert owners == set(range(len(program.ops)))
assert any(s.role == "classical" for s in drawing.scene.owned_by(4))

# a cluster state as a graph: one self-loop i e^{-2r} per node
Z = graph_states.canonical_graph(graphs.line(3), 1.0)
graph = viz.draw(Z, positions=viz.layouts.line(3))
assert graph.text().endswith("self-loops: 0 i0.135, 1 i0.135, 2 i0.135\n")
assert graph.svg().startswith("<svg") and graph.tikz().startswith("\\begin{tikzpicture}")
