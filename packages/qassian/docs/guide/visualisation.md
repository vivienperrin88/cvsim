# Drawings of programs and graphs

## The idea

A program or a graph is easier to check when you can see it: which mode a gate acts on, which
measurement feeds which correction, which nodes a cluster state links and how far it is from the
ideal. `qassian.viz` draws both. Every drawing is first a *scene*: a list of plain shapes (lines,
boxes, circles, D-shaped detectors, text) in abstract units, each tagged with what it draws. Renderers
then turn the scene into SVG (shown inline by Jupyter), TikZ (for LaTeX documents such as the guide
book), plain text (for terminals) or a matplotlib figure. Because the scene is data, the tests read a
drawing by its structure, not by its pixels: each operation drawn once, each feed-forward line from
its measurement to its target, each shape inside the picture (decision D19).

## Conventions

**Circuits.** One horizontal wire per mode, named at the left, in register order. Operations sit in
columns as early as their modes allow; an operation on modes $a$ and $b$ also blocks the wires
between them. A measurement ends its wire; a later preparation starts it again. A double orange
line runs from a measurement, along its ended wire, to every operation whose parameter depends on its
outcome; the outcome's label is written on that line. Numbers have three significant digits;
coefficients of expressions too; expressions of outcomes and free parameters are written as
they are, `X(1.41*u)`, `R(θ)`.

| | `style="gates"` (default) | `style="optics"` |
| --- | --- | --- |
| preparation, gate | blue box with name and parameters | same |
| CZ | dots joined by a line | box |
| CX | dot on the control, open circle on the target (`●`, `⊕` in text) | the same |
| beam splitter | box | crossing paths |
| phase shift `R` | box | small circle |
| loss | dashed grey box | mirror and a dashed leak |
| other channels | dashed grey box | same |
| measurements | green box: `x`, `p`, `x(φ)`, `n`, `click`, `het`, `x_LO` | green D-shaped detector |

The optics style follows the look of Perceval's physical skin; the gates style is closer to its
symbolic skin and to circuit diagrams (Perceval documentation, read 2026-11-20).

**Graphs.** Nodes are numbered circles, edges straight lines. Weights are written on the edges
unless all are 1. A diagonal entry is a self-loop pointing into the widest free angle around its
node, labelled with its value: for a Gaussian graph $Z$ the imaginary loops $ie^{-2r}$ show the
finite squeezing (guide page [graphs](graphs.md)). Node positions come from
`viz.layouts`: `grid`, `circle` and `line` match the generators of `mbqc.graphs`, and `spectral`,
the default, places any graph from its Laplacian, falling back to a circle when that layout is not
unique.

**Patterns.** A [pattern](patterns.md) is drawn as the graph of its `E` commands, with the
pattern's own node numbers. Input nodes are boxed in a square, output nodes have a double ring,
and the measurements are listed below the graph in time order, one line each: `M2: p` for a plain
measurement of $p$, otherwise its non-zero parameters, `M1: α=-0.8*m0, β=0.4`. The default layout,
`viz.layouts.layered`, puts the inputs in the first column and each other node one column further
than its nearest input, so a wire or a chain reads from left to right.

**Flows.** A [CV flow](flows.md) is drawn in graphix's style: its layers in columns, the first
measured on the left and the outputs on the right (`viz.layouts.columns`), the graph's edges dashed
with their weights two thirds along, and one orange arrow from each measured node $j$ to each node $k$
of its correction, labelled with $c_k$ near its tail: the correction is $X_k(-c_k m_j)$. The text
rendering lists the corrections as `j → k: c`. A [qubit flow](qubit_flows.md) is drawn the same way, with
plain arrows from $u$ to the other nodes of $p(u)$, every other layer lowered so that an arrow that skips
a layer passes beside its nodes. Lines below the graph give the nodes of each plane or axis and those
that belong to their own correction set.

**Step by step.** `viz.steps(pattern)` follows a Gaussian pattern through its measurements. The
state of the nodes not yet measured stays pure, so each step is the graph view of its Gaussian graph
$Z$ (complex weights, self-loops), obtained by the graph rules of [graphs](graphs.md): the shear of
the measurement's $\beta$, then the homodyne of $p$. The node measured next has a ring in the colour of
measurements; nodes keep their places from frame to frame. A frame holds only the graph, so its
canvas fits it; the caption of each step (`Steps.captions`) is written once, next to the controls. The frames come in one self-contained HTML
page with *previous* and *next* buttons and a slider, shown inline in a notebook and saved with
`save("steps.html")`. The outcomes and the corrections only move the mean, so the graphs do not depend
on them. [A first CV-MBQC program](../tutorials/notebooks/12_a_first_cv_mbqc_program.ipynb) steps
through the pattern of a two-mode circuit.

## In qassian

- `viz.draw(program, style="gates")`, `viz.draw(graph, positions=None)`,
  `viz.draw(pattern, positions=None)` and `viz.draw(flow, positions=None)` return a `Drawing`; a
  logical `mbqc.Circuit` is drawn as the program it lowers to.
  Nothing is drawn unless you call `draw`: programs, graphs, patterns and flows do not depend on
  `viz`.
- `viz.steps(pattern, inputs=None, positions=None)` returns `Steps`: `scenes`, `captions`, `html()`,
  `fragment()`, `save(path)`; the graphs come from `mbqc.stepping.measurement_steps`, which needs
  numeric $\beta$ and $\gamma = 0$ (signal-shift a pattern first) and a pure input state.
- `Drawing.svg()`, `.tikz()`, `.text()`, `.matplotlib(ax=None)` (needs the extra `qassian[plot]`),
  `.save(path)` with the suffix `.svg`, `.tex`, `.txt`, `.pdf` or `.png`. In Jupyter a `Drawing`
  displays itself as SVG.
- `Drawing.scene` holds the shapes (`viz.scene`), each with its `role` and `owner` (the index of its
  operation or node), for tests and for your own renderers.

## Examples

The teleportation program of the [feed-forward](feedforward.md) page, as text:

```python
import math

import numpy as np

from qassian import ir, viz
from qassian.mbqc import graph_states, graphs

program = (
    ir.Program(["input", "alice", "bob"])
    >> ir.op("Coherent", 0, alpha=0.5 + 0.2j)
    >> ir.op("S2", (1, 2), r=0.6)
    >> ir.op("BS", (0, 1), theta=math.pi / 4)
    >> ir.op("Homodyne", 1, phi=0.0, label="u")
    >> ir.op("Homodyne", 0, phi=math.pi / 2, label="v")
    >> ir.op("X", 2, s=1.414 * ir.ref("u"))
    >> ir.op("Z", 2, t=1.414 * ir.ref("v"))
    >> ir.op("Loss", 2, eta=0.9)
)
drawing = viz.draw(program)
assert drawing.text() == (
    "input ──|0.5+0.2i⟩──BS(0.785)──p → v\n"
    "alice ───S2(0.6)────BS(0.785)──x → u\n"
    "bob   ───S2(0.6)──────────────────────X(1.41*u)──Z(1.41*v)──Loss(0.9)\n"
)
# two feed-forward lines, each drawn as a horizontal and a vertical segment
assert sum(s.role == "classical" and type(s).__name__ == "Line" for s in drawing.scene.shapes) == 4
```

The same program in both styles (the SVG files are the reference files of the tests):

![The teleportation program, gates style](images/teleportation_gates.svg)

![The teleportation program, optics style](images/teleportation_optics.svg)

A 2 × 3 cluster state with 10 dB of squeezing, laid out as its lattice: each node carries its
imaginary self-loop $ie^{-2r}$.

```python
Z = graph_states.canonical_graph(graphs.grid(2, 3), 1.0)
picture = viz.draw(Z, positions=viz.layouts.grid(2, 3))
assert picture.text().splitlines()[0] == "graph: 6 nodes, 7 edges"
loops = [s for s in picture.scene.shapes if s.role == "loop" and type(s).__name__ == "Text"]
assert len(loops) == 6 and {t.text for t in loops} == {"i0.135"}
assert picture.svg().startswith("<svg") and "\\begin{tikzpicture}" in picture.tikz()
```

![A 2 x 3 cluster state with its self-loops](images/cluster_2x3.svg)

The CZ gadget of the [patterns](patterns.md) page: inputs 0 and 1 on the left, outputs 2 and 3 on
the right, joined by the edge of weight $g = 0.7$.

```python
from qassian.mbqc import gadgets

gadget = viz.draw(gadgets.cz_gadget(2.0, 0.7))
assert gadget.text().splitlines()[-4:] == ["inputs: 0, 1", "outputs: 2, 3", "M0: p", "M1: p"]
```

![The CZ gadget as a pattern](images/cz_gadget.svg)

The flow of the same open graph: each input is corrected onto the output it is wired to, by
$1/w = 0.769$.

```python
from qassian.mbqc import Graph, OpenGraph, find_cv_flow

og = OpenGraph(Graph.from_edges(4, [(0, 2, 1.3), (1, 3, 1.3), (2, 3, 0.7)]), inputs=[0, 1], outputs=[2, 3])
flow = viz.draw(find_cv_flow(og))
assert flow.text().splitlines()[-1] == "corrections: 0 → 2: 0.769, 1 → 3: 0.769"
```

![The flow of the CZ-gadget graph](images/cz_flow.svg)

A Pauli flow: nodes 1 and 2 are measured along $X$, node 4 in the $YZ$ plane.

```python
from qassian.mbqc import find_qubit_flow

og = OpenGraph(Graph.from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 4)]), inputs=[0], outputs=[3])
drawing = viz.draw(find_qubit_flow(og, {1: "X", 2: "X", 4: "YZ"}))
assert drawing.text().splitlines()[-1] == "corrections: 0 → 1, 0 → 3, 1 → 2, 2 → 3"
```

![A Pauli flow](images/pauli_flow.svg)

A chain of two steps, measured one node at a time: three frames, in a page that parses as XML.

```python
import xml.etree.ElementTree as ET

view = viz.steps(gadgets.chain(1.0, [(0.1, 0.2), (0.0, 0.3)]))
assert len(view) == 3 and view.captions[1] == "step 1: measured 0; next: M1"
assert ET.fromstring(view.html()).tag == "{http://www.w3.org/1999/xhtml}html"
```

## Pitfalls and comparison with other libraries

- **Explicit drawing.** A `Program`, a `Pattern` or a `Graph` does not display itself in a notebook; call
  `viz.draw(...)` (the last expression of a cell then shows the drawing).
- **Matplotlib is optional.** SVG, TikZ and text need nothing; `.matplotlib()`, `.pdf` and `.png`
  need `qassian[plot]`.
- **Flows with many corrections are busy.** A node corrected onto several nodes has one arrow each;
  the text rendering gives the exact list.
- **Dense graphs are busy.** A Gaussian graph made with one interferometer links every pair of
  nodes; its drawing shows every weight. Draw `Z.real` or a thresholded matrix to see the cluster
  structure.
- **Spectral layouts of symmetric graphs** are ambiguous; `draw` then falls back to a circle. Pass
  `positions=viz.layouts.grid(rows, cols)` for lattices.
- **Other libraries.** graphix draws open graphs, flows and corrections with matplotlib, nodes in
  columns by flow order; Perceval draws photonic circuits as text, SVG, LaTeX or matplotlib with a
  physical and a symbolic skin; Strawberry Fields writes LaTeX circuits without measurements. The
  structure of these drawings is not compared number for number; the conventions above map
  qassian's views onto theirs.
