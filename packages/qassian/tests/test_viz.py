"""qassian.viz (V1, decision D19): drawings checked by structure, not by pixels.

References: the program or graph itself (every operation drawn once, in its program order, on its
modes; every feed-forward line from its measurement to its target; every edge, node and self-loop of
the graph), closed forms for the layouts and the labels, XML parsing for SVG, pdfLaTeX for TikZ, and
the artists matplotlib creates. Reference files in ``tests/reference/viz`` pin the SVG, TikZ and text
output byte for byte; after an intended change, regenerate them with
``QASSIAN_UPDATE_REFERENCES=1 uv run pytest tests/test_viz.py`` and review the diff.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from qassian import ir, viz
from qassian.errors import InputError, ShapeError
from qassian.ir import SPECS, op
from qassian.mbqc import (
    Circuit,
    E,
    Graph,
    M,
    N,
    OpenGraph,
    Pattern,
    QubitCircuit,
    find_cv_flow,
    find_qubit_flow,
    gadgets,
    graph_states,
    graphs,
    outcome,
)
from qassian.viz import layouts
from qassian.viz.circuit import CHAR, label
from qassian.viz.graph import MARGIN, _extent, weight_text
from qassian.viz.scene import Circle, Line, Polygon, Rect, Text
from qassian.viz.tikz import latex_text

REFERENCE = Path(__file__).parent / "reference" / "viz"
TOL = 1e-9


def teleportation() -> ir.Program:
    return (
        ir.Program(["input", "alice", "bob"])
        >> op("Coherent", 0, alpha=0.5 + 0.2j)
        >> op("S2", (1, 2), r=0.6)
        >> op("BS", (0, 1), theta=math.pi / 4)
        >> op("Homodyne", 1, phi=0.0, label="u")
        >> op("Homodyne", 0, phi=math.pi / 2, label="v")
        >> op("X", 2, s=1.414 * ir.ref("u"))
        >> op("Z", 2, t=1.414 * ir.ref("v"))
        >> op("Loss", 2, eta=0.9)
    )


def every_operation() -> ir.Program:
    """Each registered operation once, a gate between non-adjacent modes, a measured mode prepared again, a free
    parameter and a heterodyne outcome used in an expression."""
    p = ir.Program(4)
    samples = {
        "Vacuum": {}, "Coherent": {"alpha": 0.3}, "Squeezed": {"r": 0.4, "phi": 0.2}, "Thermal": {"nbar": 0.1},
        "Fock": {"n": 2}, "D": {"alpha": 0.1j}, "X": {"s": 0.2}, "Z": {"t": -0.2}, "R": {"theta": ir.Parameter("θ")},
        "S": {"r": 0.3}, "P": {"s": 0.5}, "F": {}, "BS": {"theta": 0.4, "phi": 0.1}, "S2": {"r": 0.2}, "CZ": {"g": 1.0},
        "CX": {"g": 0.5}, "Interferometer": {"U": np.eye(3)}, "Symplectic": {"S": np.eye(4)}, "Kerr": {"kappa": 0.1},
        "Loss": {"eta": 0.8}, "Amplifier": {"gain": 1.2}, "AdditiveNoise": {"sigma2": 0.1},
        "PhaseNoise": {"sigma": 0.1}, "Homodyne": {"phi": 0.7}, "HomodyneLO": {"lo": [0.6, 0.8]},
        "Heterodyne": {}, "PNR": {}, "Threshold": {},
    }  # fmt: skip
    assert set(samples) == {name for name, spec in SPECS.items() if spec.register == "mode"}
    modes = {"BS": (0, 2), "S2": (1, 3), "CZ": (0, 3), "CX": (2, 1), "Interferometer": (0, 1, 2), "Symplectic": (2, 3)}
    for name, params in samples.items():
        if name in ("Homodyne", "HomodyneLO", "Heterodyne", "PNR", "Threshold"):
            continue
        p = p >> op(name, modes.get(name, 1), **params)
    p = p >> op("Heterodyne", 0, label="h") >> op("X", 1, s=0.5 * ir.ref("h", "x")) >> op("Vacuum", 0)
    p = p >> op("Homodyne", 0, phi=0.7) >> op("Vacuum", 0)
    p = p >> op("HomodyneLO", (2, 3), lo=[0.6, 0.8], label="b") >> op("PNR", 0) >> op("Threshold", 1, label="c")
    assert {o.name for o in p.ops} == set(samples)
    return p


def every_qubit_operation() -> ir.Program:
    """Each qubit operation once (Q1), a two-qubit gate and a channel on non-adjacent qubits, a measured qubit prepared
    again, and a rotation whose angle depends on an outcome."""
    p = (
        ir.Program(3)
        >> [op("qZero", 0), op("qPlus", 1), op("qPlanar", 2, plane="YZ", angle=0.3)]
        >> [op(name, 1) for name in ("qX", "qY", "qZ", "qH", "qS", "qSDG")]
        >> [op("qRX", 0, theta=0.2), op("qRY", 1, theta=0.4), op("qClifford", 2, index=7)]
        >> [op("qCZ", (0, 2)), op("qCX", (1, 0)), op("qSWAP", (1, 2))]
        >> [op("qRZZ", (2, 0), theta=0.3), op("qCCX", (2, 0, 1))]
        >> [op("qDepolarizing", 0, p=0.1), op("qDephasing", 1, p=0.1), op("qAmplitudeDamping", 2, gamma=0.2)]
        >> op("qKraus", (0, 2), kraus=[np.eye(4)])
        >> op("qMeasure", 0, plane="XZ", angle=0.5, label="m")
        >> op("qRZ", 1, theta=np.pi * ir.ref("m"))
        >> op("qZero", 0)
    )
    assert {o.name for o in p.ops} == {name for name, spec in SPECS.items() if spec.register == "qubit"}
    return p


PROGRAMS = {
    "teleportation": teleportation(),
    "every_operation": every_operation(),
    "every_qubit_operation": every_qubit_operation(),
}


def labels_of(scene, k):
    return [s for s in scene.owned_by(k) if isinstance(s, Text) and s.role == "label"]


def box(scene, k):
    """Bounding box of operation k's shapes, classical lines and texts excluded."""
    ys, xs = [], []
    for s in scene.owned_by(k):
        if isinstance(s, Rect):
            xs += [s.x, s.x + s.width]
            ys += [s.y, s.y + s.height]
        elif isinstance(s, Line) and s.role != "classical":
            xs += [s.x1, s.x2]
            ys += [s.y1, s.y2]
        elif isinstance(s, Circle):
            xs += [s.cx - s.r, s.cx + s.r]
            ys += [s.cy - s.r, s.cy + s.r]
        elif isinstance(s, Polygon):
            xs += [x for x, _ in s.points]
            ys += [y for _, y in s.points]
    return min(xs), min(ys), max(xs), max(ys)


def wire_rows(scene):
    return {t.text: t.y for t in scene.with_role("mode")}


# ------------------------------------------------------------------------------- circuit structure
class TestCircuit:
    def test_pauli_powers_are_written_as_exponents(self):
        """A Pauli of power 1 is its letter; another power, an outcome or an expression is its exponent."""
        cases = [(op("qX", 0), "X"), (op("qZ", 0, power=ir.ref("s")), "Z^s"), (op("qY", 0, power=3), "Y^3")]
        cases.append((op("qX", 0, power=ir.ref("a") + ir.ref("b")), "X^(a + b)"))
        for o, text in cases:
            assert label(o) == text

    def test_qubit_cz_and_cx_have_control_dots(self):
        """In the gates style a qubit CZ is two filled dots joined by a line and a qubit CX a dot and a ring, as for
        modes."""
        program = ir.Program(3, [op("qCZ", (0, 2)), op("qCX", (1, 0))])
        scene = viz.draw(program).scene
        for k, filled in ((0, [True, True]), (1, [True, False])):
            dots = [s for s in scene.owned_by(k) if isinstance(s, Circle)]
            assert [d.filled for d in dots] == filled and not any(isinstance(s, Rect) for s in scene.owned_by(k))

    @pytest.mark.parametrize("style", viz.STYLES)
    @pytest.mark.parametrize("name", ["CX", "qCX"])
    @pytest.mark.parametrize("modes", [(0, 2), (2, 0)])
    def test_cx_shows_its_control_and_its_target(self, modes, name, style):
        """The dot of a CX is on its first mode, the control, and the ring on the second, whichever is above, in both
        styles; the text marks them too, and leaves the wire in between unmarked."""
        params = {"g": 0.5} if name == "CX" else {}
        drawing = viz.draw(ir.Program(3, [op(name, modes, **params)]), style=style)
        names = {s.y: int(s.text[1]) for s in drawing.scene.with_role("mode")}
        dots = {s.filled: names[s.cy] for s in drawing.scene.owned_by(0) if isinstance(s, Circle)}
        assert dots == {True: modes[0], False: modes[1]}
        lines = drawing.text().splitlines()
        assert [("●" in line, "⊕" in line) for line in lines] == [(k == modes[0], k == modes[1]) for k in range(3)]

    def test_ccx_shows_its_controls_and_its_target(self):
        """The ring of a CCX is on its third mode, here the middle wire, and the dots are on the two others."""
        drawing = viz.draw(ir.Program(3, [op("qCCX", (2, 0, 1))]))
        dots = sorted((s.cy, s.filled) for s in drawing.scene.owned_by(0) if isinstance(s, Circle))
        assert [filled for _, filled in dots] == [True, False, True]
        assert [("●" in line, "⊕" in line) for line in drawing.text().splitlines()] == [
            (True, False), (False, True), (True, False),
        ]  # fmt: skip

    @pytest.mark.parametrize("name", PROGRAMS)
    @pytest.mark.parametrize("style", viz.STYLES)
    def test_every_operation_is_drawn_once_with_its_label(self, name, style):
        """Each operation owns shapes and exactly one main label equal to label(op), in both styles."""
        program = PROGRAMS[name]
        scene = viz.draw(program, style=style).scene
        for k, o in enumerate(program.ops):
            assert scene.owned_by(k), (k, o.name)
            main = [t for t in labels_of(scene, k) if t.text == label(o)]
            assert len(main) == 1, (k, o.name, [t.text for t in labels_of(scene, k)])
        assert {s.owner for s in scene.shapes if s.owner is not None} == set(range(len(program.ops)))

    @pytest.mark.parametrize("name", PROGRAMS)
    def test_order_rows_and_no_overlap(self, name):
        """On every mode the operations appear left to right in program order; each covers the wires of its modes;
        two operations in the same column do not overlap."""
        program = PROGRAMS[name]
        scene = viz.draw(program).scene
        rows = list(wire_rows(scene).values())
        centre = {k: labels_of(scene, k)[0].x for k in range(len(program.ops))}
        for m in range(program.num_modes):
            xs = [centre[k] for k, o in enumerate(program.ops) if m in o.modes]
            assert xs == sorted(xs) and len(set(xs)) == len(xs)
        boxes = {k: box(scene, k) for k in range(len(program.ops))}
        for k, o in enumerate(program.ops):
            _, y0, _, y1 = boxes[k]
            assert all(y0 - TOL <= rows[m] <= y1 + TOL for m in o.modes)
        for a in range(len(program.ops)):
            for b in range(a + 1, len(program.ops)):
                if math.isclose(centre[a], centre[b]):
                    assert boxes[a][3] < boxes[b][1] or boxes[b][3] < boxes[a][1], (a, b)

    def test_feed_forward_lines_run_from_measurement_to_target(self):
        """Each operation with an expression owns double lines that start just right of its source measurement, on
        that measurement's wire, and end on its own box; the outcome label sits on that line."""
        program = PROGRAMS["every_operation"]
        scene = viz.draw(program).scene
        sources = {o.label: k for k, o in enumerate(program.ops) if o.label}
        found = 0
        for k, o in enumerate(program.ops):
            for name in {r.label for r in o.references}:
                s = sources[name]
                lines = [ln for ln in scene.owned_by(k) if isinstance(ln, Line) and ln.role == "classical"]
                assert lines and all(ln.double for ln in lines)
                sx0, sy0, sx1, sy1 = box(scene, s)
                first, last = lines[0], lines[-1]
                assert sx0 < first.x1 <= sx1 + TOL and math.isclose(first.y1, (sy0 + sy1) / 2)
                tx0, ty0, tx1, ty1 = box(scene, k)
                assert math.isclose(last.x2, (tx0 + tx1) / 2) and (
                    math.isclose(last.y2, ty0) or math.isclose(last.y2, ty1)
                )
                assert any(isinstance(t, Text) and t.text == name and t.role == "classical" for t in scene.owned_by(s))
                found += 1
        assert found == 1
        tele = viz.draw(PROGRAMS["teleportation"]).scene
        assert len(tele.with_role("classical")) == 2 * 2 + 2  # two L-shaped lines, two outcome labels

    def test_a_measurement_ends_its_wire_until_a_new_preparation(self):
        """No wire continues to the right of a measurement, except from a later preparation of the same mode."""
        program = PROGRAMS["every_operation"]
        scene = viz.draw(program).scene
        rows = list(wire_rows(scene).values())
        wires = [w for w in scene.with_role("wire") if isinstance(w, Line)]
        for k, o in enumerate(program.ops):
            if o.kind != "measure":
                continue
            x = labels_of(scene, k)[0].x
            for m in o.modes:
                later = [
                    j
                    for j in range(k + 1, len(program.ops))
                    if m in program.ops[j].modes and program.ops[j].kind == "prepare"
                ]
                resume = labels_of(scene, later[0])[0].x if later else math.inf
                assert not any(math.isclose(w.y1, rows[m]) and w.x2 > x + TOL and w.x1 < resume - TOL for w in wires), (
                    k,
                    m,
                )

    @pytest.mark.parametrize("name", PROGRAMS)
    @pytest.mark.parametrize("style", viz.STYLES)
    def test_everything_is_inside_the_picture(self, name, style):
        """Every shape, and every label with its estimated width, lies inside the canvas."""
        scene = viz.draw(PROGRAMS[name], style=style).scene
        for s in scene.shapes:
            if isinstance(s, Text):
                half = CHAR * len(s.text) / 2
                left = s.x - (0 if s.anchor == "start" else 2 * half if s.anchor == "end" else half)
                right = s.x + (0 if s.anchor == "end" else 2 * half if s.anchor == "start" else half)
                xs, ys = [left, right], [s.y]
            elif isinstance(s, Line):
                xs, ys = [s.x1, s.x2], [s.y1, s.y2]
            elif isinstance(s, Rect):
                xs, ys = [s.x, s.x + s.width], [s.y, s.y + s.height]
            elif isinstance(s, Circle):
                xs, ys = [s.cx - s.r, s.cx + s.r], [s.cy - s.r, s.cy + s.r]
            else:
                xs, ys = [x for x, _ in s.points], [y for _, y in s.points]
            assert min(xs) >= -TOL and max(xs) <= scene.width + TOL, s
            assert min(ys) >= -TOL and max(ys) <= scene.height + TOL, s

    @pytest.mark.parametrize("style", viz.STYLES)
    def test_text_shows_every_operation_on_its_modes(self, style):
        """The text rendering writes each operation's label on the line of each of its modes."""
        program = PROGRAMS["every_operation"]
        lines = dict(line.split(maxsplit=1) for line in viz.draw(program, style=style).text().splitlines())
        for o in program.ops:
            for m in o.modes:
                assert label(o) in lines[program.modes[m].name], (o.name, m)

    def test_optical_table_shapes(self):
        """In the optics style a beam splitter is two crossing paths, a phase shift a circle, a loss a mirror and its
        leak, every detector a D shape; in the gates style CZ and CX are dots joined by a line."""
        program = PROGRAMS["every_operation"]
        optics = viz.draw(program, style="optics").scene
        gates = viz.draw(program).scene
        index = {o.name: k for k, o in reversed(list(enumerate(program.ops)))}
        bs = [s for s in optics.owned_by(index["BS"]) if isinstance(s, Line)]
        assert len(bs) == 2 and math.isclose(bs[0].y1, bs[1].y2) and math.isclose(bs[0].y2, bs[1].y1)
        assert any(isinstance(s, Circle) for s in optics.owned_by(index["R"]))
        assert sum(isinstance(s, Line) for s in optics.owned_by(index["Loss"])) == 2
        for k, o in enumerate(program.ops):
            if o.kind == "measure":
                assert any(isinstance(s, Polygon) for s in optics.owned_by(k))
                assert not any(isinstance(s, Polygon) for s in gates.owned_by(k))
        cz = gates.owned_by(index["CZ"])
        assert sum(isinstance(s, Circle) and s.filled for s in cz) == 2 and not any(isinstance(s, Rect) for s in cz)
        cx = gates.owned_by(index["CX"])
        assert sum(isinstance(s, Circle) and s.filled for s in cx) == 1 and sum(isinstance(s, Circle) for s in cx) == 2

    def test_labels(self):
        """Labels show the short name and the parameters that differ from their defaults, expressions and free
        parameters as written, a homodyne its quadrature."""
        cases = [
            (op("Vacuum", 0), "|0⟩"),
            (op("Coherent", 0, alpha=0.5 + 0.25j), "|0.5+0.25i⟩"),
            (op("Fock", 0, n=3), "|3⟩"),
            (op("Squeezed", 0, r=0.5), "sq(0.5)"),
            (op("S", 0, r=0.5, phi=0.1), "S(0.5, 0.1)"),
            (op("R", 0, theta=ir.Parameter("θ")), "R(θ)"),
            (op("R", 0, theta=ir.Parameter("θ") / 3 - 0.12345), "R(0.333*θ - 0.123)"),
            (op("X", 0, s=2 * ir.ref("m")), "X(2*m)"),
            (op("BS", (0, 1), theta=math.pi / 4), "BS(0.785)"),
            (op("Interferometer", (0, 1), U=np.eye(2)), "U"),
            (op("Loss", 0, eta=0.9, nbar=0.0), "Loss(0.9)"),
            (op("Homodyne", 0), "x"),
            (op("Homodyne", 0, phi=math.pi / 2), "p"),
            (op("Homodyne", 0, phi=0.3, efficiency=0.9), "x(0.3)"),
            (op("Homodyne", 0, phi=ir.ref("m")), "x(m)"),
            (op("PNR", 0, efficiency=0.8), "n"),
        ]
        for o, text in cases:
            assert label(o) == text, (o, label(o))


# ------------------------------------------------------------------------------- graph view
class TestGraph:
    @pytest.mark.parametrize(
        "g", [graphs.line(4), graphs.ring(5), graphs.star(4), graphs.grid(2, 3), graphs.complete(4, 0.5)]
    )
    def test_nodes_edges_and_weights(self, g):
        """One node and one number per node, one line per edge, weights written only when not all equal to 1."""
        scene = viz.draw(g).scene
        assert len(scene.with_role("node")) == g.num_nodes
        assert sorted(t.text for t in scene.with_role("label")) == sorted(str(j) for j in range(g.num_nodes))
        assert len(scene.with_role("edge")) == len(g.edges)
        weights = scene.with_role("weight")
        assert len(weights) == (len(g.edges) if any(w != 1 for *_, w in g.edges) else 0)

    def test_self_loops_of_a_gaussian_graph(self):
        """A canonical cluster state's Z has one self-loop per node, labelled i e^{-2r}, outside the node."""
        Z = graph_states.canonical_graph(graphs.grid(2, 2), 1.0)
        scene = viz.draw(Z).scene
        loops = [s for s in scene.with_role("loop") if isinstance(s, Circle)]
        texts = [s for s in scene.with_role("loop") if isinstance(s, Text)]
        assert len(loops) == len(texts) == 4 and all(t.text == "i0.135" for t in texts)
        nodes = {s.owner: s for s in scene.with_role("node") if isinstance(s, Circle)}
        for c in loops:
            n = nodes[c.owner]
            assert math.hypot(c.cx - n.cx, c.cy - n.cy) > n.r

    def test_text_and_isolated_loops(self):
        """The text lists neighbours, weights and self-loops; a node without neighbours carries its loop above."""
        text = viz.draw(graphs.complete(3, 0.5)).text()
        assert text == "graph: 3 nodes, 3 edges\n0: 1, 2\n1: 0, 2\n2: 0, 1\nweights: 0-1 0.5, 0-2 0.5, 1-2 0.5\n"
        scene = viz.draw(Graph.from_edges(2, [(0, 0, 0.3j)])).scene
        loop = next(c for c in scene.with_role("loop") if isinstance(c, Circle))
        node = next(c for c in scene.with_role("node") if isinstance(c, Circle) and c.owner == 0)
        assert math.isclose(loop.cx, node.cx) and loop.cy < node.cy
        assert viz.draw(Graph.from_edges(2, [(0, 0, 0.3j)])).text().endswith("0: -\n1: -\nself-loops: 0 i0.3\n")

    def test_given_positions_are_kept(self):
        """Given positions are only translated: distances between nodes are those given."""
        xy = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 2.0]])
        nodes = sorted((s.owner, s.cx, s.cy) for s in viz.draw(graphs.line(3), positions=xy).scene.with_role("node"))
        got = np.array([[x, y] for _, x, y in nodes])
        assert np.allclose(got - got[0], xy - xy[0], rtol=0, atol=1e-6)

    def test_layouts(self):
        """Grid, line and circle layouts have their closed forms, neighbours SPACING apart; the spectral layout is
        deterministic, falls back to the circle for a complete or disconnected graph, and gives distinct nodes."""
        s = layouts.SPACING
        assert np.allclose(layouts.grid(2, 3)[4], [s, s], rtol=0, atol=1e-15)
        assert np.allclose(layouts.line(3)[2], [2 * s, 0], rtol=0, atol=1e-15)
        ring = layouts.circle(6)
        assert np.allclose(np.hypot(*(ring[1] - ring[0])), s, rtol=0, atol=1e-12) and ring[0][1] < 0
        assert np.array_equal(layouts.circle(1), [[0.0, 0.0]])
        assert np.array_equal(layouts.spectral(graphs.grid(3, 3)), layouts.spectral(graphs.grid(3, 3)))
        assert np.array_equal(layouts.spectral(graphs.complete(5)), layouts.circle(5))
        assert np.array_equal(layouts.spectral(Graph.from_edges(4, [(0, 1), (2, 3)])), layouts.circle(4))
        assert np.array_equal(layouts.spectral(graphs.line(2)), layouts.line(2))
        xy = layouts.spectral(graphs.grid(2, 3))
        gaps = [math.dist(xy[a], xy[b]) for a in range(6) for b in range(a + 1, 6)]
        assert min(gaps) == pytest.approx(s, abs=1e-12)
        twins = Graph.from_edges(8, [(j, j + 1) for j in range(5)] + [(5, 6), (5, 7)])  # 6 and 7 would coincide
        assert np.array_equal(layouts.spectral(twins), layouts.circle(8))

    def test_weight_text(self):
        """Weights with three significant digits, imaginary parts written with i."""
        assert [weight_text(w) for w in (1.0, -0.5, 0.135j, -0.2j, 1 + 0.1j, 0.25 - 2j)] == [
            "1", "-0.5", "i0.135", "-i0.2", "1+i0.1", "0.25-i2",
        ]  # fmt: skip


# ------------------------------------------------------------------------------- pattern view
class TestPattern:
    def test_inputs_outputs_and_measurements(self):
        """One node per pattern node with its own number, a square per input, a second ring per output, one
        line per measurement in time order (``p`` when every parameter is zero)."""
        p = Pattern([N(4, 1.0), N(7, 1.0), E(2, 4, 0.5), E(4, 7), M(2), M(4, 0.3, outcome(2))], inputs=[2])
        scene = viz.draw(p).scene
        assert sorted(t.text for t in scene.with_role("label")) == ["2", "4", "7"]
        assert [s.owner for s in scene.with_role("input")] == [2]
        assert [s.owner for s in scene.with_role("output")] == [7]
        assert all(isinstance(s, Rect) for s in scene.with_role("input"))
        settings = [t.text for t in scene.with_role("setting")]
        assert settings == ["M2: p", "M4: α=0.3, β=m2"]
        nodes = {s.owner: s for s in scene.with_role("node") if isinstance(s, Circle)}
        ring = scene.with_role("output")[0]
        assert isinstance(ring, Circle) and ring.r > nodes[7].r and (ring.cx, ring.cy) == (nodes[7].cx, nodes[7].cy)
        legend = [t for t in scene.with_role("setting") if isinstance(t, Text)]
        assert all(t.y > max(n.cy + n.r for n in nodes.values()) for t in legend)
        assert viz.draw(p).text().endswith("inputs: 2\noutputs: 7\nM2: p\nM4: α=0.3, β=m2\n")

    def test_layered_layout_reads_from_inputs_to_outputs(self):
        """A chain lies on one row; the CZ gadget is a square, inputs in column 0 and outputs in column 1."""
        s = layouts.SPACING
        chain = gadgets.chain(1.0, [(0.0, 0.0)] * 3)
        assert np.allclose(layouts.layered(chain.graph(), [0]), layouts.line(4), rtol=0, atol=1e-15)
        cz = gadgets.cz_gadget(1.0, 0.5)
        assert np.allclose(layouts.layered(cz.graph(), [0, 1]), [[0, 0], [0, s], [s, 0], [s, s]], rtol=0, atol=1e-15)
        unreached = Graph.from_edges(5, [(0, 1), (3, 4)])
        assert np.allclose(
            layouts.layered(unreached, [0]), [[0, 0], [s, 0], [0, s], [0, 2 * s], [s, 2 * s]], rtol=0, atol=1e-15
        )
        with pytest.raises(InputError, match="distinct nodes"):
            layouts.layered(unreached, [0, 0])
        with pytest.raises(InputError, match="distinct nodes"):
            layouts.layered(unreached, [5])

    def test_pattern_drawings_keep_the_other_drawings_unchanged(self):
        """The pattern rules enter the SVG style only for patterns; positions are given in node order."""
        wire = gadgets.wire(1.0)
        assert ".input{" in viz.draw(wire).svg() and ".input{" not in viz.draw(graphs.line(2)).svg()
        xy = [[0.0, 0.0], [0.0, 2.0]]
        nodes = sorted((s.owner, s.cx, s.cy) for s in viz.draw(wire, positions=xy).scene.with_role("node"))
        assert math.isclose(nodes[1][2] - nodes[0][2], 2.0) and math.isclose(nodes[1][1], nodes[0][1])
        with pytest.raises(InputError, match="style applies"):
            viz.draw(wire, style="optics")


def cz_flow():
    """The flow of the CZ-gadget graph: inputs 0, 1 wired by 1.3 to outputs 2, 3 joined by 0.7."""
    og = OpenGraph(Graph.from_edges(4, [(0, 2, 1.3), (1, 3, 1.3), (2, 3, 0.7)]), inputs=[0, 1], outputs=[2, 3])
    flow = find_cv_flow(og)
    assert flow is not None
    return flow


def pauli_flow():
    """The line 0-1-2-3 with 1 and 2 measured along ``X``, and node 4 in ``YZ``, joined to the output 3."""
    og = OpenGraph(Graph.from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 4)]), [0], [3])
    flow = find_qubit_flow(og, {1: "X", 2: "X", 4: "YZ"})
    assert flow is not None
    return flow


def hexagon_flow():
    """The depth-one flow of the hexagon of Booth and Markham's Prop. 26 (three corrections per node)."""
    flow = find_cv_flow(OpenGraph(graphs.ring(6), inputs=[], outputs=[1, 3, 5]))
    assert flow is not None
    return flow


class TestLogicalCircuit:
    def test_a_circuit_is_drawn_as_its_lowered_program(self):
        """A logical circuit gives the same drawing as its gate-by-gate program, on modes ``c0, c1``, in both styles;
        positions are refused."""
        c = Circuit(2, [ir.op("S", 0, r=0.4), ir.op("BS", (0, 1), theta=0.6), ir.op("CZ", (0, 1), g=0.5)])
        for style in viz.STYLES:
            assert viz.draw(c, style=style).svg() == viz.draw(c.to_program(), style=style).svg()
        assert viz.draw(c).text().splitlines()[0].startswith("c0 ")
        with pytest.raises(InputError, match="positions apply"):
            viz.draw(c, positions=[[0, 0], [1, 0]])
        q = QubitCircuit(2, [op("qH", 1), op("qCX", (1, 0)), op("qRZ", 0, theta=ir.Parameter("t") / 2)])
        assert viz.draw(q).svg() == viz.draw(q.to_program()).svg()
        assert viz.draw(q).text().splitlines() == ["c0 ─────CX ⊕──RZ(0.5*t)", "c1 ──H──CX ●───────────"]


class TestSteps:
    def test_one_frame_per_step_on_one_canvas(self):
        """A three-step chain: four frames of the same size; frame ``k`` shows the nodes left after ``k`` measurements,
        a ring on the node measured next (none on the last frame), and no caption: the captions are kept apart and the
        canvas is as wide as the graph."""
        pattern = gadgets.chain(1.0, [(0.1, 0.2), (0.0, 0.3), (0.2, -0.1)])
        view = viz.steps(pattern)
        assert len(view) == 4 and len({(s.width, s.height) for s in view.scenes}) == 1
        for k, scene in enumerate(view.scenes):
            labels = sorted(int(t.text) for t in scene.with_role("label"))
            assert labels == list(range(k, 4))
            rings = [s.owner for s in scene.with_role("measure")]
            assert rings == ([k] if k < 3 else [])
            assert not any(isinstance(s, Text) and s.role == "setting" for s in scene.shapes)
        assert view.captions == (
            "start; next: M0",
            "step 1: measured 0; next: M1",
            "step 2: measured 1; next: M2",
            "step 3: measured 2; outputs left",
        )
        widest = max(_extent(s)[2] for scene in view.scenes for s in scene.shapes)
        assert math.isclose(view.scenes[0].width, widest + MARGIN, abs_tol=1e-5)  # the graph sets the canvas

    def test_a_node_keeps_its_place(self):
        """The output node is drawn at the same point in every frame."""
        view = viz.steps(gadgets.cz_gadget(1.0, 0.5))
        nodes = [s for scene in view.scenes for s in scene.with_role("node") if isinstance(s, Circle)]
        places = {(s.cx, s.cy) for s in nodes if s.owner == 3}
        assert len(places) == 1
        given = viz.steps(gadgets.wire(1.0), positions=[[0.0, 0.0], [0.0, 2.0]])
        nodes = {s.owner: (s.cx, s.cy) for s in given.scenes[0].with_role("node") if isinstance(s, Circle)}
        assert math.isclose(nodes[1][1] - nodes[0][1], 2.0) and math.isclose(nodes[1][0], nodes[0][0])

    def test_html_page(self, tmp_path):
        """The page parses as XML (XHTML), holds one frame div per step with an SVG in it, the first shown and the
        others hidden; the same pattern gives the same text; the notebook fragment is the body of the page; it saves."""
        view = viz.steps(gadgets.chain(1.0, [(0.1, 0.2), (0.0, 0.3)]))
        root = ET.fromstring(view.html())
        ns = {"h": "http://www.w3.org/1999/xhtml", "s": "http://www.w3.org/2000/svg"}
        frames = root.findall(".//h:div[@class='qassian-frame']", ns)
        assert len(frames) == 3 and all(f.find("s:svg", ns) is not None for f in frames)
        assert [f.get("style") for f in frames] == ["display:block", "display:none", "display:none"]
        assert root.find(".//h:input[@class='qassian-slider']", ns).get("max") == "2"
        assert view.html() == viz.steps(gadgets.chain(1.0, [(0.1, 0.2), (0.0, 0.3)])).html()
        assert view._repr_html_() in view.html() and repr(view) == "Steps(3 frames)"
        assert view.save(tmp_path / "steps.html").read_text(encoding="utf-8") == view.html()


class TestFlow:
    def test_one_arrow_per_correction_from_its_node_to_its_target(self):
        """Each correction ``c_k`` of node ``j`` is one line, one arrowhead and one label, owned by ``j``; the line
        starts at the rim of ``j``, the arrowhead's tip ends before the ring of ``k``, and the label is ``c_k``."""
        flow = hexagon_flow()
        scene = viz.draw(flow).scene
        nodes = {s.owner: s for s in scene.with_role("node") if isinstance(s, Circle)}
        lines = [s for s in scene.with_role("correction") if isinstance(s, Line)]
        heads = [s for s in scene.with_role("correction") if isinstance(s, Polygon)]
        labels = [s for s in scene.with_role("correction") if isinstance(s, Text)]
        expected = [(j, k, c) for j, cj in flow.corrections.items() for k, c in cj.items()]
        assert len(lines) == len(heads) == len(labels) == len(expected) == 9
        for line, head, text, (j, k, c) in zip(lines, heads, labels, expected, strict=True):
            assert line.owner == head.owner == text.owner == j and text.text == weight_text(c)
            source, target = nodes[j], nodes[k]
            assert math.isclose(math.dist((line.x1, line.y1), (source.cx, source.cy)), source.r, abs_tol=1e-5)
            tip = math.dist(head.points[0], (target.cx, target.cy))
            assert target.r + 0.05 < tip < target.r + 0.2

    def test_layers_are_columns_and_edges_are_dashed(self):
        """The first measured layer is the leftmost column and the outputs the rightmost; every graph edge is
        dashed; inputs and outputs are marked as in a pattern."""
        flow = viz.draw(find_cv_flow(OpenGraph(graphs.line(4), [0], [3])))
        nodes = {s.owner: s.cx for s in flow.scene.with_role("node") if isinstance(s, Circle)}
        assert nodes[0] < nodes[1] < nodes[2] < nodes[3]
        assert all(isinstance(e, Line) and e.dashed for e in flow.scene.with_role("edge"))
        assert [s.owner for s in flow.scene.with_role("input")] == [0]
        assert [s.owner for s in flow.scene.with_role("output")] == [3]
        hexagon = viz.draw(hexagon_flow()).scene
        x = {s.owner: s.cx for s in hexagon.with_role("node") if isinstance(s, Circle)}
        assert x[0] == x[2] == x[4] < x[1] == x[3] == x[5]

    def test_positions_can_be_given(self):
        """Positions given in the order of the open graph's nodes replace the columns of the layers."""
        flow = cz_flow()
        xy = [[0.0, 0.0], [0.0, 2.0], [3.0, 0.0], [3.0, 2.0]]
        nodes = {s.owner: (s.cx, s.cy) for s in viz.draw(flow, positions=xy).scene.with_role("node")}
        assert math.isclose(nodes[1][1] - nodes[0][1], 2.0) and math.isclose(nodes[2][0] - nodes[0][0], 3.0)

    def test_text_lists_the_corrections(self):
        """The text rendering ends with the corrections ``j → k: c``."""
        assert viz.draw(cz_flow()).text().endswith("outputs: 2, 3\ncorrections: 0 → 2: 0.769, 1 → 3: 0.769\n")

    def test_flow_rules_are_written_only_into_flow_drawings(self):
        """The correction style enters the SVG only for flows; ``columns`` refuses groups that miss a node."""
        assert ".correction{" in viz.draw(cz_flow()).svg()
        assert ".correction{" not in viz.draw(gadgets.cz_gadget(2.0, 0.7)).svg()
        with pytest.raises(InputError, match="once each"):
            layouts.columns([[0, 1]], [0, 1, 2])
        with pytest.raises(InputError, match="style applies"):
            viz.draw(cz_flow(), style="optics")

    def test_a_qubit_flow_is_drawn_by_layers_with_unlabelled_arrows(self):
        """One arrow from ``u`` to each node of ``p(u)`` other than ``u``, without label, that touches no node on its
        way; the nodes of each plane or axis and those in their own correction set on lines below the graph; the
        same list in the text rendering."""
        flow = pauli_flow()
        assert flow.corrections == {0: {1, 3}, 1: {2}, 2: {3}, 4: {4}}
        scene = viz.draw(flow).scene
        arrows = [s for s in scene.with_role("correction") if isinstance(s, Line)]
        assert [s.owner for s in arrows] == [0, 0, 1, 2]
        assert not [s for s in scene.with_role("correction") if isinstance(s, Text)]
        for s in arrows:
            start, along = np.array([s.x1, s.y1]), np.array([s.x2 - s.x1, s.y2 - s.y1])
            for c in scene.with_role("node"):
                if isinstance(c, Circle) and c.owner != s.owner:
                    t = np.clip((np.array([c.cx, c.cy]) - start) @ along / (along @ along), 0, 1)
                    assert math.dist(start + t * along, (c.cx, c.cy)) > c.r
        nodes = {s.owner: s.cx for s in scene.with_role("node") if isinstance(s, Circle)}
        layer = {n: k for k, nodes_ in enumerate(flow.layers) for n in nodes_}
        assert all((nodes[a] < nodes[b]) == (layer[a] > layer[b]) for a in nodes for b in nodes)
        assert (
            viz.draw(flow)
            .text()
            .endswith(
                "inputs: 0\noutputs: 3\nXY: 0\nYZ: 4\nX: 1, 2\nin their own set: 4\n"
                "corrections: 0 → 1, 0 → 3, 1 → 2, 2 → 3\n"
            )
        )


# ------------------------------------------------------------------------------- renderers
CASES = {
    "teleportation_gates": lambda: viz.draw(teleportation()),
    "teleportation_optics": lambda: viz.draw(teleportation(), style="optics"),
    "cluster_2x3": lambda: viz.draw(graph_states.canonical_graph(graphs.grid(2, 3), 1.0), positions=layouts.grid(2, 3)),
    "cz_gadget": lambda: viz.draw(gadgets.cz_gadget(2.0, 0.7)),
    "cz_flow": lambda: viz.draw(cz_flow()),
    "pauli_flow": lambda: viz.draw(pauli_flow()),
}


def check_reference(name: str, text: str) -> None:
    path = REFERENCE / name
    if os.environ.get("QASSIAN_UPDATE_REFERENCES"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == text, f"{name} differs from its reference file"


class TestRenderers:
    @pytest.mark.parametrize("case", CASES)
    def test_reference_files(self, case):
        """SVG, TikZ and text output equal the committed reference files byte for byte."""
        d = CASES[case]()
        check_reference(f"{case}.svg", d.svg())
        check_reference(f"{case}.tex", d.tikz())
        check_reference(f"{case}.txt", d.text())

    @pytest.mark.parametrize("case", CASES)
    def test_guide_images_are_the_reference_files(self, case):
        """The pictures of the guide page are copies of the reference files, so they cannot go stale."""
        guide = Path(__file__).parents[1] / "docs" / "guide" / "images" / f"{case}.svg"
        assert guide.read_bytes() == (REFERENCE / f"{case}.svg").read_bytes()

    @pytest.mark.parametrize("case", CASES)
    def test_svg_is_valid_and_complete(self, case):
        """The SVG parses as XML, has the scene's size, and one element per shape (two for a double line)."""
        d = CASES[case]()
        root = ET.fromstring(d.svg())
        ns = "{http://www.w3.org/2000/svg}"
        assert (
            root.tag == f"{ns}svg" and root.get("viewBox") == f"0 0 {d.scene.width * 48:.2f} {d.scene.height * 48:.2f}"
        )
        expected = sum(2 if isinstance(s, Line) and s.double else 1 for s in d.scene.shapes)
        assert len([e for e in root if e.tag != f"{ns}style"]) == expected
        assert d._repr_svg_() == d.svg()
        assert repr(d).startswith("Drawing(") and f"{len(d.scene.shapes)} shapes" in repr(d)

    def test_tikz_text_and_compilation(self, tmp_path):
        """Labels are escaped for pdfLaTeX; the pictures compile in a minimal document."""
        assert latex_text("|0.5+0.2i⟩") == "$|$0.5+0.2i$\\rangle$"
        assert latex_text("x_LO 50% & #1") == "x\\_LO 50\\% \\& \\#1"
        assert latex_text("M1: α=0.3, β=m0, γ=1") == "M1: $\\alpha$=0.3, $\\beta$=m0, $\\gamma$=1"
        assert latex_text("θ→φ") == "$\\theta\\to\\varphi$"
        if shutil.which("pdflatex") is None:
            pytest.skip("pdflatex not installed")
        body = "\n".join([*(CASES[c]().tikz() for c in CASES), viz.draw(PROGRAMS["every_operation"]).tikz()])
        doc = (
            "\\documentclass{article}\n\\usepackage[utf8]{inputenc}\n\\usepackage{tikz}\n\\begin{document}\n"
            + body
            + "\\end{document}\n"
        )
        (tmp_path / "doc.tex").write_text(doc, encoding="utf-8")
        done = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "doc.tex"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stdout[-2000:]

    def test_matplotlib_draws_one_artist_per_shape(self, tmp_path):
        """The matplotlib axes holds one patch per box, circle and polygon, one line per line (two for a double
        line) and one text per label, on a new axes or on the axes given; the drawing saves as PNG and PDF."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        d = viz.draw(PROGRAMS["every_operation"], style="optics")
        ax = d.matplotlib()
        shapes = d.scene.shapes
        assert len(ax.patches) == sum(isinstance(s, (Rect, Circle, Polygon)) for s in shapes)
        assert len(ax.lines) == sum((2 if s.double else 1) for s in shapes if isinstance(s, Line))
        assert len(ax.texts) == sum(isinstance(s, Text) for s in shapes)
        plt.close(ax.figure)
        _, given = plt.subplots()
        assert d.matplotlib(given) is given and len(given.texts) == sum(isinstance(s, Text) for s in shapes)
        plt.close(given.figure)
        for suffix in (".png", ".pdf", ".svg", ".tex", ".txt"):
            assert d.save(tmp_path / f"drawing{suffix}").stat().st_size > 0
        assert (tmp_path / "drawing.svg").read_text(encoding="utf-8") == d.svg()

    def test_importing_viz_does_not_import_matplotlib(self):
        """matplotlib is an optional extra: importing qassian.viz and drawing to SVG leaves it unimported."""
        code = (
            "import sys; from qassian import ir, viz; viz.draw(ir.Program(1) >> ir.op('S', 0, r=0.1)).svg(); "
            "print('matplotlib' in sys.modules)"
        )
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
        assert out == "False"

    @pytest.mark.parametrize(
        ("call", "message"),
        [
            (lambda: viz.draw(teleportation(), style="sketch"), "style"),
            (lambda: viz.draw(teleportation(), positions=[[0, 0]]), "positions"),
            (lambda: viz.draw(graphs.line(2), style="optics"), "style"),
            (lambda: viz.draw("graph"), "cannot draw"),
            (lambda: viz.draw(teleportation()).save("drawing.jpg"), "cannot save"),
        ],
    )
    def test_invalid(self, call, message):
        """An unknown style, an option that does not apply, an object that cannot be drawn and an unknown file
        suffix raise InputError naming the problem."""
        with pytest.raises(InputError, match=message):
            call()

    def test_positions_of_the_wrong_shape(self):
        """Positions that are not N x 2, or not finite, raise ShapeError."""
        for xy in (np.zeros((2, 2)), [[0, 0], [1, 0], [2, math.nan]]):
            with pytest.raises(ShapeError, match="positions"):
                viz.draw(graphs.line(3), positions=xy)
