"""Drawings of programs and graphs (layer 4, imported by no other subpackage; decision D19).

``draw(obj)`` turns an object into a :class:`Drawing`: a :class:`~qassian.viz.scene.Scene` of plain
shapes and the renderers that turn it into SVG (shown inline by Jupyter), TikZ, text or a matplotlib
figure. Two views exist (V1):

* an ``ir.Program`` is drawn as a circuit, with ``style="gates"`` (default: labelled boxes) or
  ``style="optics"`` (the optical-table look: couplers, mirrors, detectors);
* an ``mbqc.Graph``, or an adjacency matrix, is drawn as a graph; a complex graph ``Z`` shows its
  self-loops. Node positions come from :mod:`qassian.viz.layouts` or are given;
* an ``mbqc.Pattern`` is drawn as the graph of its ``E`` commands, with its inputs, outputs and
  measurements (S15);
* an ``mbqc.CVFlow`` is drawn as its open graph by layers, with the correction arrows (S16),
  and so is an ``mbqc.QubitFlow`` (Q3);
* an ``mbqc.Circuit`` (S17) or ``mbqc.QubitCircuit`` (Q5) is drawn as the circuit of its gate-by-gate lowering, on
  wires ``c0, c1, …``.

``steps(pattern)`` gives the step-by-step view of a pattern: the Gaussian graph of the nodes left after
each measurement, one frame each, in a self-contained HTML page (S18).

Nothing is drawn unless ``draw`` is called: programs and graphs do not depend on this package.

Example
-------
>>> from qassian import ir, viz
>>> p = ir.Program(["a", "b"]) >> ir.op("S", 0, r=0.5) >> ir.op("CZ", (0, 1), g=1.0) >> ir.op("Homodyne", 0, label="m")
>>> print(viz.draw(p).text(), end="")
a ──S(0.5)──CZ(1)──x → m
b ──────────CZ(1)───────
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ..errors import InputError
from ..ir import Program
from ..mbqc import CVFlow, Graph, Pattern, QubitFlow
from ..mbqc.circuits import GateSequence
from . import layouts
from .circuit import STYLES, circuit_scene
from .graph import flow_scene, graph_scene, pattern_scene
from .mpl import to_matplotlib
from .scene import Scene
from .steps import Steps, steps
from .svg import to_svg
from .text import to_text
from .tikz import to_tikz

__all__ = ["STYLES", "Drawing", "Scene", "Steps", "draw", "layouts", "steps"]


class Drawing:
    """A drawing: its scene and its renderings.

    Parameters
    ----------
    scene
        The shapes to render.
    """

    __slots__ = ("scene",)

    def __init__(self, scene: Scene):
        self.scene = scene

    def svg(self) -> str:
        """The SVG document."""
        return to_svg(self.scene)

    def tikz(self) -> str:
        """The ``tikzpicture`` environment, for LaTeX."""
        return to_tikz(self.scene)

    def text(self) -> str:
        """The plain-text rendering."""
        return to_text(self.scene)

    def matplotlib(self, ax: Any = None) -> Any:
        """Draw on a matplotlib axes (a new figure by default) and return it; needs the extra ``plot``."""
        return to_matplotlib(self.scene, ax)

    def save(self, path: str | Path) -> Path:
        """Write the drawing to ``path``; the suffix chooses the format.

        ``.svg``, ``.tex`` (TikZ) and ``.txt`` need nothing else; ``.pdf`` and ``.png`` go through
        matplotlib.

        Parameters
        ----------
        path
            Destination file.

        Raises
        ------
        InputError
            The suffix is not one of the five.
        """
        target = Path(path)
        writers = {".svg": self.svg, ".tex": self.tikz, ".txt": self.text}
        suffix = target.suffix.lower()
        if suffix in writers:
            target.write_text(writers[suffix](), encoding="utf-8")
        elif suffix in (".pdf", ".png"):
            ax = self.matplotlib()
            ax.figure.savefig(target, bbox_inches="tight")
            import matplotlib.pyplot as plt

            plt.close(ax.figure)
        else:
            raise InputError(
                f"cannot save a drawing as {suffix or 'a file without suffix'}: use .svg, .tex, .txt, .pdf or .png"
            )
        return target

    def _repr_svg_(self) -> str:
        return self.svg()

    def __repr__(self) -> str:
        return f"Drawing({self.scene.width:g} x {self.scene.height:g} units, {len(self.scene.shapes)} shapes)"


def draw(
    obj: Program | GateSequence | Pattern | CVFlow | QubitFlow | Graph | npt.ArrayLike,
    *,
    style: str = "gates",
    positions: npt.ArrayLike | None = None,
) -> Drawing:
    """Draw a program or a logical circuit as a circuit, a graph, a pattern or a flow as nodes and edges.

    Parameters
    ----------
    obj
        An ``ir.Program``, an ``mbqc.Circuit`` or ``mbqc.QubitCircuit``, an ``mbqc.Pattern``, an ``mbqc.CVFlow``,
        an ``mbqc.QubitFlow``, an ``mbqc.Graph`` or an adjacency matrix.
    style
        For a program or a circuit: ``"gates"`` or ``"optics"``.
    positions
        For a graph, a pattern or a flow: ``N x 2`` node positions in units (``y`` down), in the
        order of the nodes (``Pattern.nodes``, ``open_graph.nodes`` of a flow); by default the spectral
        layout of a graph, the columns by distance from the inputs of a pattern, the layers of a flow.

    Raises
    ------
    InputError
        ``obj`` cannot be drawn, or an option does not apply to it.
    """
    if isinstance(obj, GateSequence):
        obj = obj.to_program()
    if isinstance(obj, Program):
        if positions is not None:
            raise InputError("positions apply to graphs, not to programs or circuits")
        return Drawing(circuit_scene(obj, style))
    if style != "gates":
        raise InputError("style applies to programs, not to graphs, patterns or flows")
    if isinstance(obj, Pattern):
        return Drawing(pattern_scene(obj, positions))
    if isinstance(obj, (CVFlow, QubitFlow)):
        return Drawing(flow_scene(obj, positions))
    if isinstance(obj, (Graph, np.ndarray, list, tuple)):
        return Drawing(graph_scene(obj, positions))
    raise InputError(
        f"cannot draw a {type(obj).__name__}: give an ir.Program, an mbqc.Circuit or QubitCircuit, an mbqc.Pattern,"
        " an mbqc.CVFlow, an mbqc.QubitFlow, an mbqc.Graph or an adjacency matrix"
    )
