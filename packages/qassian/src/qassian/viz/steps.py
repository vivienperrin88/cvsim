"""The step-by-step view of a pattern: one frame per measurement, in one self-contained HTML page (roadmap S18).

Each frame is the graph view of the Gaussian graph of the nodes not yet measured
(:func:`qassian.mbqc.stepping.measurement_steps`), drawn as SVG on a common canvas that fits the
graph; the caption of the frame shown is written once, next to the controls. The page holds
every frame and a few lines of plain JavaScript (previous, next, a slider); it needs nothing from the
network, works in a notebook (``_repr_html_``) and in a browser, and is the same text for the same
pattern (the identifier of the page is a hash of its frames).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy.typing as npt

from ..gaussian import GaussianState
from ..mbqc import Pattern
from ..mbqc.stepping import Step, measurement_steps
from .graph import steps_scenes
from .scene import Scene
from .svg import to_svg

__all__ = ["Steps", "steps"]

_SCRIPT = """(function () {
  var root = document.getElementById("ID");
  var frames = root.querySelectorAll(".qassian-frame");
  var slider = root.querySelector(".qassian-slider");
  var caption = root.querySelector(".qassian-caption");
  var shown = 0;
  function show(k) {
    shown = Math.max(0, Math.min(frames.length - 1, k));
    for (var j = 0; j !== frames.length; j++) {
      frames[j].style.display = j === shown ? "block" : "none";
    }
    slider.value = shown;
    caption.textContent = frames[shown].getAttribute("data-caption");
  }
  root.querySelector(".qassian-prev").onclick = function () { show(shown - 1); };
  root.querySelector(".qassian-next").onclick = function () { show(shown + 1); };
  slider.oninput = function () { show(Number(slider.value)); };
  show(0);
})();"""


class Steps:
    """The frames of a pattern measured step by step, and their HTML page.

    Parameters
    ----------
    scenes
        One scene per step, on one canvas.
    captions
        One caption per step.
    """

    __slots__ = ("captions", "scenes")

    def __init__(self, scenes: list[Scene], captions: list[str]):
        self.scenes = tuple(scenes)
        self.captions = tuple(captions)

    def __len__(self) -> int:
        return len(self.scenes)

    def fragment(self) -> str:
        """The view as an HTML fragment: the frames, the controls and the script (what a notebook shows)."""
        svgs = [to_svg(s) for s in self.scenes]
        ident = "qassian-steps-" + hashlib.sha1("".join(svgs).encode("utf-8")).hexdigest()[:12]
        lines = [f'<div id="{ident}" class="qassian-steps">']
        for k, (svg, caption) in enumerate(zip(svgs, self.captions, strict=True)):
            style = "block" if k == 0 else "none"
            lines.append(f'<div class="qassian-frame" data-caption="{caption}" style="display:{style}">')
            lines.append(svg.rstrip("\n"))
            lines.append("</div>")
        last = len(svgs) - 1
        lines.append(
            '<div class="qassian-controls"><button class="qassian-prev" type="button">previous</button> '
            f'<input class="qassian-slider" type="range" min="0" max="{last}" value="0"/> '
            '<button class="qassian-next" type="button">next</button> '
            f'<span class="qassian-caption">{self.captions[0]}</span></div>'
        )
        lines.append(f"<script>\n{_SCRIPT.replace('ID', ident)}\n</script>")
        lines.append("</div>")
        return "\n".join(lines) + "\n"

    def html(self) -> str:
        """The view as a standalone HTML page (well-formed XML, so that tests can parse it)."""
        return (
            '<!DOCTYPE html>\n<html xmlns="http://www.w3.org/1999/xhtml">\n<head><meta charset="utf-8"/>'
            "<title>qassian: a pattern step by step</title></head>\n<body>\n" + self.fragment() + "</body>\n</html>\n"
        )

    def save(self, path: str | Path) -> Path:
        """Write the page to ``path`` (UTF-8).

        Parameters
        ----------
        path
            Destination file, usually ``.html``.
        """
        target = Path(path)
        target.write_text(self.html(), encoding="utf-8")
        return target

    def _repr_html_(self) -> str:
        return self.fragment()

    def __repr__(self) -> str:
        return f"Steps({len(self.scenes)} frames)"


def steps(pattern: Pattern, inputs: GaussianState | None = None, positions: npt.ArrayLike | None = None) -> Steps:
    """The step-by-step view of ``pattern``: its graph at the start and after each measurement.

    Parameters
    ----------
    pattern
        A pattern whose measurements have numeric ``β`` and ``γ = 0``.
    inputs
        Pure Gaussian state of the input nodes (vacuum by default).
    positions
        ``N x 2`` positions of ``pattern.nodes``; the layered layout from the inputs by default.

    Raises
    ------
    InputError
        As :func:`qassian.mbqc.stepping.measurement_steps`.
    """
    std = pattern.standardize()
    stepped = measurement_steps(std, inputs)
    following = [s.measured for s in stepped[1:]] + [None]
    captions = [_caption(k, step, nxt) for k, (step, nxt) in enumerate(zip(stepped, following, strict=True))]
    return Steps(steps_scenes(std, stepped, positions), captions)


def _caption(k: int, step: Step, nxt: int | None) -> str:
    """``start`` or ``step k: measured j``, then the node measured next or ``outputs left``."""
    done = "start" if step.measured is None else f"step {k}: measured {step.measured}"
    after = f"; next: M{nxt}" if nxt is not None else "; outputs left"
    return done + after
