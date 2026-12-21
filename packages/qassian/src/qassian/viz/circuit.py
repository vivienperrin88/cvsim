"""The circuit view: an ``ir.Program`` as wires, boxes and feed-forward lines (decision D19).

**Layout.** One horizontal wire per mode, top to bottom in register order, named at the left.
Operations are placed in columns as early as their modes allow (each mode keeps its order; an
operation spanning modes ``a`` and ``b`` also blocks the wires between them). A measurement ends
its wire; a later preparation starts it again. An operation whose parameter depends on an earlier
outcome is placed after that measurement, and a double line runs from the measurement along its
(ended) wire, then vertically to the operation; the columns it crosses are kept free.

Numbers, including the coefficients of expressions, have three significant digits.

**Styles.** ``"gates"`` (default): a box per operation labelled with its name and parameters, CZ
and CX as dots joined by a line, channels dashed. ``"optics"``: the optical-table look of photonic
libraries (Perceval's physical skin, read 2026-11-20): a beam splitter as crossing paths, a phase
shift as a small circle, loss as a mirror leaking light, detectors as D shapes; CX keeps its dot and
ring, which tell the control from the target; the other operations keep their box.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..errors import InputError
from ..ir import SPECS, Free, Op, Poly, Program
from .scene import Circle, Line, Polygon, Rect, Scene, Shape, Text

__all__ = ["STYLES", "circuit_scene", "label", "value_text"]

STYLES = ("gates", "optics")

ROW = 1.0  # distance between wires
TOP = 0.9  # room above the first wire for labels
LEFT_PAD = 0.3  # margin left of the mode names
CHAR = 0.17  # width allowed per character of a label, in units (12 px text at 48 px per unit, with margin)
BOX_H = 0.56  # height of a single-mode box
MIN_COL = 0.9  # narrowest column

_SHORT = {
    "Vacuum": "|0⟩",
    "Squeezed": "sq",
    "Thermal": "th",
    "Fock": "|n⟩",
    "Interferometer": "U",
    "Symplectic": "S",
    "AdditiveNoise": "noise",
    "PhaseNoise": "phase noise",
    "Amplifier": "amp",
    "Heterodyne": "het",
    "Threshold": "click",
    "PNR": "n",
    "HomodyneLO": "x_LO",
}


def value_text(v: Any) -> str:
    """A parameter as drawn: three significant digits, an expression or a free parameter as written.

    Parameters
    ----------
    v
        A number, an ``ir.Poly``, an ``ir.Parameter`` or ``ir.Affine``, or a string (a measurement plane).
    """
    if isinstance(v, Poly):  # coefficients with three significant digits, like every other number
        return str(Poly({mono: float(f"{c:.3g}") for mono, c in v.terms}))
    if isinstance(v, Free):
        return format(v, ".3g")
    if isinstance(v, str):  # a qubit measurement's plane
        return v
    if isinstance(v, (complex, np.complexfloating)) and v.imag != 0:
        return f"{v.real:.3g}{v.imag:+.3g}i"
    return f"{float(np.real(v)):.3g}"


def label(o: Op) -> str:
    """The text of an operation: its short name and the parameters that differ from their defaults.

    A qubit operation is named without its ``q`` (``qRX`` is ``RX``), a Pauli with its power (``X^(s1 + s3)``).
    Matrices and mode functions are not
    printed; ``Fock`` shows its photon number, a homodyne its
    quadrature (``x``, ``p`` or ``x(φ)``).

    Parameters
    ----------
    o
        Any operation; expressions of outcomes and free parameters are printed as they are written.
    """
    spec = SPECS[o.name]
    if o.name == "Fock":
        return f"|{o.params['n']}⟩"
    if o.name == "Coherent":
        return f"|{value_text(o.params['alpha'])}⟩"
    if o.name == "Homodyne":
        phi = o.params["phi"]
        if not isinstance(phi, (Poly, Free)) and float(phi) == 0.0:
            return "x"
        if not isinstance(phi, (Poly, Free)) and math.isclose(float(phi), math.pi / 2, abs_tol=1e-12):
            return "p"
        return f"x({value_text(phi)})"
    if o.name in ("qX", "qY", "qZ"):  # a Pauli to a power, the correction X^s or Z^t
        power = o.params["power"]
        if isinstance(power, (Poly, Free)) or power != 1:
            text = value_text(power)
            return f"{o.name[1]}^{text}" if text.isdigit() or text.isidentifier() else f"{o.name[1]}^({text})"
        return o.name[1]
    shown = []
    for name, v in o.params.items():
        if isinstance(v, np.ndarray) or v is None or name in ("outcome", "efficiency", "electronic"):
            continue
        if name in spec.defaults and not isinstance(v, (Poly, Free)) and v == spec.defaults[name]:
            continue
        shown.append(value_text(v))
    short = _SHORT.get(o.name, o.name[1:] if spec.register == "qubit" else o.name)  # qubit names lose their "q"
    return f"{short}({', '.join(shown)})" if shown else short


def _source_rows(program: Program) -> dict[str, tuple[int, int]]:
    """``label -> (index of the measurement, its first mode)``."""
    return {o.label: (k, min(o.modes)) for k, o in enumerate(program.ops) if o.label}


def _columns(program: Program) -> list[int]:
    """Column of each operation; it blocks the rows it spans, widened to the rows of its feed-forward sources."""
    sources = _source_rows(program)
    free = [0] * program.num_modes
    columns: list[int] = []
    for o in program.ops:
        rows = set(o.modes)
        after = 0
        for ref in o.references:
            k, row = sources[ref.label]
            rows.add(row)
            after = max(after, columns[k] + 1)
        span = set(range(min(rows), max(rows) + 1))
        col = max([after, *(free[r] for r in span)])
        for r in span:
            free[r] = col + 1
        columns.append(col)
    return columns


def _d_shape(x: float, y: float, w: float, h: float) -> tuple[tuple[float, float], ...]:
    """A detector: flat on the left, a half-disc on the right (a polygon of 13 points)."""
    left = x - w / 2
    radius = h / 2
    centre = left + max(w - radius, w / 2)
    arc = [(centre + radius * math.sin(t), y - radius * math.cos(t)) for t in np.linspace(0.0, math.pi, 11)]
    return ((left, y - radius), *((round(a, 6), round(b, 6)) for a, b in arc), (left, y + radius))


def circuit_scene(program: Program, style: str = "gates") -> Scene:
    """The scene of ``program`` drawn as a circuit.

    Parameters
    ----------
    program
        Any program, bound or with free parameters (shown by name).
    style
        ``"gates"`` or ``"optics"``.

    Raises
    ------
    InputError
        ``style`` is unknown.
    """
    if style not in STYLES:
        raise InputError(f"style must be one of {STYLES}, got {style!r}")
    ops = program.ops
    columns = _columns(program)
    labels = [label(o) for o in ops]
    n_cols = max(columns, default=-1) + 1
    widths = [MIN_COL] * n_cols
    for col, text in zip(columns, labels, strict=True):
        widths[col] = max(widths[col], CHAR * len(text) + 0.35)
    left = LEFT_PAD + CHAR * max(len(m.name) for m in program.modes) + 0.3
    starts = np.concatenate([[left], left + np.cumsum(widths)])
    width = float(starts[-1]) + 0.4
    height = TOP + program.num_modes * ROW

    def x_of(col: int) -> float:
        return float(starts[col] + widths[col] / 2)

    def y_of(row: int) -> float:
        return TOP + row * ROW

    shapes: list[Shape] = []
    # wires: from the left (vacuum) or from a preparation, until a measurement
    live_from: list[float | None] = [left] * program.num_modes
    touched = [False] * program.num_modes
    for o, col in zip(ops, columns, strict=True):
        if o.kind == "prepare":
            for r in o.modes:
                start = live_from[r]
                if start is not None and touched[r]:  # the state it replaces was used: draw it up to here
                    shapes.append(Line(start, y_of(r), x_of(col), y_of(r), "wire"))
                live_from[r] = x_of(col)
        elif o.kind == "measure":  # a program never measures a mode twice without preparing it again
            for r in o.modes:
                start = live_from[r]
                assert start is not None
                shapes.append(Line(start, y_of(r), x_of(col), y_of(r), "wire"))
                live_from[r] = None
        for r in o.modes:
            touched[r] = True
    for r, start in enumerate(live_from):
        if start is not None:
            shapes.append(Line(start, y_of(r), width - 0.2, y_of(r), "wire"))
    for r, mode in enumerate(program.modes):
        shapes.append(Text(left - 0.15, y_of(r), mode.name, "mode", anchor="end"))

    # feed-forward: along the ended wire of the measurement, then down or up to the operation
    sources = _source_rows(program)
    for k, o in enumerate(ops):
        for name in sorted({ref.label for ref in o.references}):
            s, row = sources[name]
            x0 = x_of(columns[s]) + widths[columns[s]] / 2 - 0.2
            x1, y0 = x_of(columns[k]), y_of(row)
            rows = sorted(o.modes)
            y1 = y_of(rows[0]) - BOX_H / 2 if y_of(rows[0]) > y0 else y_of(rows[-1]) + BOX_H / 2
            shapes.append(Line(x0, y0, x1, y0, "classical", owner=k, double=True))
            shapes.append(Line(x1, y0, x1, y1, "classical", owner=k, double=True))  # y1 is a box edge, never y0

    for k, (o, col, text) in enumerate(zip(ops, columns, labels, strict=True)):
        shapes.extend(_operation(k, o, x_of(col), widths[col], [y_of(r) for r in sorted(o.modes)], text, style))
    return Scene(round(width, 6), round(height, 6), tuple(shapes))


def _operation(k: int, o: Op, x: float, w: float, ys: list[float], text: str, style: str) -> list[Shape]:
    """The shapes of operation ``k`` at column centre ``x`` on the wires at heights ``ys``."""
    box_w = w - 0.2
    top, bottom = ys[0] - BOX_H / 2, ys[-1] + BOX_H / 2
    role = "gate" if o.kind == "gate" else o.kind
    label_above = Text(x, top - 0.12, text, "label", owner=k)
    if o.name in ("CX", "qCX", "qCCX"):  # in both styles: a box would not say which mode is the target
        height = dict(zip(sorted(o.modes), ys, strict=True))
        *controls, target = (height[m] for m in o.modes)
        dots = [Circle(x, y, 0.08, "gate", owner=k, filled=True) for y in controls]
        ring = Circle(x, target, 0.16, "gate", owner=k)
        return [Line(x, ys[0], x, ys[-1], "gate", owner=k), *dots, ring, label_above]
    if o.name in ("CZ", "qCZ") and style == "gates":
        dots = [Circle(x, y, 0.08, "gate", owner=k, filled=True) for y in ys]
        return [Line(x, ys[0], x, ys[-1], "gate", owner=k), *dots, label_above]
    if style == "optics":
        if o.name == "BS":
            a, b = ys
            return [
                Line(x - box_w / 2, a, x + box_w / 2, b, "gate", owner=k),
                Line(x - box_w / 2, b, x + box_w / 2, a, "gate", owner=k),
                label_above,
            ]
        if o.name == "R":
            return [Circle(x, ys[0], 0.16, "gate", owner=k), label_above]
        if o.name == "Loss":
            y = ys[0]
            return [
                Line(x - 0.2, y + 0.25, x + 0.2, y - 0.25, "channel", owner=k),
                Line(x, y, x + 0.2, y + 0.3, "channel", owner=k, dashed=True),
                label_above,
            ]
    shapes: list[Shape]
    if style == "optics" and o.kind == "measure":
        shapes = [Polygon(_d_shape(x, (top + bottom) / 2, box_w, bottom - top), "measure", owner=k)]
    else:
        shapes = [Rect(x - box_w / 2, top, box_w, bottom - top, role, owner=k, dashed=o.kind == "channel")]
    if len(ys) > 1 and (ys[-1] - ys[0]) > ROW * (len(ys) - 1) + 1e-9:  # non-adjacent modes: mark the ports
        shapes.extend(Circle(x - box_w / 2, y, 0.06, role, owner=k, filled=True) for y in ys)
    shapes.append(Text(x, (top + bottom) / 2, text, "label", owner=k))
    if o.label:  # on the classical line that leaves the measurement
        shapes.append(Text(x + box_w / 2 + 0.06, ys[0] - 0.2, o.label, "classical", owner=k, anchor="start"))
    return shapes
