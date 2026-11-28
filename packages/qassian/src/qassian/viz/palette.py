"""The colours of drawings: one table for every renderer (CONVENTIONS.md, "Drawings").

They are the guide book's: blue for quantum operations and graphs, orange for classical lines,
self-loops and the correction arrows of a flow, aqua for measurements, grey for channels and wires,
each with a pale fill.
"""

from __future__ import annotations

__all__ = ["INK", "SHAPES", "TEXT"]

INK = "#0b0b0b"
WIRE = "#6b6a64"
BLUE, BLUE_FILL = "#2a78d6", "#eaf2fc"
ORANGE = "#eb6834"
AQUA, AQUA_FILL = "#1baf7a", "#e6f6ef"
GREY, GREY_FILL = "#898781", "#f4f3ef"

#: (stroke colour, fill colour or None) per role of a shape.
SHAPES: dict[str, tuple[str, str | None]] = {
    "wire": (WIRE, None),
    "classical": (ORANGE, None),
    "prepare": (BLUE, BLUE_FILL),
    "gate": (BLUE, BLUE_FILL),
    "channel": (GREY, GREY_FILL),
    "measure": (AQUA, AQUA_FILL),
    "node": (BLUE, BLUE_FILL),
    "edge": (BLUE, None),
    "loop": (ORANGE, None),
    "input": (BLUE, None),
    "output": (BLUE, None),
    "correction": (ORANGE, ORANGE),
}

#: Colour of text per role; text of any other role is ``INK``.
TEXT: dict[str, str] = {
    "mode": WIRE,
    "weight": BLUE,
    "loop": ORANGE,
    "classical": ORANGE,
    "setting": AQUA,
    "correction": ORANGE,
}
