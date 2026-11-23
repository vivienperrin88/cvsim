"""The scene: a drawing as plain data, before any renderer (decision D19).

A scene is a list of shapes in abstract units (one unit is one column of a circuit or one unit of
a graph layout), with ``y`` pointing down. Every shape carries a ``role``, which renderers map to a
style (CONVENTIONS.md, "Drawings"), and the index of what it draws (``owner``: the operation of a
program or the node of a graph), so that tests can read a drawing by structure: each operation drawn
once, each feed-forward line from its measurement to its target, each label inside the picture.

Roles
-----
``wire`` (a mode), ``classical`` (a feed-forward line, drawn double), ``prepare``, ``gate``,
``channel`` (dashed), ``measure``, ``mode`` (the name of a mode), ``label`` (text inside a shape),
``node``, ``edge``, ``loop`` (a self-loop of a graph), ``weight`` (an edge or loop weight).
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["Circle", "Line", "Polygon", "Rect", "Scene", "Shape", "Text"]


@dataclass(frozen=True)
class Line:
    """A straight segment from ``(x1, y1)`` to ``(x2, y2)``; ``double`` for a classical line."""

    x1: float
    y1: float
    x2: float
    y2: float
    role: str
    owner: int | None = None
    double: bool = False
    dashed: bool = False


@dataclass(frozen=True)
class Rect:
    """A box with its top-left corner at ``(x, y)``."""

    x: float
    y: float
    width: float
    height: float
    role: str
    owner: int | None = None
    dashed: bool = False


@dataclass(frozen=True)
class Circle:
    """A circle centred at ``(cx, cy)``; ``filled`` for a control dot or a node."""

    cx: float
    cy: float
    r: float
    role: str
    owner: int | None = None
    filled: bool = False


@dataclass(frozen=True)
class Polygon:
    """A closed polygon through ``points`` (a detector's D shape, a mirror)."""

    points: tuple[tuple[float, float], ...]
    role: str
    owner: int | None = None


@dataclass(frozen=True)
class Text:
    """Text centred at ``(x, y)`` (``anchor`` ``"middle"``, or ``"start"``/``"end"`` for left/right alignment)."""

    x: float
    y: float
    text: str
    role: str
    owner: int | None = None
    anchor: str = "middle"


Shape = Line | Rect | Circle | Polygon | Text


@dataclass(frozen=True)
class Scene:
    """Shapes on a canvas of ``width`` x ``height`` units, drawn in order (later shapes on top)."""

    width: float
    height: float
    shapes: tuple[Shape, ...] = field(default_factory=tuple)

    def owned_by(self, owner: int) -> tuple[Shape, ...]:
        """The shapes that draw item ``owner`` (an operation or a node)."""
        return tuple(s for s in self.shapes if s.owner == owner)

    def with_role(self, role: str) -> tuple[Shape, ...]:
        """The shapes of one role, in drawing order."""
        return tuple(s for s in self.shapes if s.role == role)
