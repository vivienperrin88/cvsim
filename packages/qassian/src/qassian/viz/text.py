"""Text renderer: a scene as plain text, for terminals, logs and doctests.

A circuit becomes one line per mode: the mode's name, then the label of each operation in its
column, joined by ``─`` where the wire is live; an operation is written on every wire it covers, the
controls of a CX or CCX marked ``●`` and its target ``⊕``, a measurement's outcome label after an arrow. A
graph becomes its list of neighbours, then the weights of its edges and self-loops when they are not
all 1; a flow adds its corrections, ``j → k: c``, or ``j → k`` for a qubit flow.
"""

from __future__ import annotations

from collections import defaultdict

from .scene import Circle, Line, Scene, Text

__all__ = ["to_text"]


def _circuit(scene: Scene) -> str:
    modes = sorted((t.y, t.text) for t in scene.with_role("mode") if isinstance(t, Text))
    rows = [y for y, _ in modes]
    names = [name for _, name in modes]
    cells: dict[float, dict[int, str]] = defaultdict(dict)  # column x -> {row index: text}
    owners = sorted({s.owner for s in scene.shapes if s.owner is not None and s.role != "classical"})
    for k in owners:
        own = scene.owned_by(k)
        main = next(s for s in own if isinstance(s, Text) and s.role == "label")
        outcome = next((s.text for s in own if isinstance(s, Text) and s.role == "classical"), "")
        text = main.text + (f" → {outcome}" if outcome else "")
        ys = [y for s in own if not isinstance(s, Text) and s.role != "classical" for y in _ys(s)]
        marks = {s.cy: " ●" if s.filled else " ⊕" for s in own if isinstance(s, Circle)}
        if len(set(marks.values())) < 2:  # only CX and CCX have controls (dots) and a target (ring)
            marks = {}
        low, high = min(ys, default=main.y), max(ys, default=main.y)
        for r, y in enumerate(rows):
            if low - 1e-9 <= y <= high + 1e-9:
                cells[main.x][r] = text + marks.get(y, "")
    columns = sorted(cells)
    widths = [max(len(t) for t in cells[x].values()) for x in columns]
    wires = [s for s in scene.with_role("wire") if isinstance(s, Line)]
    name_w = max(len(n) for n in names)
    lines = []
    for r, (y, name) in enumerate(zip(rows, names, strict=True)):
        parts = [name.ljust(name_w), " "]
        for x, w in zip(columns, widths, strict=True):
            live = any(abs(s.y1 - y) < 1e-9 and s.x1 - 1e-9 <= x <= s.x2 + 1e-9 for s in wires)
            pad = "─" if live else " "
            cell = cells[x].get(r)
            parts.append(pad * 2 + (cell.center(w, pad) if cell else pad * w))
        lines.append("".join(parts).rstrip())
    return "\n".join(lines) + "\n"


def _ys(s: object) -> tuple[float, ...]:
    if isinstance(s, Line):
        return (s.y1, s.y2)
    if isinstance(s, Circle):
        return (s.cy,)
    y, h = getattr(s, "y", None), getattr(s, "height", None)
    if y is not None and h is not None:
        return (y, y + h)
    return tuple(py for _, py in getattr(s, "points", ()))


def _graph(scene: Scene) -> str:
    nodes = {s.owner: (s.cx, s.cy) for s in scene.with_role("node") if isinstance(s, Circle) and s.owner is not None}

    def nearest(x: float, y: float) -> int:
        return min(nodes, key=lambda j: (nodes[j][0] - x) ** 2 + (nodes[j][1] - y) ** 2)

    edges = [(nearest(s.x1, s.y1), nearest(s.x2, s.y2)) for s in scene.with_role("edge") if isinstance(s, Line)]
    weights = [s.text for s in scene.with_role("weight") if isinstance(s, Text)]
    loops = [s for s in scene.with_role("loop") if isinstance(s, Text)]
    neighbours: dict[int, list[int]] = {j: [] for j in sorted(nodes)}
    for a, b in edges:
        neighbours[a].append(b)
        neighbours[b].append(a)
    lines = [f"graph: {len(nodes)} nodes, {len(edges)} edges"]
    lines += [f"{j}: {', '.join(str(k) for k in sorted(ks)) or '-'}" for j, ks in neighbours.items()]
    if weights:
        lines.append("weights: " + ", ".join(f"{a}-{b} {w}" for (a, b), w in zip(edges, weights, strict=True)))
    if loops:
        lines.append("self-loops: " + ", ".join(f"{t.owner} {t.text}" for t in loops))
    for role, name in (("input", "inputs"), ("output", "outputs")):
        marked = sorted(s.owner for s in scene.with_role(role) if s.owner is not None)
        if marked:
            lines.append(f"{name}: " + ", ".join(str(n) for n in marked))
    lines += [t.text for t in scene.with_role("setting") if isinstance(t, Text)]
    arrows = [s for s in scene.with_role("correction") if isinstance(s, Line)]
    values = [f": {s.text}" for s in scene.with_role("correction") if isinstance(s, Text)] or [""] * len(arrows)
    if arrows:
        lines.append("corrections: " + ", ".join(
            f"{s.owner} → {nearest(s.x2, s.y2)}{c}" for s, c in zip(arrows, values, strict=True)
        ))  # fmt: skip
    return "\n".join(lines) + "\n"


def to_text(scene: Scene) -> str:
    """The text of ``scene``: a circuit or a graph, recognised by its roles.

    Parameters
    ----------
    scene
        A scene made by the circuit view or the graph view.
    """
    return _graph(scene) if scene.with_role("node") else _circuit(scene)
