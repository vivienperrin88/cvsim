"""Transpilation: a logical circuit becomes a measurement pattern (roadmap S17, decision D20).

Each logical mode ``k`` starts on input node ``k`` and moves to a new node at every wire step. The
gates are first reduced to two kinds, with exact identities of ``core.conventions``:

* **single-mode gates** (``R``, ``S``, ``P``, ``F``, ``D``, ``X``, ``Z``) on one mode are multiplied together
  until a two-mode gate needs the mode; the product ``x → S x + d`` is then implemented by the wire
  steps of :func:`~qassian.mbqc.gadgets.single_mode_steps` on the mode's current node (one to three
  weighted steps, or four of weight 1 with ``unit_weights=True``; none when ``S`` is the identity),
  followed by the shifts of ``d``;
* **CZ(g)** is the edge ``E(g)`` between the two current nodes: the gate the edge makes, applied to
  the data where it now is;
* **CX(g)** on ``(a, b)`` is ``F_b``, then ``CZ(g)``, then ``F_b⁻¹`` (``F_b⁻¹ CZ(g) F_b`` as matrices);
* **BS(θ, φ)** is ``R_b(−φ)``, then three CX gates ``CX_{b→a}(x) CX_{a→b}(y) CX_{b→a}(x)`` with
  ``x = −tan(θ/2)``, ``y = sin θ``, then ``R_b(φ)``. The three shears ``[[1, x], [0, 1]]``,
  ``[[1, 0], [y, 1]]``, ``[[1, x], [0, 1]]`` multiply to the rotation by ``θ`` of ``(q_a, q_b)``, and
  the same matrices act on ``(p_a, p_b)`` because a rotation is its own inverse transpose. A beam
  splitter with ``|θ| > π/2`` is split into two halves, where ``tan(θ/2)`` stays bounded.

Every step is the wire ``D(w) F U(0, β) = D(w) F P(2β)``. In the ideal limit the pattern's outputs
hold the circuit's output: the tests compare its exact Gaussian map (:func:`qassian.mbqc.pattern_map`)
with :meth:`Circuit.gaussian_map`. Weighted steps need about half the ancillas of unit-weight ones,
and add less noise (tutorial 11).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ..core import conventions as cv
from ..core._types import FloatArray
from ..gaussian.program_ops import op_alpha, op_symplectic
from ..ir import Op, op
from .circuits import SHIFTS, Circuit
from .gadgets import single_mode_steps
from .patterns import E, M, N, Pattern, X, Z, outcome

__all__ = ["Transpiled", "transpile"]


class Transpiled(NamedTuple):
    """A transpiled circuit: the pattern, and the output node that holds each logical mode."""

    pattern: Pattern
    outputs: tuple[int, ...]


def _two_mode_cz(g: Op) -> list[Op]:
    """``g`` as single-mode gates and CZ gates (module docstring), in time order."""
    if g.name == "CZ":
        return [g]
    a, b = g.modes
    if g.name == "CX":
        return [op("F", b), op("CZ", (a, b), g=g.params["g"]), op("R", b, theta=-math.pi / 2)]
    theta, phi = g.params["theta"], g.params["phi"]
    if abs(theta) > math.pi / 2:
        half = op("BS", (a, b), theta=theta / 2, phi=phi)
        return [*_two_mode_cz(half), *_two_mode_cz(half)]
    x, y = -math.tan(theta / 2), math.sin(theta)
    shears = [op("CX", (b, a), g=x), op("CX", (a, b), g=y), op("CX", (b, a), g=x)]
    gates = [op("R", b, theta=-phi), *shears, op("R", b, theta=phi)]
    return [h for k in gates for h in (_two_mode_cz(k) if k.name == "CX" else [k])]


def transpile(circuit: Circuit, r: float, unit_weights: bool = False) -> Transpiled:
    """The pattern of ``circuit``: inputs ``0 … M−1`` hold the modes, every ancilla squeezed by ``r``.

    Parameters
    ----------
    circuit
        A logical circuit.
    r
        Squeezing of every prepared node.
    unit_weights
        Make every wire step with an edge of weight 1 (four steps per block of single-mode gates),
        for devices whose edges cannot be weighted; by default the steps are weighted (one to three
        per block). The ``CZ`` edges keep the circuit's weights in both cases.

    Returns
    -------
    Transpiled
        ``pattern`` (corrections right after their measurements) and ``outputs``, the node of each
        logical mode at the end.
    """
    M_ = circuit.num_modes
    current = list(range(M_))
    pending: list[tuple[FloatArray, FloatArray]] = [(np.eye(2), np.zeros(2)) for _ in range(M_)]
    commands: list[N | E | M | X | Z] = []
    next_node = M_

    def flush(k: int) -> None:
        nonlocal next_node
        S, d = pending[k]
        if not np.array_equal(S, np.eye(2)):
            for w, s in single_mode_steps(S, unit_weights):
                node, new = current[k], next_node
                next_node += 1
                commands.extend([N(new, r), E(node, new, w), M(node, 0.0, s / 2), X(new, -outcome(node) / w)])
                current[k] = new
        if d[0]:
            commands.append(X(current[k], float(d[0])))
        if d[1]:
            commands.append(Z(current[k], float(d[1])))
        pending[k] = (np.eye(2), np.zeros(2))

    gates = [h for g in circuit for h in (_two_mode_cz(g) if len(g.modes) == 2 else [g])]
    for g in gates:
        if g.name == "CZ":
            a, b = g.modes
            flush(a)
            flush(b)
            commands.append(E(current[a], current[b], float(g.params["g"])))
            continue
        k = g.modes[0]
        S, d = pending[k]
        if g.name in SHIFTS:
            pending[k] = (S, d + np.array(cv.shift_from_alpha(op_alpha(g))))
        else:
            G = op_symplectic(g)
            pending[k] = (G @ S, G @ d)
    for k in range(M_):
        flush(k)
    return Transpiled(Pattern(commands, inputs=range(M_)), tuple(current))
