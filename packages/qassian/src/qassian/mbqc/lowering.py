"""Ideal lowering: a pattern becomes an ``ir.Program`` without any target (decision D20).

Each node becomes a mode named ``n<node>``, in increasing node order. The commands become
operations one for one, in the same order, so that running the program on a backend is running the
pattern:

* ``N(node, r, θ)`` → ``Squeezed`` with ``r`` and ``phi = 2θ`` (``S(r, φ)`` squeezes ``x_{φ/2}``);
* ``E(i, j, w)`` → ``CZ`` with ``g = w``;
* ``M(node, α, β, 0)`` → ``Z(α)`` (``e^{iαq}``: ``p → p + α``), ``P(2β)`` (``e^{iβq²} = P(2β)`` since
  ``P(s) = exp(i s q²/2)``), then ``Homodyne`` of ``p`` (``phi = π/2``) labelled ``m<node>``; the
  outcome is the measured ``p``;
* ``X(node, s)`` and ``Z(node, t)`` → the shifts ``X`` and ``Z`` with the same expressions.

A measurement with ``γ ≠ 0`` (a cubic phase) has no Gaussian lowering yet: it waits for the
non-Gaussian commands of S32. Input nodes are prepared by the operations passed as ``inputs``
(preparations and gates acting on input nodes only); without them they start in vacuum.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

from ..errors import InputError
from ..gaussian.maps import GaussianMap, program_map
from ..ir import Op, Program, op
from .patterns import E, M, N, Pattern, X, Z

__all__ = ["mode_name", "pattern_map", "to_program"]


def mode_name(node: int) -> str:
    """The name of the mode of ``node`` in a lowered program.

    Parameters
    ----------
    node
        Node of the pattern.
    """
    return f"n{node}"


def to_program(pattern: Pattern, inputs: Sequence[Op] = ()) -> Program:
    """The program that runs ``pattern`` after the operations ``inputs``, which prepare its input nodes.

    Parameters
    ----------
    pattern
        Any pattern whose measurements have ``γ = 0``.
    inputs
        Preparations and gates (``ir.op`` of kind ``prepare`` or ``gate``) whose ``modes`` are input
        nodes of the pattern, given by node number; they run first, in order.

    Raises
    ------
    InputError
        An input operation is not a preparation or gate on input nodes, or a measurement has ``γ ≠ 0``.
    """
    nodes = pattern.nodes
    index = {n: k for k, n in enumerate(nodes)}
    ops: list[Op] = []
    for o in inputs:
        if o.kind not in ("prepare", "gate") or any(n not in pattern.inputs for n in o.modes):
            raise InputError(f"inputs must be preparations or gates on input nodes {list(pattern.inputs)}, got {o!r}")
        ops.append(op(o.name, [index[n] for n in o.modes], o.component, o.noise_kind, o.label, **o.params))
    for c in pattern.commands:
        if isinstance(c, N):
            ops.append(op("Squeezed", index[c.node], r=c.r, phi=2 * c.theta))
        elif isinstance(c, E):
            ops.append(op("CZ", (index[c.i], index[c.j]), g=c.w))
        elif isinstance(c, M):
            if c.gamma != 0.0:
                raise InputError(f"M{c.node} has gamma = {c.gamma}: a cubic phase has no Gaussian lowering (S32)")
            k = index[c.node]
            if c.alpha != 0.0:
                ops.append(op("Z", k, t=c.alpha))
            if c.beta != 0.0:
                ops.append(op("P", k, s=2 * c.beta))
            ops.append(op("Homodyne", k, phi=math.pi / 2, label=f"m{c.node}"))
        elif isinstance(c, X):
            ops.append(op("X", index[c.node], s=c.s))
        else:
            assert isinstance(c, Z)
            ops.append(op("Z", index[c.node], t=c.t))
    return Program([mode_name(n) for n in nodes], ops)


def pattern_map(pattern: Pattern) -> GaussianMap:
    """The exact Gaussian map of ``pattern`` from its inputs to its outputs, averaged over outcomes.

    The pattern is lowered by :func:`to_program` and passed to :func:`qassian.gaussian.maps.program_map`;
    the inputs and outputs are in the order of ``pattern.inputs`` and ``pattern.outputs``. Each
    prepared node's share of the noise is listed under ``N<node>`` (kind ``"squeezing"``).

    Parameters
    ----------
    pattern
        A pattern whose measurements have ``γ = 0`` and whose corrections are affine in the outcomes.

    Raises
    ------
    InputError
        A cubic measurement or a correction that is not affine.
    """
    program = to_program(pattern)
    nodes = pattern.nodes
    result = program_map(program, [nodes.index(n) for n in pattern.inputs])
    shares = tuple(
        replace(s, component=f"N{nodes[program.ops[s.step].modes[0]]}", kind="squeezing") for s in result.shares
    )  # every noise of a lowered pattern comes from a prepared node (inputs carry the signal)
    return replace(result, inputs=tuple(pattern.inputs), outputs=tuple(pattern.outputs), shares=shares)
