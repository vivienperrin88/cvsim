"""A pattern measured step by step: the Gaussian graph of the unmeasured nodes after each measurement (roadmap S18).

The state of a Gaussian pattern is pure until the end, so after every measurement the nodes not yet
measured hold a Gaussian pure state, described by its Gaussian graph ``Z`` (Menicucci, Flammia and
van Loock, Phys. Rev. A 83, 042335, 2011 [MFvL]; :mod:`qassian.mbqc.graph_states`). The steps are:

* the start: the input state times the prepared nodes, entangled by every ``E`` command (the
  pattern is put in standard form first, so all edges come before all measurements);
* for each measurement ``M_j(α, β)``, in order: the shear ``P(2β)`` of its setting applied to ``Z`` by
  the graph rule of a gate [MFvL Eq. 2.24], then the homodyne of ``p`` by the graph rule of a
  measurement [MFvL Sec. III D]. ``α`` and the corrections are displacements: they move the mean,
  never ``Z``, so the graphs do not depend on the outcomes.

Parts of ``Z`` below ``1e-12`` of its largest entry, round-off of the rules, are set to zero. The
settings ``β`` must therefore be numbers, and ``γ = 0``; after signal shifting every setting of a
Gaussian pattern is a number. The drawing of the steps is :func:`qassian.viz.steps`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np

from ..core import conventions as cv
from ..errors import InputError
from ..gaussian import GaussianState
from ..gaussian import ops as gops
from . import graph_rules, graph_states
from .graphs import Graph
from .patterns import E, M, N, Pattern

__all__ = ["Step", "measurement_steps"]


@dataclass(frozen=True)
class Step:
    """One step: the node just measured (``None`` at the start), the nodes left and their Gaussian graph.

    ``graph`` is ``None`` when no node is left.
    """

    measured: int | None
    setting: M | None
    nodes: tuple[int, ...]
    graph: Graph | None


def measurement_steps(pattern: Pattern, inputs: GaussianState | None = None) -> tuple[Step, ...]:
    """The Gaussian graph of the unmeasured nodes at the start and after each measurement of ``pattern``.

    Parameters
    ----------
    pattern
        A pattern whose measurements have numeric ``β`` and ``γ = 0`` (it is standardised first).
    inputs
        Pure Gaussian state of the input nodes, in the order of ``pattern.inputs``; vacuum by default.

    Raises
    ------
    InputError
        A measurement has an outcome-dependent ``β`` or a cubic ``γ``, or ``inputs`` is not a pure state
        of the input nodes.
    """
    std = pattern.standardize()
    measurements = [c for c in std.commands if isinstance(c, M)]
    for m in measurements:
        if not isinstance(m.beta, float) or m.gamma != 0.0:
            raise InputError(f"M{m.node} needs a numeric beta and gamma = 0 to be followed by graph rules, got {m}")
    nodes = list(std.nodes)
    state = _start(std, nodes, inputs)
    Z = _cleaned(graph_states.gaussian_graph(state).adjacency)
    steps = [Step(None, None, tuple(nodes), Graph(Z))]
    for m in measurements:
        k = nodes.index(m.node)
        nodes.pop(k)
        if nodes:
            sheared = graph_rules.apply_gate(Z, cv.shear(2 * cast(float, m.beta)), [k])  # numeric, checked above
            Z = _cleaned(graph_rules.homodyne(sheared, k, math.pi / 2).adjacency)
        steps.append(Step(m.node, m, tuple(nodes), Graph(Z) if nodes else None))
    return tuple(steps)


def _cleaned(Z: np.ndarray) -> np.ndarray:
    """``Z`` with real and imaginary parts below ``1e-12`` of its largest entry set to zero (round-off of the rules)."""
    tol = 1e-12 * max(1.0, float(np.abs(Z).max()))
    real = np.where(np.abs(Z.real) < tol, 0.0, Z.real)
    imag = np.where(np.abs(Z.imag) < tol, 0.0, Z.imag)
    return real + 1j * imag if np.any(imag) else real


def _start(std: Pattern, nodes: list[int], inputs: GaussianState | None) -> GaussianState:
    """The inputs times the prepared nodes (in node order), after every edge."""
    n_in = len(std.inputs)
    state = GaussianState.vacuum(len(nodes))
    if inputs is not None:
        if inputs.num_modes != n_in:
            raise InputError(f"inputs must be a state of the {n_in} input nodes, got {inputs.num_modes} modes")
        if abs(inputs.purity() - 1.0) > 1e-9:
            raise InputError(f"inputs must be a pure state to have a Gaussian graph, got purity {inputs.purity():.6f}")
        state = _place(state, inputs, [nodes.index(n) for n in std.inputs])
    for c in std.commands:
        if isinstance(c, N):
            state = gops.apply_symplectic(state, cv.squeezing(c.r, 2 * c.theta), [nodes.index(c.node)])
    A = np.zeros((len(nodes), len(nodes)))
    for c in std.commands:
        if isinstance(c, E):
            a, b = nodes.index(c.i), nodes.index(c.j)
            A[a, b] += c.w
            A[b, a] += c.w
    return gops.apply_symplectic(state, cv.cz(A))


def _place(state: GaussianState, given: GaussianState, modes: list[int]) -> GaussianState:
    """``state`` (vacuum) with ``given`` on ``modes``."""
    M_ = state.num_modes
    idx = cv.mode_indices(modes, M_)
    cov, mean = state.cov.copy(), state.mean.copy()
    cov[np.ix_(idx, idx)] = given.cov
    mean[idx] = given.mean
    return GaussianState(mean, cov)
