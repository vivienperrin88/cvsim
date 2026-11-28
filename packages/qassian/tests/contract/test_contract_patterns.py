"""Contract: S15 patterns against qlustrix (main commit 11fac38, its MrMustard 1.0 backend).

qlustrix is GPL-3.0 and runs only as a separate process (``tests/reference/qlustrix_bridge.py``,
public API only). Its convention map was measured, not read (CONVENTIONS.md, "Patterns"), and each
row is a test here:

* ``N(node, r, θ)`` is qassian's ``N``: the state ``S(r, 2θ)|0⟩``; ``squeezing_ratio`` is ``r``;
* ``E((i, j), w)`` is ``exp(i w q_i q_j)``;
* ``M(node)`` measures ``p``, the outcome is ``+p``;
* a correction with domain ``{j: c}`` shifts by ``−c m_j``.

Method: qlustrix runs the pattern on a random Gaussian input and samples the outcomes (seeded);
qassian runs its lowering with those outcomes fixed; the fidelity of qlustrix's output with
qassian's must be 1. Both outputs are pure, so a wrong sign, weight or correction lowers the
fidelity by far more than the tolerance (the control test shows it).

Tolerance: qlustrix samples homodyne outcomes on a grid of 1000 points over ``[−70, 70]`` and
conditions on the grid value it returns, so the outcome itself is exact; the fidelity of two
Gaussian states is then a short floating-point computation: measured ``|1 − F| < 1e-14`` on every
case here over seeds 1 to 8, so 1e-10. The two upstream issues give ``F = 0.78`` (``α = 0.7``) and
``F = 0.96`` (``β = 0.3``); the wrong-sign control gives ``F = 0.77``. qlustrix's sampling is seeded
through MrMustard's ``settings.SEED``, so every run gives the same outcomes.

Upstream issues (strict xfails, equivalence.md "Upstream issues found"): ``α`` of ``M`` is ignored;
``β`` is applied as ``p → p + 4βq`` where ``e^{iβq²}`` gives ``2βq``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from harness import qlustrix, qlustrix_commands

from qassian import backends, ir
from qassian.gaussian import symplectic as sy
from qassian.mbqc import E, M, N, Pattern, X, Z, gadgets, outcome, to_program

pytestmark = pytest.mark.qlustrix
TOL = 1e-10


def random_input(seed: int, nodes: list[int]) -> tuple[list[ir.Op], np.ndarray, np.ndarray]:
    """A random pure Gaussian input on ``nodes``: its operations, and the covariance and mean qassian gives."""
    rng = np.random.default_rng(seed)
    ops = [ir.op("Symplectic", nodes, S=sy.random_symplectic(rng, len(nodes), 0.5))]
    for n in nodes:
        ops += [ir.op("X", n, s=float(rng.normal(0, 0.5))), ir.op("Z", n, t=float(rng.normal(0, 0.5)))]
    state = backends.run(ir.Program([f"n{n}" for n in nodes], ops)).state
    return ops, state.cov, state.mean


def fidelity(pattern: Pattern, seed: int, outcome_map=None) -> float:
    """Run ``pattern`` on qlustrix and on qassian with qlustrix's outcomes; their fidelity."""
    ql = qlustrix()
    ops, cov, mean = random_input(seed, list(pattern.inputs))
    values = ql("run", commands=qlustrix_commands(pattern), inputs=list(pattern.inputs), cov=cov, mean=mean, seed=seed)
    values = {f"m{k}": v for k, v in values.items()}
    if outcome_map is not None:
        values = outcome_map(values)
    out = backends.run(to_program(pattern, ops), outcomes=values).state
    return ql("fidelity", modes=list(pattern.outputs), cov=out.cov, mean=out.mean)


@pytest.mark.parametrize(("r", "theta"), [(0.4, math.pi / 2), (0.8, 0.0), (0.6, 0.7), (1.1, -1.2)])
def test_preparation(r, theta):
    """``N(1, r, θ)`` next to an untouched input: qlustrix's ``squeezing_ratio = r`` and ``squeezing_angle = θ``."""
    assert abs(fidelity(Pattern([N(1, r, theta)], inputs=[0]), 1) - 1) < TOL


@pytest.mark.parametrize("w", [1.0, -0.6, 1.7])
def test_edge(w):
    """``E(0, 1, w)`` after a squeezed node: qlustrix's ``E((0, 1), weight=w)`` is ``exp(+i w q0 q1)``."""
    assert abs(fidelity(Pattern([N(1, 0.7), E(0, 1, w)], inputs=[0]), 2) - 1) < TOL


@pytest.mark.parametrize(("r", "w"), [(0.5, 1.0), (1.0, 1.3), (1.5, -0.8)])
def test_wire(r, w):
    """The wire at finite squeezing: the measurement of ``p`` and the ``X`` correction ``−m0/w``."""
    assert abs(fidelity(gadgets.wire(r, w), 3) - 1) < TOL


def test_chain():
    """Three wires (``α = β = 0``): each correction uses the outcome of the step before."""
    assert abs(fidelity(gadgets.chain(1.0, [(0.0, 0.0)] * 3, 1.2), 4) - 1) < TOL


@pytest.mark.parametrize("g", [0.7, -1.1])
def test_cz_gadget(g):
    """The CZ gadget: ``X`` and ``Z`` corrections on both outputs, with their domains."""
    assert abs(fidelity(gadgets.cz_gadget(1.0, g, 1.3), 5) - 1) < TOL


def test_z_correction_and_standard_form():
    """A standard form with a ``Z`` correction on an output: the same state on both libraries."""
    p = Pattern([N(1, 0.9), N(2, 0.6), E(0, 1, 0.8), M(0), X(1, -outcome(0)), E(1, 2, 1.1), M(1)], inputs=[0])
    p = Pattern([*p.commands, X(2, -outcome(1) / 1.1)], p.inputs)
    std = p.standardize()
    assert any(isinstance(c, Z) for c in std.commands)
    assert abs(fidelity(std, 6) - 1) < TOL
    assert abs(fidelity(p, 6) - 1) < TOL


def test_a_wrong_outcome_sign_is_detected():
    """Control: qassian's state for the outcome ``−m`` instead of ``m`` has a fidelity far from 1."""
    wire = gadgets.wire(1.0, 1.3)
    assert fidelity(wire, 3, lambda v: {k: -x for k, x in v.items()}) < 0.9


@pytest.mark.xfail(strict=True, reason="qlustrix MRMustardBackend ignores alpha of M (upstream issue)")
def test_measurement_alpha():
    """``M(0, α)`` shifts ``p`` by ``α`` before the measurement; qlustrix measures as if ``α = 0``."""
    assert abs(fidelity(gadgets.wire(1.0, 1.3, alpha=0.7), 7) - 1) < TOL


@pytest.mark.xfail(strict=True, reason="qlustrix MRMustardBackend applies beta as p -> p + 4 beta q (upstream issue)")
def test_measurement_beta():
    """``M(0, 0, β)`` applies ``e^{iβq²}`` (``p → p + 2βq``) before the measurement."""
    assert abs(fidelity(gadgets.wire(1.0, 1.3, beta=0.3), 8) - 1) < TOL


def test_measurement_beta_is_applied_twice_by_qlustrix():
    """The diagnosis of the ``β`` issue: qlustrix's output for ``β`` is qassian's for ``2β``."""
    ql = qlustrix()
    ops, cov, mean = random_input(8, [0])
    asked, applied = gadgets.wire(1.0, 1.3, beta=0.3), gadgets.wire(1.0, 1.3, beta=0.6)
    values = ql("run", commands=qlustrix_commands(asked), inputs=[0], cov=cov, mean=mean, seed=8)
    out = backends.run(to_program(applied, ops), outcomes={f"m{k}": v for k, v in values.items()}).state
    assert abs(ql("fidelity", modes=[1], cov=out.cov, mean=out.mean) - 1) < TOL
