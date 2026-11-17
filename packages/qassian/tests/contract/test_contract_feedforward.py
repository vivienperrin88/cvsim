"""Contract: feed-forward (S12) against MrMustard 0.7.3 (marker ``mrmustard``).

MrMustard has no feed-forward, so the comparison is made at fixed outcomes: MrMustard prepares the
state and conditions it on the two homodyne outcomes of teleportation, the correction is applied to
its result by hand, and qassian runs the whole program with its expressions. Conventions (CONVENTIONS.md,
"Comparison with other libraries"): ħ = 2 converted by ``to_ref`` / ``from_ref``; two-mode squeezing
phase ``φ_MM = φ + π``; ``Coherent(x, y)`` with ``α = x + iy``; homodyne results in units of ``√ħ``.
MrMustard's homodyne projects on a squeezed state with ``r = 10``, so conditional states agree to
``O(e^{−2r})``, the tolerance of ``test_contract_mrmustard.test_homodyne``.

The qttlind engine runs the feed-forward programs of ``tests/test_feedforward.py`` directly (the
backend switch of decision D2); The Walrus has no conditioning on homodyne outcomes.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from harness import HBAR_REF, assert_same, from_ref, mrmustard

from qassian.backends import GaussianBackend
from qassian.ir import Program, op, ref

pytestmark = pytest.mark.mrmustard


@pytest.mark.parametrize(("u", "v", "gain"), [(0.0, 0.0, 1.0), (0.7, -1.1, 1.0), (-0.4, 0.9, "tanh")])
def test_teleportation_conditioned_on_fixed_outcomes(u, v, gain):
    """Teleportation of a coherent state through S2(r): MrMustard's state conditioned on the outcomes (u, v), shifted
    by the correction (g√2 u, g√2 v) computed by hand, equals the output of qassian's program, whose corrections are
    expressions of the labelled outcomes; for unit gain and for gain tanh r."""
    mm = mrmustard()
    r, alpha = 0.6, 0.4 - 0.25j
    g = math.tanh(r) if gain == "tanh" else gain
    program = (
        Program(3)
        >> op("Coherent", 0, alpha=alpha)
        >> op("S2", (1, 2), r=r)
        >> op("BS", (0, 1), theta=math.pi / 4)
        >> op("Homodyne", 1, phi=0.0, outcome=u, label="u")
        >> op("Homodyne", 0, phi=math.pi / 2, outcome=v, label="v")
        >> op("X", 2, s=g * math.sqrt(2) * ref("u"))
        >> op("Z", 2, t=g * math.sqrt(2) * ref("v"))
    )
    ours = GaussianBackend().run(program).state

    prepared = mm(
        "run_circuit",
        initial=[
            ["Coherent", {"x": alpha.real, "y": alpha.imag}],
            ["Vacuum", {"num_modes": 1}],
            ["Vacuum", {"num_modes": 1}],
        ],
        ops=[["S2gate", {"r": r, "phi": math.pi}, [1, 2]], ["BSgate", {"theta": math.pi / 4, "phi": 0.0}, [0, 1]]],
    )
    sqrt_hbar = math.sqrt(HBAR_REF)
    first = mm(
        "lab_measure",
        kind="homodyne",
        cov=prepared["cov"],
        means=prepared["means"],
        modes=[1],
        angle=0.0,
        result=u * sqrt_hbar,
    )
    # mode 1 is gone: the input is now index 0 of the two remaining modes
    second = mm(
        "lab_measure",
        kind="homodyne",
        cov=first["cov"],
        means=first["means"],
        modes=[0],
        angle=math.pi / 2,
        result=v * sqrt_hbar,
    )
    mean, cov = from_ref(second["means"], second["cov"])
    mean = np.asarray(mean) + g * math.sqrt(2) * np.array([u, v])

    tol = 50 * math.exp(-2 * mm.versions["homodyne_squeezing"]) * max(1.0, float(np.abs(ours.cov).max())) ** 2
    assert_same(mean, ours.mean, tol, "mean")
    assert_same(cov, ours.cov, tol, "cov")
