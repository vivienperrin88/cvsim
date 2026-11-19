"""Contract: the homodyne with a shaped local oscillator (S13) against MrMustard 0.7.3 (marker ``mrmustard``).

MrMustard has no shaped-local-oscillator measurement; the same physics is built from its parts: the
interferometer ``U†`` that makes the measured mode ``b = Σ conj(f_j) a_j`` the first of the measured
modes (``U`` from ``qassian.gaussian.symplectic.complete_basis``), MrMustard's homodyne on that mode,
and the other measured mode traced out. qassian runs ``HomodyneLO`` directly. Conventions as in
``test_contract_mrmustard.py``: ħ = 2 (``to_ref`` / ``from_ref``), two-mode squeezing phase ``φ + π``,
homodyne results in units of ``√ħ``, MrMustard's homodyne a projection on a squeezed state with
``r = 10``, hence the tolerance ``O(e^{−2r})``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from harness import HBAR_REF, assert_same, from_ref, mrmustard

from qassian.backends import GaussianBackend
from qassian.gaussian import GaussianState
from qassian.gaussian import symplectic as sy
from qassian.ir import Program, op

pytestmark = pytest.mark.mrmustard

LO = np.array([0.6, 0.8j * np.exp(0.3j)])


@pytest.mark.parametrize(("phi", "outcome"), [(0.0, 0.0), (0.3, 0.2), (-1.1, -0.7)])
def test_homodyne_lo_against_its_parts_in_mrmustard(phi, outcome):
    """Mode 2 of S2(0.5) on modes (0, 2), after a HomodyneLO on modes (0, 1): the same state as MrMustard's
    interferometer, homodyne of mode 0 and trace of mode 1."""
    mm = mrmustard()
    program = (
        Program(3)
        >> op("S2", (0, 2), r=0.5)
        >> op("Squeezed", 1, r=0.3)
        >> op("BS", (0, 1), theta=0.4)
        >> op("HomodyneLO", (0, 1), lo=LO, phi=phi, outcome=outcome)
    )
    ours = GaussianBackend().run(program).state

    U = sy.complete_basis(LO)
    turn = U.conj().T
    prepared = mm(
        "run_circuit",
        initial=[
            ["Vacuum", {"num_modes": 1}],
            ["SqueezedVacuum", {"r": 0.3, "phi": 0.0}],
            ["Vacuum", {"num_modes": 1}],
        ],
        ops=[
            ["S2gate", {"r": 0.5, "phi": math.pi}, [0, 2]],
            ["BSgate", {"theta": 0.4, "phi": 0.0}, [0, 1]],
            [
                "Interferometer",
                {"num_modes": 2, "unitary": {"re": turn.real.tolist(), "im": turn.imag.tolist()}},
                [0, 1],
            ],
        ],
    )
    measured = mm(
        "lab_measure",
        kind="homodyne",
        cov=prepared["cov"],
        means=prepared["means"],
        modes=[0],
        angle=phi,
        result=outcome * math.sqrt(HBAR_REF),
    )
    mean, cov = from_ref(measured["means"], measured["cov"])  # modes (1, 2)
    theirs = GaussianState(np.asarray(mean), np.asarray(cov), validate=False).reduce([1])
    tol = 50 * math.exp(-2 * mm.versions["homodyne_squeezing"]) * max(1.0, float(np.abs(ours.cov).max())) ** 2
    assert_same(theirs.mean, ours.mean, tol, "mean")
    assert_same(theirs.cov, ours.cov, tol, "cov")
