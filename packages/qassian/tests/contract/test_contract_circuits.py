"""Contract: S17 circuits and the map of their patterns against MrMustard 0.7.3 (ħ = 2, converted).

MrMustard has no measurement-based computation; it runs the *logical* circuit. Two comparisons:

* **The circuit**: random circuits of the gate set (seeded) on a squeezed and a coherent input. qassian's
  ``Circuit.gaussian_map`` applied to the input equals MrMustard's run of ``Circuit.to_program``
  (translation and ħ conversion of ``harness.to_mrmustard`` and ``from_ref``). Round-off of short
  products of matrices of norm a few: 1e-11 relative to the largest entry.
* **The transpiled pattern**: its exact map, applied to the same input, equals MrMustard's ideal output
  plus the map's own noise ``Y``: ``X`` and ``d`` are exact at any ``r``, so the only difference from the
  ideal circuit is the finite-squeezing noise, booked exactly. Same tolerance, relative to ``e^{2r}``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from harness import from_ref, mrmustard, to_mrmustard

from qassian import backends, ir
from qassian.mbqc import Circuit, pattern_map, transpile

pytestmark = pytest.mark.mrmustard
TOL = 1e-11
ONE_MODE = ("R", "S", "P", "F", "D", "X", "Z")
TWO_MODE = ("CZ", "CX", "BS")


def random_circuit(seed: int, modes: int = 2, length: int = 8) -> Circuit:
    """``length`` gates of the set on ``modes`` modes, parameters of order one (seeded)."""
    rng = np.random.default_rng(seed)
    gates = []
    for _ in range(length):
        if rng.random() < 0.6:
            name, mode = str(rng.choice(ONE_MODE)), int(rng.integers(modes))
            params = {
                "R": {"theta": float(rng.uniform(-3, 3))},
                "S": {"r": float(rng.uniform(-0.5, 0.5)), "phi": float(rng.uniform(-3, 3))},
                "P": {"s": float(rng.normal())},
                "F": {},
                "D": {"alpha": complex(rng.normal(0, 0.5), rng.normal(0, 0.5))},
                "X": {"s": float(rng.normal())},
                "Z": {"t": float(rng.normal())},
            }[name]
            gates.append(ir.op(name, mode, **params))
        else:
            name = str(rng.choice(TWO_MODE))
            pair = [int(k) for k in rng.choice(modes, size=2, replace=False)]
            params = {"BS": {"theta": float(rng.uniform(-3, 3)), "phi": float(rng.uniform(-3, 3))}}.get(
                name, {"g": float(rng.normal())}
            )
            gates.append(ir.op(name, pair, **params))
    return Circuit(modes, gates)


INPUTS = [ir.op("Squeezed", 0, r=0.3, phi=0.4), ir.op("Coherent", 1, alpha=0.4 - 0.3j)]


def mrmustard_output(circuit: Circuit) -> tuple[np.ndarray, np.ndarray]:
    init, gates = to_mrmustard(circuit.to_program(INPUTS))
    r = mrmustard()("run_circuit", initial=init, ops=gates)
    return from_ref(r["means"], r["cov"])


@pytest.mark.parametrize("seed", range(12))
def test_circuit_map_matches_mrmustard(seed):
    """Random circuits: ``gaussian_map`` applied to the input equals MrMustard's output (ħ converted)."""
    circuit = random_circuit(seed)
    mean, cov = mrmustard_output(circuit)
    start = backends.run(ir.Program(["a", "b"], INPUTS)).state
    S, d = circuit.gaussian_map()
    scale = max(1.0, float(np.abs(cov).max()))
    assert np.allclose(S @ start.mean + d, mean, rtol=0, atol=TOL * scale)
    assert np.allclose(S @ start.cov @ S.T, cov, rtol=0, atol=TOL * scale)


@pytest.mark.parametrize("seed", range(4))
def test_transpiled_pattern_is_mrmustards_circuit_plus_its_noise(seed):
    """At ``r = 2``, the transpiled pattern's averaged output minus its booked noise ``Y`` is MrMustard's output."""
    circuit = random_circuit(100 + seed, length=5)
    mean, cov = mrmustard_output(circuit)
    t = transpile(circuit, 2.0)
    m = pattern_map(t.pattern)
    order = [m.outputs.index(n) for n in t.outputs]
    rows = order + [2 + k for k in order]
    start = backends.run(ir.Program(["a", "b"], INPUTS)).state
    out = m.apply(start)
    scale = math.exp(4.0) * max(1.0, float(np.abs(cov).max()))
    assert np.allclose(out.mean[rows], mean, rtol=0, atol=TOL * scale)
    assert np.allclose((out.cov - m.Y)[np.ix_(rows, rows)], cov, rtol=0, atol=TOL * scale)
    assert np.abs(m.Y).max() > 1e-4  # the noise is really there at r = 2
