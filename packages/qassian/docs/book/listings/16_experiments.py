"""Experiments: a seeded sweep, read back and rerun row by row; a pattern followed measurement by measurement."""

import math

import numpy as np

from qassian.core import conventions as cv
from qassian.experiments import Sweep, measurement_settings, sweep
from qassian.mbqc import gadgets, pattern_map
from qassian.mbqc.stepping import measurement_steps


# a trial: the noise of a wire with random settings; it draws only from the generator it receives
def wire_noise(rng, db):
    r = float(cv.r_from_db(db))
    ((alpha, beta),) = measurement_settings(rng, [0], alpha=(-1, 1), beta=(-0.5, 0.5)).values()
    m = pattern_map(gadgets.wire(r, 1.0, alpha, beta))
    return {"alpha": alpha, "beta": beta, "noise_p": float(m.Y[1, 1])}


s = sweep(wire_noise, {"db": [5.0, 10.0]}, seed=2026, repeats=10)
assert len(s) == 20 and s.columns[:3] == ("db", "trial", "repeat")
# the p noise of a wire is e^(-2r)/2 whatever its settings
for db in (5.0, 10.0):
    assert np.allclose(s.where(db=db).column("noise_p"), math.exp(-2 * cv.r_from_db(db)) / 2, rtol=1e-12, atol=0)
# row k drew from SeedSequence(seed).spawn(N)[k]; the file reads back bit for bit
child = np.random.SeedSequence(2026).spawn(20)[13]
assert np.random.default_rng(child).uniform(-1, 1) == s.rows[13]["alpha"] == s.generator(13).uniform(-1, 1)
assert Sweep.from_json(s.to_json()) == s

# a wire step by step: measuring node 0 with beta leaves the node of the output with
# Z' = z11 - z01^2 / (z00 + 2 beta), the Schur complement of the sheared graph
r, w, beta = 0.8, 1.3, 0.2
start, end = measurement_steps(gadgets.wire(r, w, 0.0, beta))
Z = start.graph.adjacency
assert np.allclose(Z, [[1j, w], [w, 1j * math.exp(-2 * r)]], rtol=0, atol=1e-12)
expected = Z[1, 1] - Z[0, 1] ** 2 / (Z[0, 0] + 2 * beta)
assert end.measured == 0 and end.nodes == (1,)
assert abs(end.graph.adjacency[0, 0] - expected) < 1e-12
