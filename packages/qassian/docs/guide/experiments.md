# Experiments: samplers and sweeps

## The idea

A study of a measurement-based computer is rarely one run: it asks how a figure of merit varies with
the squeezing, the measurement settings or the gate, over many random draws. Two rules keep such a
study trustworthy. Every random draw comes from a generator that is passed down explicitly, so that
a result can be reproduced from a seed; and the draws of different runs are independent, so that
averages and error bars mean what they say.

**Samplers** draw the *settings* of a trial: the measurement settings $(\alpha, \beta)$ of a pattern's
nodes, the squeezing of its ancillas (uniform in decibels), or a random logical circuit. They take a
`numpy.random.Generator` and nothing else random. The *outcomes* of measurements are sampled by the
backends (`backends.run(..., rng=...)`), as before.

**Sweeps** run a trial, a function `trial(rng, **parameters) -> {name: value}`, on every point of a
grid, `repeats` times. Run `k` (points in order, repeats innermost) receives the generator
`default_rng(SeedSequence(seed).spawn(N)[k])`. NumPy's `SeedSequence` makes its spawned streams
statistically independent, so the rows are independent draws, and one row can be rerun alone from
its index.

## In qassian

- `qassian.experiments.measurement_settings(rng, nodes, alpha=(0, 0), beta=(-0.5, 0.5))`:
  `{node: (α, β)}`, uniform in the intervals, ready for `CVFlow.to_pattern(r, measurements)`.
- `qassian.experiments.squeezings(rng, nodes, db=(low, high))`: `{node: r}`, uniform in dB.
- `qassian.experiments.random_circuit(rng, num_modes, num_gates, two_mode=0.4)`: a random
  `mbqc.Circuit` of the Gaussian gate set ([circuits](circuits.md)).
- `qassian.experiments.sweep(trial, grid, seed, repeats=1)` returns a `Sweep`: `rows`, `columns`,
  `column(name)` (a NumPy array), `where(**values)`, `generator(trial)`, `to_json()` /
  `Sweep.from_json(text)` (schema `qassian.sweep/1`, floats exact), `to_pandas()` (extra `pandas`).

## Examples

The noise of a wire against squeezing, averaged over random measurement settings: three squeezing
levels, 20 random settings each. The noise of the wire is $\tfrac12 e^{-2r}$ in $p$ whatever the
setting, which the sweep confirms.

```python
import math

import numpy as np

from qassian.core import conventions as cv
from qassian.experiments import Sweep, measurement_settings, sweep
from qassian.mbqc import gadgets, pattern_map


def wire_noise(rng, db):
    r = float(cv.r_from_db(db))
    ((alpha, beta),) = measurement_settings(rng, [0], alpha=(-1, 1), beta=(-0.5, 0.5)).values()
    m = pattern_map(gadgets.wire(r, 1.0, alpha, beta))
    return {"alpha": alpha, "beta": beta, "noise_p": float(m.Y[1, 1])}


s = sweep(wire_noise, {"db": [5.0, 10.0, 15.0]}, seed=2026, repeats=20)
assert len(s) == 60
for db in (5.0, 10.0, 15.0):
    noise = s.where(db=db).column("noise_p")
    assert np.allclose(noise, math.exp(-2 * cv.r_from_db(db)) / 2, rtol=1e-12, atol=0)
assert Sweep.from_json(s.to_json()) == s
assert s.generator(7).uniform(-1, 1) == s.rows[7]["alpha"]  # rerun one row from its index
```

[Gate noise against squeezing](../tutorials/notebooks/13_gate_noise_against_squeezing_a_sweep.ipynb)
sweeps random circuits over squeezing levels and wire steps, saves the sweep and reruns one trial.

## Pitfalls

- **Pass the generator down.** A trial that calls `np.random` directly, or creates its own generator
  from the clock, is not reproduced by the seed; use only the `rng` it receives.
- **Streams follow the trial index, not the point.** Child `k` of a `SeedSequence` depends only on the
  seed and `k`, so changing the grid or `repeats` renumbers the runs and gives most points other
  streams; to rerun one row, use `Sweep.generator(trial)` of the sweep that produced it.
- **Rows hold plain values.** A trial returns numbers, strings or booleans; arrays and states are
  summarised into numbers first, so that the JSON file is exact and small.
- **Other libraries.** qlustrix has samplers and a `Sweep` around its backend; their results are not
  compared number for number (`docs/design/equivalence.md`, "S18").
