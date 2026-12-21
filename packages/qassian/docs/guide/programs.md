# Programs and backends

## The idea

The functions of the previous pages act on states. A *program* describes a circuit as data,
with no physics in it, so that the same circuit can be stored, bound to parameter values and
run on engines that share no code. Three engines exist:

| Engine | Runs | Cost for $M$ modes | Exact up to |
| --- | --- | --- | --- |
| Gaussian, qassian | Gaussian operations, homodyne, heterodyne; returns a noise ledger when it can | $O(M^2)$ memory | round-off |
| Gaussian, qttlind | the same, without `PhaseNoise` and without ledger | $O(M^2)$ | round-off |
| Fock | every operation, Gaussian or not | $N^{2M}$ numbers for cutoff $N$ | truncation |

A program runs from the vacuum. A measured mode is consumed until it is prepared again. A
measurement whose `outcome` is given is post-selected; otherwise it is sampled and the run needs a
random generator. An experiment repeats a program many times, *shots*, and records the outcomes of
each; it may also fix some outcomes (post-selection) or follow one branch, such as all outcomes
zero, the ideal reference of measurement-based computing.

A homodyne detector measures the mode that matches its local oscillator. When the local oscillator
is shaped (by a pulse shaper on a frequency comb, for example), the measured mode is a combination
$b = \sum_j \bar f_j a_j$ of the register's modes, and the detector absorbs the whole beam: the
light orthogonal to $b$ is lost too.

## In qassian

`qassian.ir`: `op(name, modes, component="", noise_kind="", label="", **params)` builds an
operation from the registry `SPECS`; `Program(modes) >> op >> ...` builds an immutable program; `Parameter(name)`
leaves a value free until `program.bind(...)`, and so does a
combination such as `2 * t - u / 2 + 0.3`; `to_json` / `from_json` serialise.

| Kind | Operations |
| --- | --- |
| prepare | `Vacuum`, `Coherent`, `Squeezed`, `Thermal`, `Fock`* |
| gate | `D`, `X`, `Z`, `R`, `S`, `P`, `F`, `BS`, `S2`, `CZ`, `CX`, `Interferometer`, `Symplectic`, `Kerr`* |
| channel | `Loss`, `Amplifier`, `AdditiveNoise`, `PhaseNoise` |
| measure | `Homodyne`, `HomodyneLO`, `Heterodyne`, `PNR`*, `Threshold`* |

(* not Gaussian.) `qassian.backends.run(program, backend=None, rng=None, *, shots=None,
outcomes=None, keep_states=False, cutoff=...)`:

- **Backends are registered** with the capabilities they declare (`backends.available()`):
  operations, measurements they can sample, feed-forward, a maximum number of modes. With
  `backend=None` the first one, in order of priority, that can run the program is used: `gaussian`,
  then `qttlind` (when installed), then `fock`. A backend asked for something it lacks raises an
  `InputError` naming it. `backends.register(name, factory, priority=...)` adds one.
- **Outcomes chosen at run time**: `outcomes={"label": value}` post-selects labelled measurements
  without editing the program; `outcomes="zero"` follows the zero branch.
- **Shots**: `shots=N` returns `Shots`; `shots.values("label")` is that measurement's outcome in every
  run, `shots.log_density` the log density of each run, `shots.states` the final states with
  `keep_states=True`.
- **`HomodyneLO(modes, lo, phi, efficiency, electronic, outcome)`** measures $x_\varphi$ of
  $b = \sum_j \bar f_j a_j$, `f = lo` of unit norm, and consumes all its modes.

Without `shots`, a run returns a `Result`: the `state` of the unmeasured modes, their indices
`modes`, the `outcomes` and, when available, the `ledger`.

## Examples

```python
import math

import numpy as np

from qassian import backends, ir
from qassian.errors import InputError

theta = ir.Parameter("theta")
template = (
    ir.Program(["signal", "probe"])
    >> ir.op("Squeezed", 0, r=0.3)
    >> ir.op("Squeezed", 1, r=0.3, phi=math.pi)
    >> ir.op("BS", (0, 1), theta=theta)
    >> ir.op("Loss", 0, eta=0.9, component="fibre", noise_kind="loss")
    >> ir.op("Homodyne", 1, phi=0.0, outcome=0.2)
)
program = template.bind(theta=math.pi / 4)
assert ir.Program.from_json(program.to_json()) == program

# the same program on three independent engines
gauss = backends.run(program, "gaussian")
other = backends.run(program, "qttlind")
fock = backends.run(program, "fock", cutoff=30)
assert gauss.modes == (0,)  # the probe was consumed
assert other.state.isclose(gauss.state, atol=1e-11)
mean, cov = fock.state.moments()
assert np.allclose(cov, gauss.state.cov, atol=1e-8, rtol=0)

# a program without measurement comes back with its noise budget
lossy = ir.Program(1) >> ir.op("Squeezed", 0, r=0.5) >> ir.op("Loss", 0, eta=0.8, component="fibre")
budget = {row.label: row.variance for row in backends.run(lossy).ledger.budget()}
assert math.isclose(budget["fibre"], 0.2)

# a non-Gaussian program goes to the Fock backend: a single photon on a balanced beam splitter
photon = ir.Program(2) >> ir.op("Fock", 0, n=1) >> ir.op("BS", (0, 1), theta=math.pi / 4) >> ir.op("PNR", 1, outcome=1)
assert not photon.is_gaussian
click = backends.run(photon, cutoff=6)
assert math.isclose(click.outcomes[0].density, 0.5)  # probability of finding it in mode 1

# sampling needs a generator, and a measured mode cannot be reused without a preparation
sampled = ir.Program(1) >> ir.op("Squeezed", 0, r=0.5) >> ir.op("Homodyne", 0)
for bad in (lambda: backends.run(sampled), lambda: sampled >> ir.op("R", 0, theta=0.1)):
    try:
        bad()
    except InputError:
        pass
    else:
        raise AssertionError("expected an InputError")
value = backends.run(sampled, rng=np.random.default_rng(5)).outcomes[0].value
assert value == backends.run(sampled, rng=np.random.default_rng(5)).outcomes[0].value
```

Shots, run-time outcomes and a shaped local oscillator. The variance of a homodyne of $x$ on a
squeezed vacuum is $e^{-2r}/2$; measured on the mode $b = (a_0 + a_1)/\sqrt2$ of two equally
squeezed modes, it is the same.

```python
r = 0.4
two = ir.Program(2) >> ir.op("Squeezed", 0, r=r) >> ir.op("Squeezed", 1, r=r)
shaped = two >> ir.op("HomodyneLO", (0, 1), lo=[1 / math.sqrt(2), 1 / math.sqrt(2)], label="b")
shots = backends.run(shaped, rng=np.random.default_rng(1), shots=4000)
draws = shots.values("b")
var = math.exp(-2 * r) / 2
assert abs(draws.mean()) < 5 * math.sqrt(var / draws.size)  # 5 standard errors
assert abs(draws.var(ddof=1) / var - 1) < 5 * math.sqrt(2 / (draws.size - 1))

# the zero branch, chosen at run time: the outcome is 0 and its density is the Gaussian's peak
zero = backends.run(shaped, outcomes="zero")
assert zero.outcome("b").value == 0.0
assert math.isclose(zero.outcome("b").density, 1 / math.sqrt(2 * math.pi * var))

# the registry, in order of priority
assert list(backends.available())[0] == "gaussian"
assert "Kerr" in backends.available()["fock"].operations
```

## Pitfalls and comparison with other libraries

- **Feed-forward** (parameters that depend on earlier outcomes) has its own page:
  [feed-forward](feedforward.md).
- **`HomodyneLO` consumes all its modes**: the light orthogonal to the measured mode is absorbed
  too. To measure several shaped modes of the same light at once, a multi-pixel homodyne is planned
  (S21). With `lo = e^{iθ}` on one mode, the angle measured is $\varphi + \theta$.
- **Options belong to a backend**: `cutoff` is accepted by `fock`, refused by `gaussian`.
- **Shots keep outcomes, not states**, unless `keep_states=True`: with feed-forward the final
  states differ from shot to shot.
- **The ledger stops at a measurement.** A program that measures returns `ledger=None`.
- **Cutoff.** The Fock backend warns with `CutoffWarning` when the highest level is populated
  above `cutoff_tol`. A squeezed vacuum of 8.7 dB needs about 60 levels for $10^{-8}$.
- **Sampled heterodyne** is not supported by the Fock backend; giving the outcome at run time
  (`outcomes={"h": ...}`) makes it eligible.
- **Composition order** is left to right in time, as MrMustard's `>>`; programs are immutable,
  unlike MrMustard circuits. The Gaussian backend agrees with the same circuits in MrMustard and
  with qttlind to $10^{-11}$; the Fock backend agrees with The Walrus' and MrMustard's Fock
  conversions up to the truncation error (`docs/design/equivalence.md`, "S09").
