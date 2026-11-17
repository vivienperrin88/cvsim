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
random generator.

## In qassian

`qassian.ir`: `op(name, modes, component="", noise_kind="", label="", **params)` builds an
operation from the registry `SPECS`; `Program(modes) >> op >> ...` builds an immutable program; `Parameter(name)`
leaves a value free until `program.bind(...)`; `to_json` / `from_json` serialise.

| Kind | Operations |
| --- | --- |
| prepare | `Vacuum`, `Coherent`, `Squeezed`, `Thermal`, `Fock`* |
| gate | `D`, `X`, `Z`, `R`, `S`, `P`, `F`, `BS`, `S2`, `CZ`, `CX`, `Interferometer`, `Symplectic`, `Kerr`* |
| channel | `Loss`, `Amplifier`, `AdditiveNoise`, `PhaseNoise` |
| measure | `Homodyne`, `Heterodyne`, `PNR`*, `Threshold`* |

(* not Gaussian.) `qassian.backends.run(program, backend=None, rng=None, cutoff=20)` dispatches to
`"gaussian"`, `"qttlind"`, `"fock"`, or chooses from `program.is_gaussian`. The `Result` holds the
`state` of the unmeasured modes, their indices `modes`, the `outcomes` and, when available, the
`ledger`.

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
assert np.allclose(cov, gauss.state.cov, atol=1e-8)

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

## Pitfalls and comparison with other libraries

- **Feed-forward** (parameters that depend on earlier outcomes) has its own page:
  [feed-forward](feedforward.md). `Homodyne` is single-mode; a shaped local oscillator comes with
  S13.
- **The ledger stops at a measurement.** A program that measures returns `ledger=None`.
- **Cutoff.** The Fock backend warns with `CutoffWarning` when the highest level is populated
  above `cutoff_tol`. A squeezed vacuum of 8.7 dB needs about 60 levels for $10^{-8}$.
- **Sampled heterodyne** is not supported by the Fock backend.
- **Composition order** is left to right in time, as MrMustard's `>>`; programs are immutable,
  unlike MrMustard circuits. The Gaussian backend agrees with the same circuits in MrMustard and
  with qttlind to $10^{-11}$; the Fock backend agrees with The Walrus' and MrMustard's Fock
  conversions up to the truncation error (`docs/design/equivalence.md`, "S09").
