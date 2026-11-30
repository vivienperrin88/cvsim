# Feed-forward

## The idea

In measurement-based computing the measurement *is* the gate: measuring one mode of an entangled
state transforms the others, and the outcome decides how. Conditioning on an outcome $m$ displaces
the remaining modes by an amount linear in $m$ (guide page [measurements](measurements.md)), so a
correction that depends on $m$ is needed to make the result deterministic. This is feed-forward:
a later operation whose parameter is a function of earlier outcomes.

The standard example is the teleportation of a mode through a two-mode squeezed vacuum (Braunstein
and Kimble, Phys. Rev. Lett. 80, 869, 1998; citation from memory). The input and one half of the
pair meet on a balanced beam splitter; $x$ is measured on one output ($u$) and $p$ on the other
($v$); the other half of the pair receives the shifts

$$
x \to x + g\sqrt2\,u, \qquad p \to p + g\sqrt2\,v .
$$

With the gain $g = 1$ the output is the input plus noise $e^{-2r}$ on each quadrature, on average
over the outcomes, and tends to the input as $r \to \infty$. With $g = \tanh r$ a coherent input
$|\alpha\rangle$ leaves exactly $|\tanh(r)\,\alpha\rangle$, *whatever the outcomes*. Both results are
derived in the guide book, in qassian's conventions.

Corrections are written as quadrature shifts, $X(s) = e^{-isp}$ ($x \to x + s$) and
$Z(t) = e^{itx}$ ($p \to p + t$), so that a gain read in a paper is the coefficient of the
expression, without the factor $\sqrt2$ that the amplitude of $D(\alpha)$ would bring
($D(\alpha)$ shifts $x$ by $\sqrt2\,\mathrm{Re}\,\alpha$).

## In qassian

- A measurement gets a `label`: `op("Homodyne", 1, label="u")`.
- `ref("u")` is its outcome. Arithmetic with numbers and other references builds a polynomial
  (`Poly`) with real coefficients: `0.5 * ref("u") - ref("v") ** 2 + 1`.
- A polynomial may stand for the real parameters of gates and for the angle `phi` of a homodyne
  measurement, the parameters each operation lists in `SPECS[name].controlled`. Preparations,
  channels, detector parameters, `D(α)` and matrices cannot depend on outcomes.
- What an outcome contributes: homodyne, the measured quadrature (ħ = 1, already divided by
  $\sqrt\eta$ for a detector of efficiency $\eta$); heterodyne, one of its quadratures,
  `ref("h", "x")` $= \sqrt2\,\mathrm{Re}\,\alpha$ or `ref("h", "p")` $= \sqrt2\,\mathrm{Im}\,\alpha$;
  photon counting, the count; a threshold detector, the click (0 or 1).
- A program checks at construction that each reference points to an earlier measurement, and
  reports `labels`, `has_feedforward` and `feedforward_is_affine` (every expression affine and acting
  on `X` or `Z`, the feed-forward of Gaussian measurement-based computing).
- Every backend evaluates the expressions shot by shot, just before the operation runs.
  `Result.outcome(label)` returns a labelled outcome.
- Expressions are polynomials, not only affine maps, so that non-Gaussian patterns can be written
  (decision D18): with a cubic phase in a measurement, corrections become quadratic in earlier
  outcomes.

## Examples

```python
import math

import numpy as np

from qassian import backends, ir
from qassian.gaussian import GaussianState

r, alpha = 0.6, 0.5 + 0.2j


def teleport(gain, u=None, v=None):
    return (
        ir.Program(["input", "alice", "bob"])
        >> ir.op("Coherent", 0, alpha=alpha)
        >> ir.op("S2", (1, 2), r=r)
        >> ir.op("BS", (0, 1), theta=math.pi / 4)
        >> ir.op("Homodyne", 1, phi=0.0, outcome=u, label="u")
        >> ir.op("Homodyne", 0, phi=math.pi / 2, outcome=v, label="v")
        >> ir.op("X", 2, s=gain * math.sqrt(2) * ir.ref("u"))
        >> ir.op("Z", 2, t=gain * math.sqrt(2) * ir.ref("v"))
    )


program = teleport(math.tanh(r))
assert program.labels == ("u", "v") and program.feedforward_is_affine

# gain tanh r: the output is |tanh(r) alpha> for every outcome, sampled or post-selected
expected = GaussianState.coherent(math.tanh(r) * alpha)
rng = np.random.default_rng(7)
for _ in range(3):
    result = backends.run(program, rng=rng)
    assert result.state.isclose(expected, 1e-12)
assert backends.run(teleport(math.tanh(r), 0.3, -1.2)).state.isclose(expected, 1e-12)

# programs with feed-forward survive JSON (schema qassian.ir/2)
assert ir.Program.from_json(program.to_json()) == program
```

An adaptive measurement: the angle of the second homodyne is a quadratic function of the first
outcome, and the result is the one obtained by chaining the measurements by hand.

```python
from qassian.gaussian import measure

m = ir.ref("m")
adaptive = (
    ir.Program(2)
    >> ir.op("S2", (0, 1), r=0.5)
    >> ir.op("Homodyne", 0, outcome=0.8, label="m")
    >> ir.op("Homodyne", 1, phi=0.2 + 0.4 * m - 0.3 * m**2, outcome=-0.35)
)
assert not adaptive.feedforward_is_affine  # quadratic, and not a shift
phi = 0.2 + 0.4 * 0.8 - 0.3 * 0.8**2
first = measure.homodyne(GaussianState.two_mode_squeezed(0.5), 0, 0.0, outcome=0.8)
second = measure.homodyne(first.state, 0, phi, outcome=-0.35)
assert math.isclose(backends.run(adaptive).outcomes[1].density, second.density, rel_tol=1e-12)
```

## Pitfalls and comparison with other libraries

- **Shift, not amplitude.** `X(s)` shifts $x$ by $s$; `D(α)` by $\sqrt2\,\mathrm{Re}\,\alpha$. A
  correction copied from a paper into `D` is wrong by $\sqrt2$, which is why `D` cannot take an
  expression.
- **Heterodyne outcomes have two values.** `ref("h")` alone is refused after a heterodyne; use
  `ref("h", "x")` or `ref("h", "p")`. They are $\sqrt2$ times the real and imaginary parts of the
  reported $\alpha$.
- **Detector efficiency** is already taken out of a homodyne outcome (divided by $\sqrt\eta$), so a
  gain does not need to include it.
- **Outcome independence is a property of the gain.** Unit-gain teleportation is independent of
  the outcomes only as $r \to \infty$; at finite squeezing the conditional mean still depends on
  them. The gain $\tanh r$ makes coherent states exactly independent, at the price of attenuation.
- **The noise ledger** of the backend stops at the first measurement; the exact Gaussian map of a
  whole program with affine feed-forward, with its noise attributed step by step, is
  `gaussian.maps.program_map` ([circuits](circuits.md)).
- **Other libraries.** MrMustard 0.7.3, The Walrus and qttlind condition a state on a given outcome
  but have no feed-forward. The comparison with MrMustard is made at fixed outcomes, the correction
  applied by hand, and agrees to $O(e^{-2r})$ of its finite homodyne squeezing
  (`docs/design/equivalence.md`, "S12").
