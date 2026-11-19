# Measurements

## The physics

Every Gaussian measurement follows one model. A measurement on modes $A$ records
$y = L\,r_A + \xi$ with $\xi \sim \mathcal N(0, N)$. The outcome is Gaussian with mean
$\mu = L d_A$ and covariance $\Sigma = L V_A L^{\mathsf T} + N$, and the other modes $B$ are left in
the Gaussian state

$$
V_B' = V_B - K \Sigma K^{\mathsf T}, \qquad d_B' = d_B + K (y - \mu), \qquad
K = V_{BA} L^{\mathsf T} \Sigma^{-1} .
$$

The conditional covariance does not depend on the outcome; the outcome only displaces the
remaining modes, linearly. This displacement is what feed-forward corrects.

- **Homodyne** of $x_\varphi = \cos\varphi\,x + \sin\varphi\,p$: $L = (\cos\varphi, \sin\varphi)$,
  ideal $N = 0$.
- **Heterodyne**: $L = I$, ideal $N = I/2$; the outcome is $\alpha = (y_x + i y_p)/\sqrt2$.
- **Detector.** Efficiency $\eta$ and electronic noise $v_\text{el}$ (shot-noise units) are loss and
  added noise before an ideal detector, with the outcome rescaled by $1/\sqrt\eta$. A homodyne
  then adds the variance $(1 - \eta + v_\text{el})/(2\eta)$.
- **Shaped local oscillator.** The measured mode is $b = \sum_j \overline{f_j}\,a_j$ for a unit
  vector $f$: the detector reads whatever mode its local oscillator has.

## In qassian

`qassian.gaussian.measure`: `general_dyne`, `homodyne`, `heterodyne`, `homodyne_lo`,
`homodyne_noise`, `homodyne_density`, `sample_homodyne`. Each measurement takes exactly one of
`outcome=` (post-selection) and `rng=` (sampling) and returns a `MeasurementResult` with the
outcome, its probability density, the conditional `state` of the unmeasured modes and, for
`homodyne_lo`, the mode functions of those modes. Measured modes are consumed.
In a program, the operation `HomodyneLO` measures the same shaped mode but consumes all the
modes it spans, as one detector does ([programs and backends](programs.md)).

## Examples

```python
import math

import numpy as np

from qassian.gaussian import GaussianState, measure

r, q = 0.8, 0.3
epr = GaussianState.two_mode_squeezed(r)

# ideal homodyne of x on mode 1, post-selected on q: mode 0 is squeezed and displaced
res = measure.homodyne(epr, mode=1, phi=0.0, outcome=q)
assert math.isclose(res.state.cov[0, 0], 1 / (2 * math.cosh(2 * r)))
assert math.isclose(res.state.mean[0], -math.tanh(2 * r) * q)
assert res.state.is_pure()

# a detector with 90 % efficiency and 1 % electronic noise conditions less
added = measure.homodyne_noise(efficiency=0.9, electronic=0.01)
assert math.isclose(added, (1 - 0.9 + 0.01) / (2 * 0.9))
noisy = measure.homodyne(epr, mode=1, efficiency=0.9, electronic=0.01, outcome=q)
assert noisy.state.cov[0, 0] > res.state.cov[0, 0]

# heterodyne of a coherent state: the density per d2(alpha) is the Husimi function
het = measure.heterodyne(GaussianState.coherent(0.5), outcome=0.5)
assert math.isclose(het.density, 1 / math.pi)

# a local oscillator in the mode (a0 + a1)/sqrt(2) of two equally squeezed modes
state = GaussianState.squeezed([0.5, 0.5])
lo = np.array([1.0, 1.0]) / math.sqrt(2)
shaped = measure.homodyne_lo(state, lo, phi=0.0, outcome=0.0)
assert math.isclose(shaped.cov[0, 0], math.exp(-1.0) / 2)  # that mode is squeezed as well

# sampling: 20 000 shots reproduce the variance within 5 standard errors
shots = measure.sample_homodyne(state, [0], 0.0, 20_000, np.random.default_rng(3))
exact = math.exp(-1.0) / 2
assert abs(shots.var() - exact) < 5 * exact * math.sqrt(2 / 20_000)
```

## Pitfalls and comparison with other libraries

- **Rescaled outcomes.** With `efficiency < 1` the outcome estimates the quadrature at the
  detector input: it is comparable with an ideal detector's, only noisier.
- **Densities.** Homodyne: per unit of $x_\varphi$ with $\hbar = 1$. Heterodyne: per $d^2\alpha$;
  MrMustard reports $\langle\alpha|\rho|\alpha\rangle$, which is $\pi$ times larger.
- **MrMustard's homodyne** is a projection on a finitely squeezed state ($r = 10$) and its outcome
  is $\sqrt\hbar\,x_\varphi$; the conditioning agrees to $O(e^{-20})$. Its `detector << state`
  syntax fails in 0.7.3 (`detector.primal(state)` works). The Walrus has no measurement of this
  kind.
- **Mode mismatch** is not modelled by `homodyne_lo` (the local oscillator must have unit norm);
  lump it in the efficiency until the pulse-shaper model exists.
- **Singular outcomes.** An infinitely squeezed quadrature has no density; the measurement is
  refused.
