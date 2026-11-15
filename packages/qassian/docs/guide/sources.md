# Sources

## The physics

A pulsed pump in a $\chi^{(2)}$ crystal creates photon pairs at detunings $\Omega_s$, $\Omega_i$
from the degenerate frequency, with the joint spectral amplitude

$$
f(\Omega_s, \Omega_i) = \alpha(\Omega_s + \Omega_i)\,\phi(\Omega_s, \Omega_i), \qquad
\phi = \operatorname{sinc}\!\Big(\frac{\Delta k L}{2}\Big) e^{i \Delta k L / 2},
$$

$$
\Delta k L = \tau\,\Omega_+ + \tfrac12 \beta_p \Omega_+^2 - \tfrac12 \beta_s (\Omega_s^2 + \Omega_i^2),
\qquad \Omega_+ = \Omega_s + \Omega_i ,
$$

with $\tau$ the group-delay mismatch (s) and $\beta_p$, $\beta_s$ the group-delay dispersions of
pump and signal (s²). On a frequency grid the amplitude is a complex symmetric matrix $J$, and its
Takagi factorisation $J = U\,\mathrm{diag}(s)\,U^{\mathsf T}$ gives the **supermodes** (columns of
$U$) and the Schmidt coefficients $s_k$; the effective number of modes is $K = 1/\sum_k s_k^4$.
Each supermode is squeezed independently, $r_k = r_0\,s_k / s_0$.

- **Synchronously pumped OPO**, below threshold, pump $\sigma = \sqrt{P/P_\text{thr}}$,
  $\sigma_k = \sigma s_k / s_0$, cavity half linewidth $\gamma$, escape efficiency $\eta$:
  $S_\mp(\Omega) = 1 \mp \eta\,4\sigma_k / \big((1 \pm \sigma_k)^2 + (\Omega/\gamma)^2\big)$
  in shot-noise units. This is exactly a pure squeezed state followed by a loss $\eta$.
- **Single-pass waveguide** with loss $\kappa$ distributed along the length $\ell$: the gate
  $S(r)$ followed by a channel with $X = e^{-\kappa\ell/2} I$ and
  $Y = \frac{\kappa\ell}{2}\,\mathrm{diag}\Big(\frac{1 - e^{-(2r + \kappa\ell)}}{2r + \kappa\ell},
  \frac{e^{2r - \kappa\ell} - 1}{2r - \kappa\ell}\Big)$. Distributed loss costs less squeezing than
  the same loss after the guide.
- **Excess antisqueezing**: added noise on the antisqueezed quadrature, or pulse-to-pulse gain
  fluctuations kept through their exact second moments.

## In qassian

`qassian.hardware.jsa`: `Pump.gaussian(fwhm, chirp)` / `Pump.sampled`, `PhaseMatching.sinc` /
`.gaussian(gvm, gvd_signal, gvd_pump)`, `FrequencyGrid.auto`, `supermodes(pump, phase_matching)`.
`qassian.hardware.sources`: `SPOPO`, `SPOPO.from_cavity`, `Waveguide`; `.output(...)` returns a
`SourceOutput` with the `state` of the kept supermodes, its noise `ledger`, `quadrature_db()` and
`in_pixel_basis()`. `qassian.hardware.excess`: `ExcessNoise`, `calibrate`.

## Examples

```python
import math

import numpy as np

from qassian.core import units as u
from qassian.hardware import excess, jsa, sources

# a 2 nm pump at 397.5 nm and a crystal given by its dispersion
pump = jsa.Pump.gaussian(u.angular_bandwidth(2 * u.NM, 397.5 * u.NM))
crystal = jsa.PhaseMatching.sinc(gvm=400 * u.FS, gvd_signal=300 * u.FS**2, gvd_pump=400 * u.FS**2)
modes = jsa.supermodes(pump, crystal)
assert math.isclose(float(np.sum(modes.coefficients**2)), 1.0)
assert abs(modes.schmidt_number - 21.71) < 0.01

# an SPOPO at half the threshold amplitude, read at the 1 MHz sideband
opo = sources.SPOPO.from_cavity(modes, repetition_rate=76 * u.MHZ, transmission=0.20, loss=0.01, pump=0.5)
out = opo.output()
squeezed_db, antisqueezed_db = out.quadrature_db()
x = u.angular(1 * u.MHZ) / opo.linewidth
eta = opo.escape_efficiency
assert math.isclose(10 ** (squeezed_db[0] / 10), 1 - eta * 2.0 / (1.5**2 + x**2))
assert [row.label for row in out.ledger.budget(mode=0)] == ["signal", "OPO escape"]

# a 10 mm waveguide with 0.2 dB/cm: the loss along the guide costs less than its transmissivity
guide = sources.Waveguide(modes, length=10 * u.MM, loss_db_per_cm=0.2, r0=1.0, output_coupling=0.9)
assert guide.effective_transmissivity()[0] > guide.propagation_transmissivity
labels = [c.component for c in guide.output().ledger.contributions]
assert labels == ["waveguide propagation loss", "waveguide output coupling"]

# reading a measurement of -3 dB / +6 dB under pure loss
fit = excess.calibrate(squeezing_db=-3.0, antisqueezing_db=6.0)
v_minus, v_plus = 10**-0.3, 10**0.6
assert math.isclose(math.exp(2 * fit.r), (v_plus - 1) / (1 - v_minus))
assert math.isclose(fit.efficiency, (v_plus - 1) * (1 - v_minus) / (v_plus + v_minus - 2))
```

## Pitfalls and comparison with other libraries

- **Units.** SI everywhere: build values with `units.NM`, `units.FS`, `units.MHZ`. Spectral widths
  are intensity FWHM; cavity linewidths are half widths in rad/s.
- **The signal dispersion `gvd_signal` must be non-zero**, or the bandwidth is unbounded.
- **Only degenerate type-0/I** down-conversion (a symmetric JSA); type II is refused.
- **Validity.** Undepleted pump, no time-ordering corrections, frequency-flat loss, one analysis
  frequency for the OPO, below threshold. The squeezing `r0` of a waveguide is an input.
- **Warnings.** `ApproximationWarning` when the grid does not contain or resolve the JSA, and for
  gain fluctuations.
- **Other libraries** have no source model. The output states are rebuilt with the gates of
  qttlind, The Walrus and MrMustard for comparison (waveguide as a product of thin slices), and the
  models themselves are checked against Langevin and Lyapunov oracles
  (`docs/design/equivalence.md`, "S11").
