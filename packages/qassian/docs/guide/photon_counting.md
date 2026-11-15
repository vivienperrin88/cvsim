# Photon counting

## The physics

Counting photons on a Gaussian state leaves the other modes in a non-Gaussian state. Everything
is still computed from the covariance. With $\beta$ and $\sigma$ the mean and covariance in the
basis $(a, a^\dagger)$, $Q = \sigma + I/2$, $X = \begin{pmatrix} 0 & I \\ I & 0 \end{pmatrix}$,
$A = X(I - Q^{-1})$, $\gamma = X Q^{-1} \beta$ and $T = e^{-\frac12 \beta^\dagger Q^{-1} \beta}/\sqrt{\det Q}$,

$$
\langle n | \rho | m \rangle = T\,\frac{\operatorname{lhaf}\big(A_{(m \oplus n)};\, \gamma_{(m \oplus n)}\big)}{\sqrt{n!\,m!}},
$$

where the loop hafnian sums over all pairings of the indices, an index being allowed to pair with
itself. The cost grows exponentially with the number of photons, not with the number of modes.

Click detectors only tell "no photon" from "some". The probability that exactly the detectors of
a set $S$ click is an inclusion–exclusion over vacuum probabilities,
$\sum_{Z \subseteq S} (-1)^{|Z|} p_0(S^c \cup Z)$.

Detectors: an efficiency $\eta$ is loss before an ideal detector; dark counts of a
number-resolving detector are Poissonian and add to the count; a click detector fires with
probability $p_\text{dark}$ without light.

## In qassian

| | |
| --- | --- |
| `qassian.core.hafnian` | `permanent`, `hafnian` (power traces, or `method="recursive"`), `loop_hafnian`, `torontonian` |
| `qassian.gaussian.photon` | `fock_density_matrix(state, cutoff)`, `pattern_probability`, `pnr_distribution`, `click_probability`, `click_distribution`, `herald` |

`herald(state, modes, pattern, cutoff, efficiency, dark_counts)` returns the probability of the
pattern and the normalised density matrix of the other modes in the Fock basis (mode 0 most
significant, the layout of the Fock backend).

## Examples

```python
import math

import numpy as np

from qassian.core import hafnian as hf
from qassian.gaussian import GaussianState, photon

# hafnian of the all-ones 4 x 4 matrix: the 3 perfect matchings of 4 points
ones = np.ones((4, 4))
assert math.isclose(hf.hafnian(ones), 3.0)
assert math.isclose(hf.hafnian(ones, method="recursive"), 3.0)
assert math.isclose(hf.permanent(np.ones((3, 3))), 6.0)

# a squeezed vacuum only holds even photon numbers
r = 0.5
p = photon.pnr_distribution(GaussianState.squeezed(r), [0], cutoff=8)
assert math.isclose(p[0], 1 / math.cosh(r))
assert math.isclose(p[2], math.tanh(r) ** 2 / (2 * math.cosh(r)))
assert abs(p[1]) < 1e-14

# heralded single photon from a two-mode squeezed vacuum
lam2 = math.tanh(r) ** 2
epr = GaussianState.two_mode_squeezed(r)
ideal = photon.herald(epr, modes=[1], pattern=[1], cutoff=25)
assert math.isclose(ideal.probability, (1 - lam2) * lam2)
assert math.isclose(ideal.dm[1, 1].real, 1.0)

# with a detector of efficiency 0.6 the herald is more frequent and the photon less pure
real = photon.herald(epr, modes=[1], pattern=[1], cutoff=25, efficiency=0.6)
assert math.isclose(real.probability, 0.6 * lam2 * (1 - lam2) / (1 - 0.4 * lam2) ** 2)
assert math.isclose(real.dm[1, 1].real, (1 - 0.4 * lam2) ** 2)

# click detectors on both halves always fire together
assert math.isclose(photon.click_probability(epr, [1, 1]), lam2)
assert math.isclose(photon.click_probability(epr, [1, 0]), 0.0, abs_tol=1e-14)
```

## Pitfalls and comparison with other libraries

- **Truncation.** Distributions cover counts `0..cutoff−1`; their sum misses the population above.
  Reduce the state to the modes that matter before converting to the Fock basis: the density
  matrix has `cutoff**(2M)` entries.
- **Layout.** `fock_density_matrix` is $(n_1 n_2 \dots) \times (m_1 m_2 \dots)$; The Walrus'
  `density_matrix` is a tensor with axes $(n_1, m_1, n_2, m_2, \dots)$.
- **Agreement.** Hafnians, pattern and click probabilities and Fock matrices agree with The Walrus
  and qttlind to $10^{-12}$; detector models agree with MrMustard's `PNRDetector` to $10^{-9}$.
- **MrMustard 0.7.3.** `ThresholdDetector` with dark clicks is wrong for $n \ge 1$ photons, and
  `PNRDetector` only works with the TensorFlow backend; both are pinned by tests.
