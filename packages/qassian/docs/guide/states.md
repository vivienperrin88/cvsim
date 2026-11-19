# Gaussian states

## The physics

A Gaussian state has a Gaussian Wigner function,

$$
W(r) = \frac{\exp\!\big(-\tfrac12 (r - d)^{\mathsf T} V^{-1} (r - d)\big)}{(2\pi)^M \sqrt{\det V}},
$$

and is fully described by its mean $d$ and covariance $V$. Williamson's theorem writes
$V = S\,\mathrm{diag}(\nu, \nu)\,S^{\mathsf T}$ with $S$ symplectic; the symplectic eigenvalues
$\nu_k \ge 1/2$ are the thermal occupations of the normal modes, $\nu_k = \bar n_k + 1/2$, and the
state is pure when all equal $1/2$. Every figure of merit follows from them:

- purity $\operatorname{Tr}\rho^2 = 1 / (2^M \sqrt{\det V})$;
- entropy $\sum_k g(\nu_k)$, $g(\nu) = (\nu + \tfrac12)\ln(\nu + \tfrac12) - (\nu - \tfrac12)\ln(\nu - \tfrac12)$;
- logarithmic negativity $E_N = \sum_k \max(0, -\log_2 2\tilde\nu_k)$, with $\tilde\nu$ the symplectic
  eigenvalues after flipping the momenta of one side.

## In qassian

`qassian.gaussian.GaussianState(mean, cov)` is an immutable value: its arrays are read-only and
every operation returns a new state. Construction checks the uncertainty principle and raises
`PhysicalityError` otherwise.

| | |
| --- | --- |
| constructors | `vacuum`, `coherent`, `thermal`, `squeezed`, `two_mode_squeezed`, `from_symplectic`, `product`, `from_hbar`, `from_xpxp` |
| structure | `reduce(modes)` (partial trace, in the order listed), `tensor`, `isclose` |
| figures of merit | `purity`, `entropy`, `symplectic_eigenvalues`, `mean_photons`, `photon_covariance`, `fidelity`, `overlap`, `log_negativity`, `vacuum_probability` |
| phase space | `wigner(points)`, `wigner_grid(x, p, mode)` |

## Examples

```python
import math

import numpy as np

from qassian.errors import PhysicalityError
from qassian.gaussian import GaussianState

r = 0.5
state = GaussianState.squeezed(r)
assert np.allclose(np.diag(state.cov), [math.exp(-2 * r) / 2, math.exp(2 * r) / 2], rtol=0, atol=1e-12)
assert state.is_pure()
assert math.isclose(state.mean_photons()[0], math.sinh(r) ** 2)

# a thermal state: purity 1 / (2 nbar + 1), entropy g(nbar + 1/2)
thermal = GaussianState.thermal(1.0)
assert math.isclose(thermal.purity(), 1 / 3)
assert math.isclose(thermal.entropy(), 2 * math.log(2))  # nats

# a two-mode squeezed vacuum: each half is thermal, the pair holds 2r / ln 2 ebits
epr = GaussianState.two_mode_squeezed(r)
assert math.isclose(epr.reduce([0]).mean_photons()[0], math.sinh(r) ** 2)
assert math.isclose(epr.log_negativity([0]), 2 * r / math.log(2))

# fidelity is the squared Uhlmann fidelity: |<alpha|beta>|^2 = exp(-|alpha - beta|^2)
a, b = GaussianState.coherent(0.3), GaussianState.coherent(0.3 + 0.4j)
assert math.isclose(a.fidelity(b), math.exp(-0.16))

# an unphysical covariance is refused
try:
    GaussianState(np.zeros(2), 0.4 * np.eye(2))
except PhysicalityError:
    pass
else:
    raise AssertionError("a variance below the vacuum in both quadratures must be refused")
```

## Pitfalls and comparison with other libraries

- **Fidelity** is the *squared* Uhlmann fidelity, as in The Walrus and MrMustard. Pure modes are
  removed exactly before the closed form for mixed states is used, which keeps 11 digits where the
  bare formula loses half of them.
- **Units of information.** `entropy` is in nats and `log_negativity` in bits by default (both take
  `base=`). The Walrus returns the negativity in nats.
- **`reduce` reorders.** `reduce([1, 0])` swaps the modes. The Walrus' `reduced_gaussian` returns
  the state unchanged when every mode is listed.
- **MrMustard 0.7.3** returns wrong symplectic eigenvalues, hence wrong entropies and negativities,
  for many multimode states, and a wrong photon-number covariance for displaced correlated modes.
  Both are pinned by tests (`docs/design/equivalence.md`, "Upstream issues found").
- A covariance estimated from data can be slightly unphysical:
  `qassian.core.linalg.nearest_physical_covariance` repairs it by adding the least noise in its
  symplectic basis.
