# Conventions and units

## The physics

For $M$ modes the quadratures are $x_j = (a_j + a_j^\dagger)/\sqrt2$ and
$p_j = (a_j - a_j^\dagger)/(i\sqrt2)$, so $[x_j, p_k] = i\delta_{jk}$: $\hbar = 1$ and each
quadrature of the vacuum has variance $1/2$. They are ordered "xxpp",

$$
r = (x_1, \dots, x_M, p_1, \dots, p_M), \qquad [r_i, r_j] = i\,\Omega_{ij}, \qquad
\Omega = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}.
$$

A state has a mean $d = \langle r \rangle$ and a covariance
$V_{ij} = \tfrac12\langle\{\Delta r_i, \Delta r_j\}\rangle$; physical covariances satisfy
$V + \tfrac{i}{2}\Omega \ge 0$. A Gaussian unitary with $U^\dagger a U = A a + B a^\dagger$ acts as
$d \to S d$, $V \to S V S^{\mathsf T}$ with

$$
S = \begin{pmatrix} \operatorname{Re}(A + B) & -\operatorname{Im}(A - B) \\
                    \operatorname{Im}(A + B) & \operatorname{Re}(A - B) \end{pmatrix},
\qquad S\,\Omega\,S^{\mathsf T} = \Omega .
$$

Noise levels are quoted in three ways: the internal variance (vacuum $1/2$), shot-noise units
(vacuum 1) and decibels, $10\log_{10}(2V)$. A pure squeezed vacuum of parameter $r$ is at
$-20\log_{10}(e)\,r \approx -8.686\,r$ dB.

## In qassian

`qassian.core.conventions` states every rule as a function, and `CONVENTIONS.md` is the normative
text. `qassian.core.units` holds SI scale factors and the conversions of laboratory units; the
hardware layer takes SI values only (seconds, metres, hertz, rad/s).

| Function | Meaning |
| --- | --- |
| `omega(M)`, `mode_indices(modes, M)` | the symplectic form; positions `[x_k…, p_k…]` of a set of modes |
| `symplectic_from_bogoliubov(A, B)` | the matrix $S$ above |
| `rotation`, `squeezing`, `beamsplitter`, `two_mode_squeezing`, `interferometer`, `cz`, `cx`, `shear`, `fourier` | the gate table |
| `to_snu`, `db_from_variance`, `db_from_r`, `convert_hbar`, `to_xpxp` | units and orderings |

## Examples

```python
import math

import numpy as np

from qassian.core import conventions as cv
from qassian.core import units as u

# S(r, 0) squeezes x: diag(exp(-r), exp(r)); it is symplectic
S = cv.squeezing(0.5)
assert np.allclose(S, np.diag([math.exp(-0.5), math.exp(0.5)]), rtol=0, atol=1e-12)
assert cv.is_symplectic(S)

# the squeezing angle turns at half the phase: S(r, pi) squeezes p
assert np.allclose(cv.squeezing(0.5, math.pi), np.diag([math.exp(0.5), math.exp(-0.5)]), rtol=0, atol=1e-12)

# three units for the same variance: internal, shot-noise units, decibels
v = 0.5 * math.exp(-2 * 0.5)
assert math.isclose(cv.to_snu(v), math.exp(-1.0))
assert math.isclose(cv.db_from_variance(v), -cv.db_from_r(0.5))
assert math.isclose(cv.db_from_r(1.0), 20 / math.log(10))  # 8.686 dB per neper

# a covariance from a library that uses hbar = 2 is twice ours
mean, cov = cv.convert_hbar(np.zeros(2), np.eye(2), hbar_from=2.0, hbar_to=1.0)
assert np.allclose(cov, np.eye(2) / 2, rtol=0, atol=1e-12)

# laboratory units: a 2 nm bandwidth at 397.5 nm, and 0.2 dB/cm as an attenuation coefficient
assert math.isclose(u.angular_bandwidth(2 * u.NM, 397.5 * u.NM) / 1e12, 23.8427, rel_tol=1e-5)
assert math.isclose(u.attenuation_from_db_per_cm(0.2), 4.60517, rel_tol=1e-6)
```

## Pitfalls and comparison with other libraries

- **ħ.** The Walrus, Strawberry Fields and MrMustard use $\hbar = 2$ (vacuum $V = I$); so do several
  papers. Covariances differ by a factor two, means by $\sqrt2$; symplectic matrices are the same.
- **Ordering.** xxpp here and in those libraries; `to_xpxp` / `from_xpxp` convert to
  $(x_1, p_1, x_2, p_2, \dots)$.
- **Two-mode squeezing.** `S2(r, φ)` here is `S2(r, φ + π)` in The Walrus and MrMustard.
- **Fourier gate.** `F = R(π/2)`, the MBQC convention; qttlind's `F` is its inverse.
- **Fock spaces.** Mode 0 is the most significant factor of the Kronecker product.
- **Widths.** A spectral width is always the intensity full width at half maximum.
