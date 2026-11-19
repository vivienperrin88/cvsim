# Gates and symplectic tools

## The physics

Gates applied in the order $g_1, g_2, \dots$ compose as $S = \cdots S_2 S_1$. Three results
organise everything else.

- **Bloch–Messiah.** Any symplectic matrix is $S = O_1\,\mathrm{diag}(e^{-r}, e^{r})\,O_2$ with
  $O_1$, $O_2$ orthogonal symplectic: an interferometer, one squeezer per mode, an interferometer.
  The columns of the unitary of $O_1$ are the *supermodes*.
- **Preparation.** With Williamson's form, any Gaussian state is a displacement, an interferometer
  $U_1$, squeezers, an interferometer $U_2$, applied to thermal modes.
- **Clements.** Any $N \times N$ unitary is a rectangular mesh of $N(N-1)/2$ cells
  $T(\theta, \phi) = BS(\theta, 0)\,R(\phi)$ of depth $N$, and one phase per mode.

A *change of mode basis* is not a gate. For new modes $b_k = \sum_j \overline{U_{jk}}\,a_j$ (column
$k$ of $U$ is the mode function of $b_k$) the moments become $d' = S(U)^{\mathsf T} d$,
$V' = S(U)^{\mathsf T} V S(U)$.

## In qassian

| Module | Content |
| --- | --- |
| `qassian.gaussian.ops` | gates applied to states: `displace`, `rotate`, `squeeze`, `beamsplitter`, `two_mode_squeeze`, `interferometer`, `cz`, `cx`, `shear`, `fourier`, `apply_symplectic` |
| `qassian.gaussian.symplectic` | matrices and constructions: `from_hamiltonian`, `clements`, `preparation`, `change_basis`, `is_passive`, `unitary_from_passive`, `random_interferometer`, `random_symplectic` |
| `qassian.core.linalg` | `williamson`, `bloch_messiah`, `takagi`, `symplectic_eigenvalues`, `nearest_physical_covariance` |

Decompositions return their degeneracy `groups` and have a fixed gauge: inside a group of equal
values the basis is rotated to be closest to a reference (the input modes by default), so results
do not depend on what LAPACK returns.

## Examples

```python
import math

import numpy as np

from qassian.core import linalg
from qassian.gaussian import GaussianState, ops
from qassian.gaussian import symplectic as sy

# two orthogonally squeezed modes on a balanced beam splitter make an EPR pair
r = 0.6
pair = ops.beamsplitter(GaussianState.squeezed([r, r], [0.0, math.pi]), math.pi / 4)
assert math.isclose(pair.log_negativity([0]), 2 * r / math.log(2))

# its Bloch-Messiah form recovers the two squeezers
recipe = sy.preparation(pair)
assert np.allclose(recipe.r, [r, r], rtol=0, atol=1e-12)
assert recipe.state().isclose(pair, atol=1e-9)

# the same state in the basis of its supermodes is a product of squeezed states
product = sy.change_basis(pair, recipe.U1)
assert math.isclose(product.log_negativity([0]), 0.0, abs_tol=1e-9)

# a quadratic Hamiltonian: H = -I generates the rotation R(t)
assert np.allclose(sy.from_hamiltonian(-np.eye(2), 0.3), sy.rotation(0.3), rtol=0, atol=1e-12)

# an interferometer as a Clements mesh
U = sy.random_interferometer(np.random.default_rng(1), 4)
mesh = sy.clements(U)
assert len(mesh.cells) == 6 and mesh.depth() == 4
assert np.allclose(mesh.unitary(), U, rtol=0, atol=1e-12)

# Williamson: the symplectic eigenvalues of a lossy squeezed state
nu = linalg.symplectic_eigenvalues(np.diag([0.3, 1.2]))
assert math.isclose(nu[0], math.sqrt(0.3 * 1.2))
```

## Pitfalls and comparison with other libraries

- **Gate or basis change.** `ops.interferometer(state, U)` applies $a_j \to \sum_k U_{jk} a_k$;
  `change_basis(state, U)` re-expresses the state in modes whose functions are the columns of `U`.
  They are inverse to each other.
- **Ordering of Bloch–Messiah.** qassian puts the squeezed quadratures first,
  $\mathrm{diag}(e^{-r}, e^{r})$, $r$ descending; The Walrus and Strawberry Fields return
  $\mathrm{diag}(e^{r}, e^{-r})$.
- **Gauge.** In The Walrus and Strawberry Fields the factors inside a degenerate group are whatever
  LAPACK returns. Compare invariants ($\nu$, $r$, the reconstructed matrix), never the factors
  entry by entry. MrMustard has no decomposition of its own.
- **Two-mode squeezing** differs by $\pi$ in the phase from The Walrus and MrMustard.
