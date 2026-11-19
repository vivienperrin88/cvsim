# Channels and the noise ledger

## The physics

A Gaussian channel acts on the moments as $d \to X d + c$, $V \to X V X^{\mathsf T} + Y$. It is
completely positive when

$$
Y + \tfrac{i}{2}\big(\Omega - X \Omega X^{\mathsf T}\big) \ge 0 .
$$

Loss of transmissivity $\eta$ into a bath of $\bar n$ photons has $X = \sqrt\eta\,I$,
$Y = (1 - \eta)(\bar n + \tfrac12) I$. In shot-noise units, with a vacuum bath,
$V_\text{out} = \eta V_\text{in} + 1 - \eta$: squeezing can never be measured below $1 - \eta$.

For a chain of steps, each a linear map $\mathcal L_k$ adding $Y_k$,

$$
V_\text{out} = \underbrace{\mathcal L_n \cdots \mathcal L_1 (V_\text{in})}_{\text{signal}}
 + \sum_k \underbrace{\mathcal L_n \cdots \mathcal L_{k+1} (Y_k)}_{C_k} .
$$

$C_k$ is the noise of step $k$ carried forward to the output. This decomposition is exact, and
it is what the noise ledger records. Variances add. Decibels do not: "how many dB does this
component cost" has only a what-if answer, obtained by replaying the chain without it.

## In qassian

`qassian.gaussian.GaussianChannel(X, Y, c)` checks complete positivity. Constructors: `loss`,
`amplifier`, `additive_noise`, `from_transfer` (lossy linear optics), `from_ancilla` (any Gaussian
dilation), `from_symplectic`. `a.then(b)` composes, `channel.apply(state, modes)` applies.

`qassian.gaussian.NoiseLedger.start(state)` followed by `.gate(...)`, `.channel(channel, modes,
component, kind)` and `.phase_diffusion(sigma, mode, component)` builds a chain. It is read with
`.state`, `.signal`, `.contributions`, `.budget(mode, phi)`, `.by("component" | "kind")`,
`.transmissivities()` and `.db_recovered(component)`.

Phase diffusion is not a Gaussian channel: `channels.phase_diffusion` returns the Gaussian state
with the exact first and second moments of the dephased state and warns with
`ApproximationWarning`.

## Examples

```python
import math

import numpy as np

from qassian.core import conventions as cv
from qassian.errors import PhysicalityError
from qassian.gaussian import GaussianChannel, GaussianState, NoiseLedger

# loss on a squeezed state, in shot-noise units: eta exp(-2r) + 1 - eta
r, eta = 1.0, 0.8
out = GaussianChannel.loss(eta).apply(GaussianState.squeezed(r))
assert math.isclose(2 * out.cov[0, 0], eta * math.exp(-2 * r) + 1 - eta)

# two losses compose into one of transmissivity 0.9 * 0.8
both = GaussianChannel.loss(0.9).then(GaussianChannel.loss(0.8))
assert np.allclose(both.X, math.sqrt(0.72) * np.eye(2), rtol=0, atol=1e-12)
assert np.allclose(both.Y, 0.5 * (1 - 0.72) * np.eye(2), rtol=0, atol=1e-12)

# attenuation without the vacuum it must bring is not a channel
try:
    GaussianChannel(math.sqrt(0.5) * np.eye(2), np.zeros((2, 2)))
except PhysicalityError:
    pass
else:
    raise AssertionError("a noiseless attenuator must be refused")

# the ledger of a squeezer followed by an escape loss and a detector loss
ledger = (
    NoiseLedger.start(GaussianState.vacuum(1))
    .gate(cv.squeezing(r), component="squeezer")
    .channel(GaussianChannel.loss(0.9), component="escape", kind="loss")
    .channel(GaussianChannel.loss(0.8), component="detector", kind="loss")
)
rows = {row.label: row.variance for row in ledger.budget(mode=0, phi=0.0)}  # shot-noise units
assert math.isclose(rows["signal"], 0.72 * math.exp(-2 * r))
assert math.isclose(rows["escape"], 0.8 * 0.1)  # its vacuum is attenuated by the detector
assert math.isclose(rows["detector"], 0.2)
assert math.isclose(sum(rows.values()), 2 * ledger.state.cov[0, 0])

# what-if decibels do not add up to the squeezing lost
lost = cv.db_from_r(r) + cv.db_from_variance(ledger.state.cov[0, 0])
assert ledger.db_recovered("escape") + ledger.db_recovered("detector") < lost
```

## Pitfalls and comparison with other libraries

- **Order of `then`.** `a.then(b)` applies `a` first.
- **Do not add what-if decibels.** Report the additive budget in variance and the `db_recovered`
  figures separately.
- **Phase diffusion** keeps means and variances exact; photon statistics and purity are those of
  the moment-matched Gaussian. The Fock backend applies the exact dephasing.
- **MrMustard.** Its additive noise is parametrised by `noise = 2σ²`; it has no phase-sensitive
  added noise, and its `compose_channels_XYd` drops a transpose (wrong when the second channel is
  not symmetric). The Walrus has loss and lossy linear optics (`passive_transformation`, which
  `from_transfer` reproduces) but no channel object. Neither has a noise ledger.
