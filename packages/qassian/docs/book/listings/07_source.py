"""From a pump spectrum to squeezed supermodes: JSA, Schmidt modes, SPOPO, waveguide."""

import math

import numpy as np

from qassian.core import units as u
from qassian.hardware import jsa, sources

# a 2 nm (intensity FWHM) pump at 397.5 nm; crystal dispersion as three numbers
pump = jsa.Pump.gaussian(u.angular_bandwidth(2 * u.NM, 397.5 * u.NM))
crystal = jsa.PhaseMatching.sinc(gvm=400 * u.FS, gvd_signal=300 * u.FS**2, gvd_pump=400 * u.FS**2)
modes = jsa.supermodes(pump, crystal)  # grid chosen automatically

s = modes.coefficients
assert math.isclose(float(np.sum(s**2)), 1.0)
assert abs(modes.schmidt_number - 21.71) < 0.01  # about 22 squeezed modes
assert np.allclose(modes.modes.conj().T @ modes.modes, np.eye(modes.kept), atol=1e-9, rtol=0)

# synchronously pumped OPO: 76 MHz cavity, T = 20 %, 1 % other losses, half-way to threshold
opo = sources.SPOPO.from_cavity(modes, transmission=0.20, loss=0.01, pump=0.5)
assert math.isclose(opo.escape_efficiency, 0.20 / 0.21)
out = opo.output()  # at the 1 MHz sideband
squeezed_db, antisqueezed_db = out.quadrature_db()
assert abs(squeezed_db[0] + 4.73) < 0.01 and abs(antisqueezed_db[0] - 5.04) < 0.01
labels = [row.label for row in out.ledger.budget(mode=0)]
assert labels == ["signal", "OPO escape"]

# single-pass waveguide: 10 mm, 0.2 dB/cm, r0 = 1; distributed loss costs less than lumped loss
guide = sources.Waveguide(modes, length=10 * u.MM, loss_db_per_cm=0.2, r0=1.0, output_coupling=0.9)
assert abs(guide.propagation_transmissivity - 0.955) < 1e-3
assert abs(guide.effective_transmissivity()[0] - 0.984) < 1e-3
