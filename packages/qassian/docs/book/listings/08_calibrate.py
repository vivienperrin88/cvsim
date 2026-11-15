"""Reading a squeezing measurement: what -0.45 dB / +0.7 dB says under pure loss."""

import math

from qassian.hardware import excess

fit = excess.calibrate(squeezing_db=-0.45, antisqueezing_db=0.7)
v_minus, v_plus = 10 ** (-0.045), 10 ** (0.07)  # shot-noise units
# pure-loss model V = eta exp(-/+ 2r) + 1 - eta, solved for both unknowns
assert math.isclose(math.exp(2 * fit.r), (v_plus - 1) / (1 - v_minus))
assert math.isclose(fit.efficiency, (v_plus - 1) * (1 - v_minus) / (v_plus + v_minus - 2))
assert abs(fit.r - 0.287) < 1e-3 and abs(fit.efficiency - 0.225) < 1e-3

# with an independently known efficiency the remainder is excess antisqueezing
known = excess.calibrate(-0.45, 0.7, efficiency=0.30)
assert known.excess > 0 and known.r < fit.r
