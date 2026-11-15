"""The noise ledger of a lossy squeezer: variances add, decibels do not."""

import math

from qassian.core import conventions as cv
from qassian.gaussian import GaussianChannel, GaussianState, NoiseLedger

r, eta_escape, eta_detector = 1.0, 0.9, 0.8
ledger = (
    NoiseLedger.start(GaussianState.vacuum(1))
    .gate(cv.squeezing(r), component="squeezer")
    .channel(GaussianChannel.loss(eta_escape), component="escape", kind="loss")
    .channel(GaussianChannel.loss(eta_detector), component="detector", kind="loss")
)

rows = {row.label: row.variance for row in ledger.budget(mode=0, phi=0.0)}  # shot-noise units
# signal: the squeezed variance attenuated by both losses
assert math.isclose(rows["signal"], eta_escape * eta_detector * math.exp(-2 * r))
# the escape loss adds (1 - eta_escape) of vacuum, itself attenuated by the detector
assert math.isclose(rows["escape"], eta_detector * (1 - eta_escape))
assert math.isclose(rows["detector"], 1 - eta_detector)
total = sum(rows.values())
assert math.isclose(total, 2 * ledger.state.cov[0, 0])

measured_db = cv.db_from_variance(ledger.state.cov[0, 0])  # -4.23 dB out of -8.69 dB
# what-if view: dB recovered if one component were ideal; these do not add up
gain_escape = ledger.db_recovered("escape")  # 0.88 dB
gain_detector = ledger.db_recovered("detector")  # 2.31 dB
lost_db = cv.db_from_r(r) + measured_db  # 4.45 dB lost in total
assert gain_escape + gain_detector < lost_db
assert math.isclose(ledger.transmissivities()["detector"], eta_detector)
