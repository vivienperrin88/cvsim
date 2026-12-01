"""Experiments on the simulator (layer 4): seeded samplers and reproducible parameter sweeps.

Implemented (S18):

* :mod:`~qassian.experiments.samplers` -- measurement settings, squeezings and random logical
  circuits drawn from a given generator;
* :mod:`~qassian.experiments.sweep` -- :func:`sweep` runs a trial on a grid of parameters with one
  independent generator per run, and returns a :class:`Sweep` of rows (JSON, pandas).

Planned: noise-ledger reports and synthetic data for a target (with the hardware sessions).
"""

from __future__ import annotations

from . import samplers
from .samplers import measurement_settings, random_circuit, squeezings
from .sweep import Sweep, sweep

__all__ = ["Sweep", "measurement_settings", "random_circuit", "samplers", "squeezings", "sweep"]
