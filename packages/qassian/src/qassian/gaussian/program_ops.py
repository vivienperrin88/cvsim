"""The Gaussian meaning of IR operations: gates as symplectic matrices, channels, displacements, states.

One dispatch from operation names to ``core.conventions`` and ``gaussian`` objects, in the lowest
layer that can hold it, so that every user of the IR's Gaussian operations shares it.
"""

from __future__ import annotations

import numpy as np

from ..core import conventions as cv
from ..ir import Op
from .channels import GaussianChannel
from .states import GaussianState

__all__ = ["op_alpha", "op_channel", "op_state", "op_symplectic"]


def op_symplectic(o: Op) -> np.ndarray:
    """Symplectic matrix of a Gaussian gate (on the op's own modes), from ``core.conventions``.

    Parameters
    ----------
    o
        A gate op other than the displacements ``D``, ``X`` and ``Z``.
    """
    p = o.params
    return {
        "R": lambda: cv.rotation(p.get("theta", 0.0)),
        "S": lambda: cv.squeezing(p.get("r", 0.0), p.get("phi", 0.0)),
        "P": lambda: cv.shear(p.get("s", 0.0)),
        "F": cv.fourier,
        "BS": lambda: cv.beamsplitter(p.get("theta", 0.0), p.get("phi", 0.0)),
        "S2": lambda: cv.two_mode_squeezing(p.get("r", 0.0), p.get("phi", 0.0)),
        "CZ": lambda: cv.cz(np.array([[0.0, p.get("g", 0.0)], [p.get("g", 0.0), 0.0]])),
        "CX": lambda: cv.cx(p.get("g", 0.0)),
        "Interferometer": lambda: cv.interferometer(np.asarray(p.get("U"), dtype=complex)),
        "Symplectic": lambda: np.asarray(p.get("S"), dtype=float),
    }[o.name]()


def op_channel(o: Op) -> GaussianChannel:
    """The :class:`GaussianChannel` of a channel op (PhaseNoise excluded).

    Parameters
    ----------
    o
        Loss, Amplifier or AdditiveNoise op.
    """
    p = o.params
    if o.name == "Loss":
        return GaussianChannel.loss(p["eta"], p["nbar"])
    if o.name == "Amplifier":
        return GaussianChannel.amplifier(p["gain"], p["nbar"])
    return GaussianChannel.additive_noise(p["sigma2"])


def op_alpha(o: Op) -> complex:
    """Amplitude ``α`` of a displacement op: ``D(α)``, or the quadrature shifts ``X(s)``, ``Z(t)``.

    Parameters
    ----------
    o
        A ``D``, ``X`` or ``Z`` op.
    """
    if o.name == "X":
        return cv.alpha_from_shift(o.params["s"], 0.0)
    if o.name == "Z":
        return cv.alpha_from_shift(0.0, o.params["t"])
    return complex(o.params["alpha"])


def op_state(o: Op) -> GaussianState:
    """The single-mode state a Gaussian preparation op makes (``Vacuum``, ``Coherent``, ``Squeezed``, ``Thermal``).

    Parameters
    ----------
    o
        A Gaussian preparation op.
    """
    p = o.params
    if o.name == "Vacuum":
        return GaussianState.vacuum(1)
    if o.name == "Coherent":
        return GaussianState.coherent(complex(p["alpha"]))
    if o.name == "Squeezed":
        return GaussianState.squeezed(p["r"], p["phi"])
    return GaussianState.thermal(p["nbar"])
