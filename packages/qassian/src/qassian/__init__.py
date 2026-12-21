"""qassian -- hardware-aware simulation of multimode continuous-variable quantum optics.

qassian models the experiments of multimode CV photonics -- frequency-comb and waveguide squeezers,
supermode bases, mode-selective homodyne and photon subtraction, reconfigurable cluster states,
Gaussian reservoir computing -- with every imperfection booked in a noise ledger. Pure Python on
NumPy and SciPy.

It complements :mod:`qttlind` (same repository): qassian owns the multimode, spectral and hardware
layers; qttlind's quantics comb is an optional backend for non-Gaussian and Lindblad dynamics, and
its Gaussian backend can be selected in place of qassian's own (they are cross-validated).

Subpackages arrive session by session (``docs/design/roadmap.md``); the layer each belongs to is
fixed in :mod:`qassian._layers`. ``FEATURES`` lists what is implemented; callers test it rather than
individual modules::

    import qassian
    qassian.require("gaussian")   # ImportError naming what is missing
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from . import errors

try:
    __version__ = version("qassian")
except PackageNotFoundError:  # pragma: no cover - source checkout without installation
    __version__ = "0+unknown"

#: Every capability the roadmap plans (the comment names the session of roadmap v2 that delivers
#: it).
KNOWN_FEATURES: frozenset[str] = frozenset(
    {
        "conventions",  # S02
        "linalg",  # S03
        "gaussian",  # S04-S05
        "channels",  # S06 (with the noise ledger)
        "gaussian_measure",  # S07
        "ir",  # S08
        "backends",  # S09
        "photon_counting",  # S10
        "sources",  # S11 (JSA supermodes, SPOPO, waveguide, excess noise)
        "feedforward",  # S12 (IR v2: outcome references and expressions)
        "execution",  # S13 (shots, outcome policies, backend registry)
        "graphs",  # S14
        "visualisation",  # V1 (scene, renderers, circuit and graph views)
        "patterns",  # S15 (commands, open graphs, standard form, ideal lowering, gadgets)
        "cv_flow",  # S16
        "circuits",  # S17 (circuits, transpilation, Gaussian map of a pattern)
        "experiments",  # S18 (seeded samplers and parameter sweeps)
        "qubit",  # Q1
        "qubit_patterns",  # Q2 (commands, standard form, signal shifting, lowering)
        "qubit_flows",  # Q3 (causal, generalised and Pauli flow, to a pattern and back)
        "stabilizer",  # Q4 (stabiliser states with local complementation, and their backend)
        "pauli_removal",  # Q4 (patterns without their Pauli measurements, space minimisation)
        "qubit_mbqc",  # Q6 (noise models, drawings of qubit patterns)
        "qubit_circuits",  # Q5
        "gkp_encoding",  # Q7
        "hardware",  # S19-S21 (mode bases, pulse shaper, phase matching, detectors)
        "targets",  # S22
        "compiler",  # S23
        "platform_view",  # V2 (drawings of compiled jobs on a target)
        "time_multiplexing",  # S25
        "routing",  # S26
        "fock",  # S27
        "lcg",  # S28
        "polygauss",  # S29
        "subtraction",  # S30
        "mps",  # S31, only if session TN0 decides for it
        "nongaussian",  # S32
        "reservoir",  # S33
        "qml",  # S34
        "gbs",  # S35+
        "lindblad",  # S35+
        "qttlind_backend",  # S35+ (also needs the optional qttlind package)
        "characterise",  # S35+
    }
)

# A feature name is listed only when its API is complete and its tests pass.
_implemented: set[str] = {
    "conventions",
    "linalg",
    "gaussian",
    "channels",
    "gaussian_measure",
    "ir",
    "backends",
    "photon_counting",
    "sources",
    "feedforward",
    "execution",
    "graphs",
    "visualisation",
    "patterns",
    "cv_flow",
    "circuits",
    "experiments",
    "qubit",
    "qubit_patterns",
    "qubit_flows",
    "stabilizer",
    "pauli_removal",
    "qubit_circuits",
}

FEATURES: frozenset[str] = frozenset(_implemented)

__all__ = ["FEATURES", "KNOWN_FEATURES", "__version__", "errors", "require"]


def require(*features: str) -> None:
    """Raise ImportError unless every named feature is implemented in this version.

    Parameters
    ----------
    *features
        Names from :data:`KNOWN_FEATURES`.

    Raises
    ------
    InputError
        For a name that is not a known feature (a typo must not pass silently).
    ImportError
        If a known feature is not implemented yet.
    """
    unknown = set(features) - KNOWN_FEATURES
    if unknown:
        raise errors.InputError(f"unknown feature(s) {sorted(unknown)}; known: {sorted(KNOWN_FEATURES)}")
    missing = set(features) - FEATURES
    if missing:
        raise ImportError(
            f"qassian {__version__} does not implement {sorted(missing)} yet; available: {sorted(FEATURES)}"
        )
