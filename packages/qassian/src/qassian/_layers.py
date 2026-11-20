"""The layer of every subpackage (``docs/design/architecture.md``, section 3), as data.

A module may import from its own layer or from lower layers, never from a higher one. Two packages
stand aside: ``errors`` (imported by everyone, imports nothing from qassian) and ``reference`` (the
dense oracles: import NumPy and SciPy only, never qassian, so that they stay independent of what
they check).

The test suite enforces the rule by parsing every module (``tests/test_guards.py``). A new
subpackage must be registered here before it can be added: an unknown name fails the suite.
"""

from __future__ import annotations

from types import MappingProxyType

__all__ = ["ASIDE", "LAYERS", "QTTLIND_ALLOWED", "SAME_LAYER_FORBIDDEN"]

#: Layer number of each subpackage of ``qassian``.
LAYERS = MappingProxyType(
    {
        # layer 1 -- physics-agnostic foundations
        "core": 1,
        "ir": 1,
        # layer 2 -- representations of states and their elementary maps
        "gaussian": 2,
        "fock": 2,
        "lcg": 2,
        "polygauss": 2,
        "mps": 2,  # only if session TN0 decides for it (decision D15)
        "lindblad": 2,
        "qubit": 2,
        "mbqc": 2,  # the pattern language, CV and qubit (decisions D9, D16)
        # layer 3 -- hardware models and data analysis
        "hardware": 3,
        "characterise": 3,
        # layer 4 -- execution and applications
        "backends": 4,
        "compiler": 4,  # passes from patterns to programs for a target (decisions D9, D11)
        "viz": 4,  # drawings; imported by no other subpackage (decision D19)
        "experiments": 4,
        "protocols": 4,
    }
)

#: Packages outside the layers. ``errors`` may be imported by anyone; ``reference`` by tests only.
ASIDE = frozenset({"errors", "reference"})

#: Same-layer pairs ``(importer, imported)`` that are nevertheless forbidden, to keep siblings
#: decoupled (as qttlind keeps ``closed`` and ``lindblad`` unaware of each other).
#: Characterisation may use hardware models (detector calibration); hardware never depends on data
#: analysis. Patterns use the representations of their layer; the representations never use
#: patterns. Nothing depends on the drawings (``viz``): they read every layer and are read by none.
SAME_LAYER_FORBIDDEN = frozenset(
    {("hardware", "characterise"), ("gaussian", "mbqc"), ("qubit", "mbqc")}
    | {(sibling, "viz") for sibling in ("backends", "compiler", "experiments", "protocols")}
)

#: The only subpackage that may import the optional dependency ``qttlind`` (decision D2).
QTTLIND_ALLOWED = frozenset({"backends"})
