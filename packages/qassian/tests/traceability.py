"""Which test modules verify which feature of ``qassian.FEATURES``.

Read by ``tools/build_test_catalog.py`` (the traceability table of ``docs/testing/catalog.md``) and
checked by ``tests/test_tooling.py``: an implemented feature without tests, or a test module that
belongs to no feature, fails the suite. Paths are relative to ``tests/``; a module that compares
several features with one library is listed under each of them.
"""

from __future__ import annotations

FEATURE_TESTS: dict[str, tuple[str, ...]] = {
    "conventions": ("test_conventions.py", "contract/test_contract_conventions.py"),
    "linalg": ("test_linalg.py", "contract/test_contract_thewalrus.py"),
    "gaussian": (
        "test_gaussian_states.py",
        "test_symplectic.py",
        "contract/test_contract_states.py",
        "contract/test_contract_ops.py",
        "contract/test_contract_thewalrus_gaussian.py",
        "contract/test_contract_mrmustard.py",
    ),
    "channels": (
        "test_channels.py",
        "contract/test_contract_channels.py",
        "contract/test_contract_thewalrus_gaussian.py",
        "contract/test_contract_mrmustard.py",
    ),
    "gaussian_measure": (
        "test_measure.py",
        "contract/test_contract_measure.py",
        "contract/test_contract_mrmustard.py",
    ),
    "ir": ("test_ir.py",),
    "backends": ("test_backends.py", "contract/test_contract_backends.py"),
    "photon_counting": ("test_photon.py", "contract/test_contract_photon.py"),
    "sources": ("test_jsa.py", "test_sources.py", "contract/test_contract_sources.py"),
    "feedforward": ("test_feedforward.py", "contract/test_contract_feedforward.py"),
    "execution": ("test_execution.py", "contract/test_contract_execution.py"),
    "graphs": ("test_graphs.py", "contract/test_contract_graphs.py"),
    "visualisation": ("test_viz.py", "test_stepping.py"),
    "patterns": ("test_patterns.py", "contract/test_contract_patterns.py"),
    "cv_flow": ("test_flows.py", "contract/test_contract_flows.py"),
    "circuits": ("test_circuits.py", "test_maps.py", "test_precontraction.py", "contract/test_contract_circuits.py"),
    "experiments": ("test_experiments.py",),
    "qubit": ("test_qubit.py", "test_qubit_backends.py", "contract/test_contract_qubit.py"),
    "qubit_patterns": ("test_qubit_patterns.py", "contract/test_contract_qubit_patterns.py"),
    "qubit_flows": ("test_gf2.py", "test_qubit_flows.py", "contract/test_contract_qubit_flows.py"),
    "stabilizer": ("test_stabilizer.py", "contract/test_contract_stabilizer.py"),
    "qubit_circuits": ("test_qubit_circuits.py", "contract/test_contract_qubit_circuits.py"),
    "pauli_removal": ("test_pauli_removal.py", "contract/test_contract_pauli_removal.py"),
}

#: Test modules about the package itself, not about a feature.
INFRASTRUCTURE: tuple[str, ...] = ("test_guards.py", "test_package.py", "test_tooling.py")

#: The user-guide page of each feature, relative to ``docs/guide/``.
FEATURE_GUIDE: dict[str, str] = {
    "conventions": "conventions.md",
    "linalg": "gates.md",
    "gaussian": "states.md",
    "channels": "channels.md",
    "gaussian_measure": "measurements.md",
    "ir": "programs.md",
    "backends": "programs.md",
    "photon_counting": "photon_counting.md",
    "sources": "sources.md",
    "feedforward": "feedforward.md",
    "execution": "programs.md",
    "graphs": "graphs.md",
    "visualisation": "visualisation.md",
    "patterns": "patterns.md",
    "cv_flow": "flows.md",
    "circuits": "circuits.md",
    "experiments": "experiments.md",
    "qubit": "qubits.md",
    "qubit_patterns": "qubit_patterns.md",
    "qubit_flows": "qubit_flows.md",
    "stabilizer": "stabilizer.md",
    "pauli_removal": "pauli_removal.md",
    "qubit_circuits": "qubit_circuits.md",
}
