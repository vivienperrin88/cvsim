"""The project's own tooling: version, licence, workspace wiring, test documentation."""

import ast
import os
import subprocess
import sys
import tomllib
from pathlib import Path

from conftest import REPO_ROOT
from traceability import FEATURE_GUIDE, FEATURE_TESTS, INFRASTRUCTURE

import qassian

TESTS = Path(REPO_ROOT) / "tests"


def _pyproject() -> dict:
    with open(os.path.join(REPO_ROOT, "pyproject.toml"), "rb") as fh:
        return tomllib.load(fh)


def test_version_matches_pyproject():
    """The version of the package equals the one in pyproject.toml."""
    assert qassian.__version__ == _pyproject()["project"]["version"]


def test_package_is_private():
    """PyPI refuses any upload carrying this classifier: the code cannot be published by accident."""
    project = _pyproject()["project"]
    assert "Private :: Do Not Upload" in project["classifiers"]
    assert project["license"] == "LicenseRef-Proprietary"
    with open(os.path.join(REPO_ROOT, "LICENSE")) as fh:
        assert "All rights reserved" in fh.read()


def test_runtime_dependencies_are_numpy_and_scipy_only():
    """The run-time dependencies are NumPy and SciPy and nothing else."""
    deps = {d.split(">")[0].split("=")[0].split("<")[0].strip() for d in _pyproject()["project"]["dependencies"]}
    assert deps == {"numpy", "scipy"}


def test_qttlind_is_an_optional_extra():
    """qttlind is declared as an optional extra, not as a dependency."""
    extras = _pyproject()["project"]["optional-dependencies"]
    assert any(req.startswith("qttlind") for req in extras["qttlind"])


def test_python_floor_matches_qttlind():
    """The minimum Python version is 3.12, the same as qttlind's."""
    assert _pyproject()["project"]["requires-python"] == ">=3.12"


# ------------------------------------------------------------------------------- test documentation
def _test_modules() -> set[str]:
    return {path.relative_to(TESTS).as_posix() for path in TESTS.rglob("test_*.py")}


def test_every_implemented_feature_has_tests_and_a_guide_page():
    """Each implemented feature has at least one unit-test module and an existing guide page in tests/traceability.py,
    and no other feature is listed there."""
    assert set(FEATURE_TESTS) == set(qassian.FEATURES) == set(FEATURE_GUIDE)
    for feature, modules in FEATURE_TESTS.items():
        assert any("/" not in module for module in modules), f"{feature}: no unit-test module"
        assert (Path(REPO_ROOT) / "docs" / "guide" / FEATURE_GUIDE[feature]).is_file(), feature


def test_every_test_module_belongs_to_a_feature():
    """The test modules on disk are exactly those registered under a feature or as infrastructure."""
    mapped = {module for modules in FEATURE_TESTS.values() for module in modules} | set(INFRASTRUCTURE)
    assert mapped == _test_modules()


def test_every_test_module_says_what_it_compares_with():
    """A module docstring is the first thing the catalogue shows: it names the references used."""
    for module in sorted(_test_modules()):
        tree = ast.parse((TESTS / module).read_text(encoding="utf-8"))
        assert ast.get_docstring(tree), f"tests/{module}: module docstring missing"


def _tests_without_docstring(source: str) -> list[str]:
    return [
        node.name
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_") and not ast.get_docstring(node)
    ]


def test_every_test_has_a_docstring():
    """Each test says what it verifies and against what: the docstring is its entry in the catalogue.

    The check is first shown to flag an undocumented test, in a class or not, and to accept a
    documented one.
    """
    assert _tests_without_docstring("def test_a():\n    pass\n") == ["test_a"]
    assert _tests_without_docstring("class TestX:\n    def test_b(self):\n        pass\n") == ["test_b"]
    assert _tests_without_docstring('def test_c():\n    "Doc."\n\ndef helper():\n    pass\n') == []
    missing = {
        module: names
        for module in sorted(_test_modules())
        if (names := _tests_without_docstring((TESTS / module).read_text(encoding="utf-8")))
    }
    assert missing == {}


def test_catalogue_is_up_to_date():
    """``docs/testing/catalog.md`` is what ``tools/build_test_catalog.py`` generates from this suite."""
    tool = Path(REPO_ROOT) / "tools" / "build_test_catalog.py"
    res = subprocess.run([sys.executable, str(tool), "--check"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr
