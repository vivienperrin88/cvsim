"""Shared pytest configuration for qassian.

* Falls back to the in-tree ``src/`` sources when qassian is not installed.
* ``rng``: a seeded NumPy generator, so stochastic tests are reproducible.
* Hypothesis profile ``qassian``: derandomised, so property tests are reproducible too.
* Tests marked ``slow`` are skipped unless ``--runslow`` is given (CI runs them weekly).
* qassian's own warnings (``QassianWarning``) fail a test unless it expects them (``pytest.warns``).
* Tests marked ``qttlind`` are skipped when the optional qttlind package is not importable, so the
  suite also passes for a bare ``pip install qassian``; likewise ``thewalrus`` (extra ``compare``).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import warnings
from collections.abc import Iterator

import numpy as np
import pytest
from hypothesis import settings

# Every Hypothesis test draws the same examples on every run and machine (no dependence on the
# local example database), and a failure prints the blob that replays it. Loaded before the test
# modules are imported, so their own ``settings(max_examples=...)`` inherit it.
settings.register_profile("qassian", derandomize=True, print_blob=True)
settings.load_profile("qassian")

if importlib.util.find_spec("qassian") is None:  # not installed: use the source tree
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HAVE_QTTLIND = importlib.util.find_spec("qttlind") is not None
HAVE_THEWALRUS = importlib.util.find_spec("thewalrus") is not None


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--runslow", action="store_true", help="also run tests marked slow")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    skip_slow = pytest.mark.skip(reason="slow test: use --runslow")
    skip_qttlind = pytest.mark.skip(reason="qttlind is not installed")
    skip_thewalrus = pytest.mark.skip(reason="thewalrus is not installed (extra `compare`)")
    for item in items:
        if "slow" in item.keywords and not config.getoption("--runslow"):
            item.add_marker(skip_slow)
        if "qttlind" in item.keywords and not HAVE_QTTLIND:
            item.add_marker(skip_qttlind)
        if "thewalrus" in item.keywords and not HAVE_THEWALRUS:
            item.add_marker(skip_thewalrus)
        # "mrmustard" tests skip themselves through harness.mrmustard() when the environment is absent


@pytest.fixture
def rng() -> np.random.Generator:
    """A seeded generator: every test run sees the same random numbers."""
    return np.random.default_rng(20261027)


@pytest.fixture(autouse=True)
def _qassian_warnings_are_errors() -> Iterator[None]:
    """Turn every :class:`qassian.errors.QassianWarning` into an error inside each test.

    Imported lazily (not in ``pyproject.toml``) so that coverage measures qassian from its first import.
    """
    from qassian.errors import QassianWarning

    with warnings.catch_warnings():
        warnings.simplefilter("error", QassianWarning)
        yield
