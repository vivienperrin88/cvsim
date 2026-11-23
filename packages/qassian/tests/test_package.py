"""Package surface: metadata, feature flags, errors and warnings, doctests."""

import doctest
import importlib
import warnings

import pytest

import qassian
from qassian import errors


def test_version_is_a_string():
    """The package exposes a non-empty version string."""
    assert isinstance(qassian.__version__, str) and qassian.__version__


def test_package_is_documented():
    """The package docstring exists and mentions qttlind."""
    assert qassian.__doc__ and "qttlind" in qassian.__doc__


# ------------------------------------------------------------------------------- feature flags
class TestFeatures:
    def test_features_are_known(self):
        """The implemented features are a frozen subset of the known features."""
        assert isinstance(qassian.FEATURES, frozenset)
        assert qassian.FEATURES <= qassian.KNOWN_FEATURES

    def test_require_nothing_passes(self):
        """require() without arguments does nothing."""
        qassian.require()

    def test_require_implemented_features(self):
        """require() accepts every implemented feature."""
        qassian.require(*sorted(qassian.FEATURES))

    def test_unknown_feature_is_an_input_error(self):
        """A misspelt feature name raises InputError that quotes it."""
        with pytest.raises(errors.InputError, match=r"unknown feature\(s\) \['gausian'\]"):
            qassian.require("gausian")

    def test_unknown_feature_is_still_a_value_error(self):
        """The same error can be caught as ValueError."""
        with pytest.raises(ValueError):
            qassian.require("no-such-feature")

    @pytest.mark.parametrize("name", sorted(qassian.KNOWN_FEATURES - qassian.FEATURES))
    def test_planned_feature_raises_import_error_naming_it(self, name):
        """Requiring a planned feature raises ImportError naming it, for every feature not yet implemented."""
        with pytest.raises(ImportError, match=name):
            qassian.require(name)


# ------------------------------------------------------------------------------- errors
class TestErrors:
    @pytest.mark.parametrize(
        ("cls", "bases"),
        [
            (errors.InputError, (errors.QassianError, ValueError)),
            (errors.ShapeError, (errors.InputError, ValueError)),
            (errors.PhysicalityError, (errors.InputError, ValueError)),
            (errors.CalibrationError, (errors.InputError, ValueError)),
            (errors.ConvergenceError, (errors.QassianError, RuntimeError)),
        ],
    )
    def test_hierarchy(self, cls, bases):
        """Each error class derives from QassianError and from the matching built-in exception."""
        for base in bases:
            assert issubclass(cls, base)

    def test_one_except_catches_all(self):
        """Every qassian error can be caught as QassianError."""
        for exc in (
            errors.InputError,
            errors.ShapeError,
            errors.PhysicalityError,
            errors.CalibrationError,
            errors.ConvergenceError,
        ):
            with pytest.raises(errors.QassianError):
                raise exc("boom")

    def test_builtin_errors_are_not_qassian_errors(self):
        """A plain ValueError raised by NumPy must not be mistaken for a deliberate qassian error."""
        assert not issubclass(ValueError, errors.QassianError)

    @pytest.mark.parametrize("cls", [errors.ApproximationWarning, errors.CutoffWarning])
    def test_warnings(self, cls):
        """Both warning classes derive from QassianWarning and UserWarning."""
        assert issubclass(cls, errors.QassianWarning)
        assert issubclass(cls, UserWarning)

    def test_qassian_warnings_fail_tests_unless_expected(self):
        """conftest turns qassian warnings into errors; a test that expects one uses pytest.warns."""
        with pytest.raises(errors.ApproximationWarning):
            warnings.warn("approximate", errors.ApproximationWarning, stacklevel=1)
        with pytest.warns(errors.ApproximationWarning):
            warnings.warn("approximate", errors.ApproximationWarning, stacklevel=1)

    def test_other_warnings_are_untouched(self):
        """A warning that is not qassian's is not turned into an error by the test configuration."""
        with pytest.warns(UserWarning):
            warnings.warn("not ours", UserWarning, stacklevel=1)

    def test_every_class_is_exported(self):
        """Every exception and warning class of qassian.errors is listed in its __all__."""
        public = {n for n, v in vars(errors).items() if isinstance(v, type) and issubclass(v, Exception)}
        assert public == set(errors.__all__)


# ------------------------------------------------------------------------------- doctests
DOCTEST_MODULES = [
    "qassian.core.conventions",
    "qassian.core.linalg",
    "qassian.core.units",
    "qassian.ir.expr",
    "qassian.mbqc.graphs",
    "qassian.viz",
]


@pytest.mark.parametrize("module", DOCTEST_MODULES)
def test_doctests(module):
    """Run a module's docstring examples (each module listed here must have some)."""
    mod = importlib.import_module(module)
    runner = doctest.DebugRunner(verbose=False)  # raises on the first failure
    n = 0
    for test in doctest.DocTestFinder().find(mod):
        runner.run(test)
        n += len(test.examples)
    assert n > 0
