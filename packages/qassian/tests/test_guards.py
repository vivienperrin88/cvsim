"""Architecture guards: each check is first shown to catch synthetic violations, then run on qassian.

A guard that never fires is worthless, so every rule has a "must flag" and a "must accept" case.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from conftest import REPO_ROOT
from guards import (
    ALL_CHECKS,
    Module,
    doc_violations,
    imports,
    iter_modules,
    lapack_violations,
    layer_violations,
    qttlind_violations,
    rng_violations,
)

from qassian._layers import ASIDE, LAYERS, QTTLIND_ALLOWED, SAME_LAYER_FORBIDDEN

SRC = Path(REPO_ROOT) / "src"


def mod(name: str, source: str, is_package: bool = False) -> Module:
    return Module(name, textwrap.dedent(source), is_package)


DOC = '"""Docstring."""\n'


# ------------------------------------------------------------------------------- import resolution
class TestImports:
    def test_relative_imports_resolve_from_a_module(self):
        """Relative imports written in a module are resolved to absolute dotted names."""
        m = mod("qassian.gaussian.ops", "from ..core import linalg\nfrom .states import X\nfrom . import y\n")
        assert [t for _, t in imports(m)] == ["qassian.core.linalg", "qassian.gaussian.states.X", "qassian.gaussian.y"]

    def test_relative_imports_resolve_from_a_package(self):
        """Relative imports written in a package's __init__ are resolved from the package itself."""
        m = mod("qassian.gaussian", "from .ops import squeeze\nfrom ..errors import InputError\n", is_package=True)
        assert [t for _, t in imports(m)] == ["qassian.gaussian.ops.squeeze", "qassian.errors.InputError"]

    def test_absolute_imports(self):
        """Absolute imports are reported as written, third-party ones included."""
        m = mod("qassian.core.x", "import numpy as np\nfrom qassian.gaussian import ops\n")
        assert [t for _, t in imports(m)] == ["numpy", "qassian.gaussian.ops"]


# ------------------------------------------------------------------------------- layer rule
class TestLayerRule:
    @pytest.mark.parametrize(
        ("importer", "source"),
        [
            ("qassian.core.units", "from ..gaussian import ops\n"),  # layer 1 -> 2
            ("qassian.gaussian.ops", "from qassian.hardware import sources\n"),  # 2 -> 3
            ("qassian.hardware.sources", "from ..backends import base\n"),  # 3 -> 4
            ("qassian.gaussian.ops", "from ..reference import fock_dense\n"),  # oracle is for tests
            ("qassian.gaussian.ops", "from qassian import FEATURES\n"),  # package root
            ("qassian.gaussian.ops", "from .. import _layers\n"),  # private top-level module
            ("qassian.gaussian.ops", "from ..nosuch import x\n"),  # unregistered target
            ("qassian.reference.fock_dense", "from ..core import conventions\n"),  # oracle independence
            ("qassian.errors", "from .core import linalg\n"),
            ("qassian.hardware.detectors", "from ..characterise import estimators\n"),  # forbidden sibling
            ("qassian.newpkg.mod", "import numpy\n"),  # unregistered importer
        ],
    )
    def test_flags(self, importer, source):
        """The layer check reports each kind of violation: an import from a higher layer, of the oracles, of the package
        root or a private module, of an unregistered subpackage, by the oracles or errors, and of a forbidden
        sibling."""
        assert layer_violations(mod(importer, source))

    @pytest.mark.parametrize(
        ("importer", "source"),
        [
            ("qassian.gaussian.ops", "from ..core import linalg\nfrom ..errors import InputError\n"),
            ("qassian.gaussian.ops", "from .states import GaussianState\n"),  # same package
            ("qassian.fock.states", "from ..lcg import states\n"),  # same layer
            ("qassian.characterise.estimators", "from ..hardware import detectors\n"),  # allowed sibling
            ("qassian.protocols.gbs", "from ..backends import base\nfrom ..hardware import sources\n"),
            ("qassian", "from . import errors\nfrom .gaussian import ops\n"),  # the root sees everything
            ("qassian.reference.fock_dense", "import numpy as np\nimport scipy.linalg\n"),
            ("qassian.reference.extra", "from .fock_dense import destroy\n"),  # an aside package's own modules
        ],
    )
    def test_accepts(self, importer, source):
        """The layer check accepts imports from lower layers, the same layer, errors, an allowed sibling, and third-
        party libraries in the oracles."""
        assert layer_violations(mod(importer, source)) == []

    def test_layer_map_is_consistent(self):
        """The layer map uses layers 1 to 4, keeps the aside packages out of it, forbids siblings only inside one layer,
        and lists the packages allowed to import qttlind."""
        assert set(LAYERS.values()) == {1, 2, 3, 4}
        assert not set(LAYERS) & ASIDE
        for a, b in SAME_LAYER_FORBIDDEN:
            assert LAYERS[a] == LAYERS[b], (a, b)
        assert set(LAYERS) >= QTTLIND_ALLOWED


class TestQttlindConfinement:
    def test_flags_outside_backends(self):
        """An import of qttlind outside qassian.backends is reported, in a subpackage and in the package root."""
        assert qttlind_violations(mod("qassian.gaussian.ops", "import qttlind\n"))
        assert qttlind_violations(mod("qassian.core.x", "from qttlind.gaussian import ops\n"))
        assert qttlind_violations(mod("qassian", "import qttlind\n"))

    def test_accepts_in_backends(self):
        """An import of qttlind inside qassian.backends is accepted."""
        assert qttlind_violations(mod("qassian.backends.qttlind_gaussian", "import qttlind.gaussian\n")) == []

    def test_qassian_imports_without_qttlind(self):
        """Every module except the qttlind adapters imports in an interpreter where qttlind is absent."""
        code = textwrap.dedent(
            """
            import importlib, pkgutil, sys
            sys.modules["qttlind"] = None  # any `import qttlind` now raises ImportError
            import qassian
            for info in pkgutil.walk_packages(qassian.__path__, "qassian."):
                if "qttlind" not in info.name:
                    importlib.import_module(info.name)
            print("ok")
            """
        )
        env = {**os.environ, "PYTHONPATH": str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")}
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
        assert res.returncode == 0 and res.stdout.strip() == "ok", res.stderr


# ------------------------------------------------------------------------------- reference libraries
TESTS = Path(REPO_ROOT) / "tests"
BRIDGES = ("reference/mrmustard_bridge.py", "reference/qlustrix_bridge.py")


def top_level_imports(path: Path) -> set[str]:
    """The top-level packages that the file at ``path`` imports."""
    module = Module(path.stem, path.read_text(encoding="utf-8"), False)
    return {name.split(".")[0] for _, name in imports(module)}


class TestReferenceConfinement:
    def test_qlustrix_only_in_its_bridge(self):
        """qlustrix (GPL-3.0) is imported by no module of qassian and by no test but its bridge (D13)."""
        files = sorted(SRC.rglob("*.py")) + sorted(TESTS.rglob("*.py"))
        users = [str(f.relative_to(REPO_ROOT)) for f in files if "qlustrix" in top_level_imports(f)]
        assert users == ["tests/reference/qlustrix_bridge.py"]

    @pytest.mark.parametrize("bridge", BRIDGES)
    def test_bridges_do_not_import_qassian(self, bridge):
        """A bridge runs in its library's environment, where qassian is absent."""
        assert "qassian" not in top_level_imports(TESTS / bridge)


# ------------------------------------------------------------------------------- numerics
class TestLapackSeam:
    @pytest.mark.parametrize(
        "source",
        [
            "import numpy as np\nnp.linalg.eigh(a)\n",
            "import numpy\nnumpy.linalg.svd(a)\n",
            "from numpy import linalg\n",
            "from numpy.linalg import eigh\n",
            "import scipy.linalg\n",
            "from scipy import linalg as sla\n",
            "from scipy.linalg import expm\n",
            "import scipy.sparse as sps\nsps.linalg.eigs(a)\n",
            "import scipy\nscipy.linalg.expm(a)\n",
        ],
    )
    def test_flags(self, source):
        """Every way to reach numpy.linalg, scipy.linalg or scipy.sparse.linalg outside the seam is reported: attribute
        access, from-imports and aliases."""
        assert lapack_violations(mod("qassian.gaussian.ops", source))

    @pytest.mark.parametrize("name", ["qassian.core.linalg", "qassian.reference.fock_dense"])
    def test_allowed_homes(self, name):
        """qassian.core.linalg and the oracles may call LAPACK directly."""
        assert lapack_violations(mod(name, "import numpy as np\nimport scipy.linalg\nnp.linalg.eigh(a)\n")) == []

    def test_accepts_plain_numpy(self):
        """NumPy calls that are not linear algebra, and calls through qassian.core.linalg, are accepted."""
        src = "import numpy as np\nfrom ..core import linalg\nnp.einsum('ij->i', a)\nlinalg.svd(a)\n"
        assert lapack_violations(mod("qassian.gaussian.ops", src)) == []


class TestRng:
    @pytest.mark.parametrize(
        "source",
        [
            "import numpy as np\nnp.random.seed(0)\n",
            "import numpy as np\nx = np.random.normal(size=3)\n",
            "import numpy\nnumpy.random.rand(3)\n",
            "import numpy.random as npr\nnpr.rand(3)\n",
            "from numpy import random\nrandom.randn(3)\n",
            "from numpy.random import rand\n",
        ],
    )
    def test_flags_legacy_global_state(self, source):
        """Every way to use NumPy's global random state is reported: np.random functions, aliases of numpy.random and
        from-imports."""
        assert rng_violations(mod("qassian.gaussian.measure", source))

    def test_accepts_generators(self):
        """default_rng, Generator annotations and methods of a generator are accepted."""
        src = (
            "import numpy as np\nfrom numpy.random import Generator\n"
            "rng = np.random.default_rng(1)\nx = rng.normal(size=3)\ndef f(rng: np.random.Generator): ...\n"
        )
        assert rng_violations(mod("qassian.gaussian.measure", src)) == []


# ------------------------------------------------------------------------------- documentation
class TestDocs:
    def test_flags_missing_module_docstring(self):
        """A module without a docstring is reported."""
        assert doc_violations(mod("qassian.core.x", "__all__ = []\n"))

    def test_flags_missing_all(self):
        """A public module without __all__ is reported."""
        assert doc_violations(mod("qassian.core.x", DOC))

    def test_flags_all_listing_unknown_names(self):
        """A name in __all__ that the module neither defines nor imports is reported."""
        assert doc_violations(mod("qassian.core.x", DOC + "__all__ = ['ghost']\n"))

    def test_flags_function_without_parameters_section(self):
        """A public function with arguments whose docstring has no Parameters section is reported."""
        src = DOC + "__all__ = ['f']\ndef f(x):\n    '''Do something.'''\n"
        assert doc_violations(mod("qassian.core.x", src))

    def test_flags_undocumented_public_class_and_function(self):
        """A public class and a public function without docstrings are reported."""
        assert doc_violations(mod("qassian.core.x", DOC + "__all__ = ['C']\nclass C:\n    pass\n"))
        assert doc_violations(mod("qassian.core.x", DOC + "__all__ = ['g']\ndef g():\n    pass\n"))

    def test_accepts_complete_documentation(self):
        """A module with a docstring, a correct __all__, documented functions and a documented class passes, re-exported
        names included."""
        src = DOC + textwrap.dedent(
            '''
            from numpy import pi
            __all__ = ["C", "f", "g", "pi"]
            def f(x):
                """Do something.

                Parameters
                ----------
                x
                    A number.
                """
            def g():
                """No arguments, no Parameters section needed."""
            def _private(y):
                pass
            class C:
                """A class."""
            '''
        )
        assert doc_violations(mod("qassian.core.x", src)) == []

    def test_private_modules_need_only_a_docstring(self):
        """A private module needs a module docstring and nothing else."""
        assert doc_violations(mod("qassian.core._helpers", DOC + "def f(x):\n    pass\n")) == []


# ------------------------------------------------------------------------------- the package itself
MODULES = list(iter_modules(SRC))


def test_the_scan_sees_the_package():
    """The scan of the source tree finds the package root, errors and the layer map: the run below is
    not vacuous."""
    names = {m.name for m in MODULES}
    assert {"qassian", "qassian.errors", "qassian._layers"} <= names


@pytest.mark.parametrize("check", ALL_CHECKS, ids=lambda c: c.__name__)
def test_qassian_passes(check):
    """The package itself has no violation of the layer rule, the qttlind confinement, the LAPACK seam, the random-
    number policy or the documentation rule."""
    problems = [p for m in MODULES for p in check(m)]
    assert problems == [], "\n".join(problems)
