#!/usr/bin/env bash
# Build the reference environments the contract tests compare qassian with.
#
#   packages/qassian/tools/setup_reference_envs.sh            # from the repository root
#
# The Walrus is a normal optional dependency (extra `compare`, installed by `uv sync`). Two
# references need environments of their own (git-ignored, under .reference-envs/):
#
# * MrMustard 0.7.3 pins NumPy < 2, TensorFlow and The Walrus 0.19: .reference-envs/mrmustard,
#   reached by tests/reference/mrmustard_bridge.py (override with QASSIAN_MRMUSTARD_PYTHON).
# * qlustrix needs Python 3.12 and a MrMustard 1.0 pre-release: .reference-envs/qlustrix, reached
#   by tests/reference/qlustrix_bridge.py (override with QASSIAN_QLUSTRIX_PYTHON). qlustrix is
#   GPL-3.0: it is installed from its repository at a pinned commit (it has no releases), run only
#   as a separate process by the tests, and none of its source is read into qassian (decision D13).
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
mkdir -p "$ROOT/.reference-envs"

# ---------------------------------------------------------------- MrMustard 0.7.3
MM_ENV="$ROOT/.reference-envs/mrmustard"
PY311="${PYTHON311:-python3.11}"   # MrMustard 0.7.3 supports Python 3.9-3.11
if [ -x "$MM_ENV/bin/python" ] && "$MM_ENV/bin/python" -c "import mrmustard; assert mrmustard.__version__ == '0.7.3'" 2>/dev/null; then
    echo "MrMustard reference environment already present: $MM_ENV"
else
    "$PY311" -m venv "$MM_ENV"
    "$MM_ENV/bin/python" -m pip install --quiet --upgrade pip
    "$MM_ENV/bin/python" -m pip install --quiet "mrmustard==0.7.3"
fi
"$MM_ENV/bin/python" -c "import mrmustard, thewalrus, numpy; print('MrMustard', mrmustard.__version__, '| The Walrus', thewalrus.__version__, '| NumPy', numpy.__version__)"

# ---------------------------------------------------------------- qlustrix (pinned commit)
QLUSTRIX_COMMIT="11fac383774af7c8b7c4131d5d0bca6af7315f89"   # main on 2026-11-26
QL_MRMUSTARD="1.0.0a1"                                        # the pre-release that commit resolves to
QL_ENV="$ROOT/.reference-envs/qlustrix"
STAMP="$QL_ENV/.qlustrix-commit"
if [ -x "$QL_ENV/bin/python" ] && [ "$(cat "$STAMP" 2>/dev/null)" = "$QLUSTRIX_COMMIT $QL_MRMUSTARD" ]; then
    echo "qlustrix reference environment already present: $QL_ENV"
else
    uv venv --quiet --clear --python 3.12 "$QL_ENV"
    uv pip install --quiet --python "$QL_ENV/bin/python" --prerelease=allow \
        "qlustrix @ git+https://github.com/alexandremnd/qlustrix@$QLUSTRIX_COMMIT" "mrmustard==$QL_MRMUSTARD"
    echo "$QLUSTRIX_COMMIT $QL_MRMUSTARD" > "$STAMP"
fi
"$QL_ENV/bin/python" -c "import importlib.metadata as m; print('qlustrix', m.version('qlustrix'), '@ $QLUSTRIX_COMMIT | MrMustard', m.version('mrmustard'))"
