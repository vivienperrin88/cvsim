"""JSON-lines bridge to qlustrix, run *inside the qlustrix reference environment*.

qlustrix is GPL-3.0: qassian never imports it, never reads or copies its source, and calls it only
through this script, started as a separate process in its own environment
(``.reference-envs/qlustrix``, built by ``tools/setup_reference_envs.sh`` at a pinned commit). Only
its public API is used: ``Pattern``, the commands ``N``, ``E``, ``M``, ``X``, ``Z``,
``MRMustardBackend.run``, ``get_measurement_outcomes`` and ``compute_fidelity_with_state``.

Each request is one JSON line ``{"fn": name, "args": {...}}``; the answer is ``{"ok": result}`` or
``{"error": message}``. Every quantity is in qlustrix's units, those of MrMustard 1.0 (ħ = 1,
vacuum covariance I/2, xxpp ordering, the same as qassian's); the mapping of the commands is the
test's job (``tests/contract/harness.py``). This file imports only NumPy, MrMustard and qlustrix: it
must not import qassian.
"""

from __future__ import annotations

import json
import sys
import warnings

import numpy as np
from mrmustard import settings
from mrmustard.lab import DM
from qlustrix import E, M, MRMustardBackend, N, Pattern, X, Z

warnings.filterwarnings("ignore")  # warnings go to stderr, which the harness discards anyway

_last: dict[str, MRMustardBackend] = {}


def fn_versions():
    import mrmustard
    import qlustrix

    return {
        "qlustrix": getattr(qlustrix, "__version__", "?"),
        "mrmustard": mrmustard.__version__,
        "numpy": np.__version__,
    }


def _command(name, p):
    if name == "N":
        return N(p["node"], squeezing_ratio=p["r"], squeezing_angle=p["theta"])
    if name == "E":
        return E((p["i"], p["j"]), weight=p["w"])
    if name == "M":
        return M(p["node"], alpha=p["alpha"], beta=p["beta"], gamma=p["gamma"])
    domain = {int(k): float(v) for k, v in p["domain"].items()}
    return X(p["node"], x_domain=domain) if name == "X" else Z(p["node"], z_domain=domain)


def _state(modes, cov, mean):
    return DM.from_phase_space(list(modes), (np.asarray(cov, dtype=float), np.asarray(mean, dtype=float), 1.0))


def fn_run(commands, inputs, cov, mean, seed):
    """Run the pattern ``commands`` (``[name, params]``) on the Gaussian input ``(cov, mean)`` of
    the nodes ``inputs``; return the outcomes ``{node: value}``. The backend is kept for
    :func:`fn_fidelity`."""
    settings.SEED = int(seed)
    backend = MRMustardBackend()
    pattern = Pattern([_command(name, p) for name, p in commands], input_nodes=list(inputs))
    backend.run(pattern, _state(inputs, cov, mean), compute_expected_state=False)
    _last["backend"] = backend
    return {str(k): float(v) for k, v in backend.get_measurement_outcomes().items()}


def fn_fidelity(modes, cov, mean):
    """Fidelity of the output of the last run with the Gaussian state ``(cov, mean)`` of ``modes``."""
    return float(np.real(_last["backend"].compute_fidelity_with_state(_state(modes, cov, mean))))


FUNCTIONS = {name[3:]: f for name, f in globals().items() if name.startswith("fn_")}


def main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            result = FUNCTIONS[req["fn"]](**req.get("args", {}))
            sys.stdout.write(json.dumps({"ok": result}) + "\n")
        except Exception as err:  # report, keep serving
            sys.stdout.write(json.dumps({"error": f"{type(err).__name__}: {err}"}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
