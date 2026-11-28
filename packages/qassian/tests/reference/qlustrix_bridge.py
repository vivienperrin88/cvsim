"""JSON-lines bridge to qlustrix, run *inside the qlustrix reference environment*.

qlustrix is GPL-3.0: qassian never imports it, never reads or copies its source, and calls it only
through this script, started as a separate process in its own environment
(``.reference-envs/qlustrix``, built by ``tools/setup_reference_envs.sh`` at a pinned commit). Only
its public API is used: ``Pattern``, the commands ``N``, ``E``, ``M``, ``X``, ``Z``,
``MRMustardBackend.run``, ``get_measurement_outcomes`` and ``compute_fidelity_with_state`` (S15);
``OpenGraph``, ``find_cvflow``, ``check_flow``, ``flow_to_pattern``, ``Pattern.set_squeezing`` and
``Pattern.to_dict`` (S16).

Each request is one JSON line ``{"fn": name, "args": {...}}``; the answer is ``{"ok": result}`` or
``{"error": message}``. Every quantity is in qlustrix's units, those of MrMustard 1.0 (ħ = 1,
vacuum covariance I/2, xxpp ordering, the same as qassian's); the mapping of the commands is the
test's job (``tests/contract/harness.py``). This file imports only NumPy, networkx, MrMustard and
qlustrix: it must not import qassian.
"""

from __future__ import annotations

import json
import sys
import warnings

import networkx as nx
import numpy as np
from mrmustard import settings
from mrmustard.lab import DM
from qlustrix import E, M, MRMustardBackend, N, OpenGraph, Pattern, X, Z, check_flow, find_cvflow
from qlustrix.pattern import flow_to_pattern

warnings.filterwarnings("ignore")  # warnings go to stderr, which the harness discards anyway

_last: dict = {}  # the last pattern built and the last backend run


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


def _open_graph(nodes, edges, inputs, outputs):
    g = nx.Graph()
    g.add_nodes_from(int(n) for n in nodes)
    for j, k, w in edges:
        g.add_edge(int(j), int(k), weight=float(w))
    return OpenGraph(g, input_nodes=[int(n) for n in inputs], output_nodes=[int(n) for n in outputs])


def _flow(result):
    exists, g_map, layers = result
    if not exists:
        return None
    corrections = {str(j): {str(k): float(c) for k, c in cj.items()} for j, cj in g_map.items()}
    return {"corrections": corrections, "layers": {str(k): sorted(int(n) for n in v) for k, v in layers.items()}}


def fn_find_cvflow(nodes, edges, inputs, outputs, method):
    """``find_cvflow`` on the open graph: ``None``, or its corrections and layers (keys as strings)."""
    return _flow(find_cvflow(_open_graph(nodes, edges, inputs, outputs), method=method))


def fn_check_flow(nodes, edges, inputs, outputs, order):
    """``check_flow`` of the measurement order ``order`` (first measured first)."""
    return _flow(check_flow(_open_graph(nodes, edges, inputs, outputs), measurements=[int(n) for n in order]))


def fn_flow_pattern(nodes, edges, inputs, outputs, r):
    """The commands of ``flow_to_pattern`` for the L2 flow, every prepared node squeezed by ``r`` in ``p``."""
    og = _open_graph(nodes, edges, inputs, outputs)
    _, g_map, layers = find_cvflow(og)
    pattern = flow_to_pattern(og, g_map, layers)
    pattern.set_squeezing({int(n): (float(r), np.pi / 2) for n in nodes if int(n) not in inputs})
    _last["pattern"] = pattern
    return pattern.to_dict()["commands"]


def fn_run_flow_pattern(inputs, cov, mean, seed):
    """Run the pattern of the last :func:`fn_flow_pattern` on the Gaussian input; return the outcomes."""
    settings.SEED = int(seed)
    backend = MRMustardBackend()
    backend.run(_last["pattern"], _state(inputs, cov, mean), compute_expected_state=False)
    _last["backend"] = backend
    return {str(k): float(v) for k, v in backend.get_measurement_outcomes().items()}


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
