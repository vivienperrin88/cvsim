"""Shared tools for the contract tests: qassian versus qttlind (decision D2).

The two libraries implement the same conventions independently (no shared code). A contract test
feeds both the same inputs and requires the same outputs to a tolerance justified by the
computation, never "whatever makes it pass":

* ``EXACT``    -- closed-form matrices built from the same elementary functions: a few ulps;
* ``ROUNDOFF`` -- results of short chains of floating-point operations (products of a few
  matrices, Schur complements of well-conditioned blocks): 1e-12 on O(1) numbers.

Every test module here carries ``pytestmark = pytest.mark.qttlind`` and gets qttlind through
:func:`qttlind_module`, so the suite skips cleanly when the optional package is absent.
"""

from __future__ import annotations

import importlib
import math
from types import ModuleType

import numpy as np
import pytest

EXACT = 1e-14
ROUNDOFF = 1e-12


def qttlind_module(name: str) -> ModuleType:
    """Import ``qttlind.<name>``, skipping the calling test if qttlind is not installed."""
    pytest.importorskip("qttlind")
    return importlib.import_module(f"qttlind.{name}")


def assert_same(qassian_value, qttlind_value, atol: float, what: str = "") -> None:
    """Element-wise agreement with an informative message (largest deviation and where)."""
    a = np.asarray(qassian_value, dtype=complex)
    b = np.asarray(qttlind_value, dtype=complex)
    assert a.shape == b.shape, f"{what}: shapes differ, qassian {a.shape} vs qttlind {b.shape}"
    if a.size == 0:
        return
    dev = np.abs(a - b)
    worst = np.unravel_index(int(np.argmax(dev)), dev.shape)
    assert dev.max() <= atol, f"{what}: max |qassian - qttlind| = {dev.max():.2e} at {worst} (atol {atol:.0e})"


def random_unitary(rng: np.random.Generator, n: int) -> np.ndarray:
    """Haar-random unitary (QR of a complex Ginibre matrix with the phase fix)."""
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


# ------------------------------------------------------------------------------- MrMustard bridge
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

HBAR_REF = 2.0  # The Walrus and MrMustard
_BRIDGE = Path(__file__).resolve().parents[1] / "reference" / "mrmustard_bridge.py"
_REPO = Path(__file__).resolve().parents[4]


def mrmustard_python() -> Path | None:
    """Interpreter of the MrMustard reference environment: ``$QASSIAN_MRMUSTARD_PYTHON``, else
    ``<repo>/.reference-envs/mrmustard/bin/python`` (built by ``tools/setup_reference_envs.sh``)."""
    env = os.environ.get("QASSIAN_MRMUSTARD_PYTHON")
    path = Path(env) if env else _REPO / ".reference-envs" / "mrmustard" / "bin" / "python"
    return path if path.exists() else None


class MrMustard:
    """A persistent MrMustard process (TensorFlow is imported once per test session)."""

    def __init__(self, python: Path, backend: str = "numpy"):
        self._proc = subprocess.Popen(
            [str(python), str(_BRIDGE), backend],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.versions = self("versions")

    def __call__(self, fn: str, **args):
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps({"fn": fn, "args": args}, default=_encode) + "\n")
        self._proc.stdin.flush()
        reply = json.loads(self._proc.stdout.readline())
        if "error" in reply:
            raise RuntimeError(f"MrMustard bridge: {reply['error']}")
        return _decode(reply["ok"])

    def close(self) -> None:
        if self._proc.stdin is not None:
            self._proc.stdin.close()
        self._proc.wait(timeout=30)


def _encode(x):
    a = np.asarray(x)
    if np.iscomplexobj(a):
        return {"re": a.real.tolist(), "im": a.imag.tolist()}
    return a.tolist()


def _decode(x):
    if isinstance(x, dict):
        if set(x) == {"re", "im"}:
            return np.asarray(x["re"]) + 1j * np.asarray(x["im"])
        return {k: _decode(v) for k, v in x.items()}
    if isinstance(x, list):
        if any(isinstance(v, dict) for v in x):  # a list of records (qlustrix's commands), not numbers
            return [_decode(v) for v in x]
        return np.asarray(x, dtype=float)
    return x


_mm: dict[str, MrMustard] = {}


def mrmustard(backend: str = "numpy") -> MrMustard:
    """The shared bridge running MrMustard's ``backend`` (``"numpy"`` or ``"tensorflow"``, one
    process each); skips the calling test if the reference environment is missing."""
    if backend not in _mm:
        python = mrmustard_python()
        if python is None:
            pytest.skip("MrMustard reference environment not found (tools/setup_reference_envs.sh)")
        _mm[backend] = MrMustard(python, backend)
    return _mm[backend]


def to_ref(mean, cov):
    """qassian moments (ħ = 1) in the ħ = 2 convention of The Walrus and MrMustard."""
    return np.asarray(mean) * np.sqrt(HBAR_REF), np.asarray(cov) * HBAR_REF


def from_ref(mean, cov):
    """ħ = 2 moments back to qassian's ħ = 1."""
    return np.asarray(mean) / np.sqrt(HBAR_REF), np.asarray(cov) / HBAR_REF


# ------------------------------------------------------------------------------- qlustrix bridge
_QL_BRIDGE = Path(__file__).resolve().parents[1] / "reference" / "qlustrix_bridge.py"


def qlustrix_python() -> Path | None:
    """Interpreter of the qlustrix reference environment: ``$QASSIAN_QLUSTRIX_PYTHON``, else
    ``<repo>/.reference-envs/qlustrix/bin/python`` (built by ``tools/setup_reference_envs.sh``)."""
    env = os.environ.get("QASSIAN_QLUSTRIX_PYTHON")
    path = Path(env) if env else _REPO / ".reference-envs" / "qlustrix" / "bin" / "python"
    return path if path.exists() else None


class Qlustrix(MrMustard):
    """A persistent qlustrix process (GPL-3.0: a separate program, reached only through its bridge)."""

    def __init__(self, python: Path):
        self._proc = subprocess.Popen(
            [str(python), "-I", str(_QL_BRIDGE)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.versions = self("versions")


_ql: list[Qlustrix] = []


def qlustrix() -> Qlustrix:
    """The shared qlustrix bridge; skips the calling test if the reference environment is missing."""
    if not _ql:
        python = qlustrix_python()
        if python is None:
            pytest.skip("qlustrix reference environment not found (tools/setup_reference_envs.sh)")
        _ql.append(Qlustrix(python))
    return _ql[0]


def qlustrix_commands(pattern) -> list:
    """A qassian pattern as qlustrix commands (CONVENTIONS.md, "Patterns": measured map).

    ``N(r, θ)``, ``E(w)`` and ``M(α, β, γ)`` keep their parameters. A correction ``X(Σ a_j m_j)``
    becomes ``X`` with domain ``{j: −a_j}`` (qlustrix shifts by ``−Σ c_j m_j``), and the same for
    ``Z``; a correction with a constant or a non-linear term has no qlustrix form.
    """
    from qassian.mbqc import E, M, N, X

    commands = []
    for c in pattern.commands:
        if isinstance(c, N):
            commands.append(["N", {"node": c.node, "r": c.r, "theta": c.theta}])
        elif isinstance(c, E):
            commands.append(["E", {"i": c.i, "j": c.j, "w": c.w}])
        elif isinstance(c, M):
            values = [c.alpha, c.beta, c.gamma]
            assert all(isinstance(v, float) for v in values), "qlustrix has no adaptive measurement settings"
            commands.append(["M", {"node": c.node, "alpha": c.alpha, "beta": c.beta, "gamma": c.gamma}])
        else:
            shift = c.s if isinstance(c, X) else c.t
            domain = {}
            for mono, coeff in shift.terms:
                assert len(mono) == 1 and mono[0][1] == 1, f"{c} is not a sum of outcomes"
                domain[int(mono[0][0].label[1:])] = -coeff
            commands.append(["X" if isinstance(c, X) else "Z", {"node": c.node, "domain": domain}])
    return commands


def qlustrix_open_graph(og) -> dict:
    """The arguments that describe a qassian ``OpenGraph`` to the bridge: nodes, weighted edges, inputs, outputs."""
    edges = [[og.nodes[a], og.nodes[b], float(w.real)] for a, b, w in og.graph.edges]
    return {"nodes": list(og.nodes), "edges": edges, "inputs": list(og.inputs), "outputs": list(og.outputs)}


def from_qlustrix_commands(commands, inputs):
    """A pattern written by qlustrix's ``Pattern.to_dict`` as a qassian pattern (the inverse map of
    :func:`qlustrix_commands`): a domain ``{j: c}`` is the shift ``−Σ c m_j``; a constant amplitude must be 0."""
    from qassian.mbqc import E, M, N, Pattern, X, Z, outcome

    out = []
    for c in commands:
        kind = c["kind"]
        if kind == "N":
            out.append(N(c["node"], c["squeezing_ratio"], c["squeezing_angle"]))
        elif kind == "E":
            out.append(E(int(c["nodes"][0]), int(c["nodes"][1]), c["weight"]))
        elif kind == "M":
            assert not c["x_domain"] and not c["z_domain"], "adaptive qlustrix measurements are not mapped"
            out.append(M(c["node"], c["alpha"], c["beta"], c["gamma"]))
        else:
            assert c["amplitude"] == 0, f"constant correction {c}"
            domain = c["x_domain"] if kind == "X" else c["z_domain"]
            shift = sum(-float(v) * outcome(int(j)) for j, v in domain.items())
            out.append(X(c["node"], shift) if kind == "X" else Z(c["node"], shift))
    return Pattern(out, inputs)


def to_mrmustard(p) -> tuple[list, list]:
    """qassian IR -> MrMustard lab objects, with the conventions of docs/design/equivalence.md.

    ``X(s)``, ``Z(t)`` and ``D(α)`` become ``Dgate(x, y)`` with ``α = x + iy``; MrMustard's ħ = 2 displacement
    of ``(x, y)`` is qassian's ``α`` (convention map).
    """
    from qassian.core import conventions as cv

    init: list = [None] * p.num_modes
    gates: list = []
    for o in p.ops:
        q = o.params
        if o.kind == "prepare":
            assert init[o.modes[0]] is None, "re-preparation is not translated"
            init[o.modes[0]] = {
                "Vacuum": ["Vacuum", {"num_modes": 1}],
                "Coherent": ["Coherent", {"x": complex(q.get("alpha", 0)).real, "y": complex(q.get("alpha", 0)).imag}],
                "Squeezed": ["SqueezedVacuum", {"r": q.get("r"), "phi": q.get("phi")}],
                "Thermal": ["Thermal", {"nbar": q.get("nbar")}],
            }[o.name]
            continue
        m = list(o.modes)
        name = o.name
        if name in ("D", "X", "Z"):
            alpha = complex(q["alpha"]) if name == "D" else cv.alpha_from_shift(q.get("s", 0.0), q.get("t", 0.0))
            gates.append(["Dgate", {"x": alpha.real, "y": alpha.imag}, m])
        elif name in ("R", "F"):
            gates.append(["Rgate", {"angle": q["theta"] if name == "R" else math.pi / 2}, m])
        elif name == "S":
            gates.append(["Sgate", {"r": q["r"], "phi": q["phi"]}, m])
        elif name == "P":
            gates.append(["Pgate", {"shearing": q["s"]}, m])
        elif name == "BS":
            gates.append(["BSgate", {"theta": q["theta"], "phi": q["phi"]}, m])
        elif name == "S2":
            gates.append(["S2gate", {"r": q["r"], "phi": q["phi"] + math.pi}, m])  # S2 phase convention
        elif name in ("CZ", "CX"):
            gates.append([f"{name}gate", {"s": q["g"]}, m])
        elif name == "Interferometer":
            U = np.asarray(q["U"])
            gates.append(
                ["Interferometer", {"num_modes": len(m), "unitary": {"re": U.real.tolist(), "im": U.imag.tolist()}}, m]
            )
        elif name == "Symplectic":
            gates.append(["Ggate", {"num_modes": len(m), "symplectic": np.asarray(q["S"]).tolist()}, m])
        elif name == "Loss":
            gates.append(["Attenuator", {"transmissivity": q["eta"], "nbar": q["nbar"]}, m])
        elif name == "Amplifier":
            gates.append(["Amplifier", {"gain": q["gain"], "nbar": q["nbar"]}, m])
        elif name == "AdditiveNoise":
            gates.append(["AdditiveNoise", {"noise": 2 * q["sigma2"]}, m])  # Y = noise · ħ/2 (ħ = 2)
        elif name == "PhaseNoise":
            gates.append(["PhaseNoise", {"phase_stdev": q["sigma"]}, m])
        else:  # pragma: no cover
            raise AssertionError(name)
    init = [i if i is not None else ["Vacuum", {"num_modes": 1}] for i in init]
    return init, gates


# ------------------------------------------------------------------------------- graphix
def to_graphix(pattern):
    """A :class:`~qassian.mbqc.QubitPattern` written with graphix's commands, outputs in increasing order."""
    from graphix import Clifford, Pattern, command
    from graphix.fundamentals import Plane
    from graphix.measurements import Measurement
    from graphix.states import PlanarState

    from qassian.mbqc.qubit_patterns import C, E, M, N, X

    planes = {"XY": Plane.XY, "YZ": Plane.YZ, "XZ": Plane.XZ}
    commands = []
    for c in pattern.commands:
        if isinstance(c, N):
            commands.append(command.N(c.node, PlanarState(planes[c.plane], c.angle / math.pi)))
        elif isinstance(c, E):
            commands.append(command.E((c.i, c.j)))
        elif isinstance(c, M):
            measurement = getattr(Measurement, c.plane)(c.angle / math.pi)
            commands.append(command.M(c.node, measurement, set(c.s_domain), set(c.t_domain)))
        elif isinstance(c, C):
            commands.append(command.C(c.node, Clifford(c.index)))
        else:
            commands.append((command.X if isinstance(c, X) else command.Z)(c.node, set(c.domain)))
    return Pattern(list(pattern.inputs), commands, list(pattern.outputs))


def graphix_open_graph(og, labels=None):
    """An :class:`~qassian.mbqc.OpenGraph` for graphix; ``labels`` gives planes or Pauli axes, ``"XY"`` by default."""
    import networkx as nx
    from graphix import OpenGraph as GraphixOpenGraph
    from graphix.fundamentals import Axis, Plane

    names = {"XY": Plane.XY, "YZ": Plane.YZ, "XZ": Plane.XZ, "X": Axis.X, "Y": Axis.Y, "Z": Axis.Z}
    g = nx.Graph()
    g.add_nodes_from(og.nodes)
    g.add_edges_from((og.nodes[a], og.nodes[b]) for a, b, _ in og.graph.edges)
    measurements = {n: names[(labels or {}).get(n, "XY")] for n in og.measured}
    return GraphixOpenGraph(
        graph=g, input_nodes=list(og.inputs), output_nodes=list(og.outputs), measurements=measurements
    )
