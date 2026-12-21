"""Build the guide book ``docs/book/qassian-guide.pdf`` from its sources, reproducibly.

    uv run python tools/build_book.py            # numbers, figures, listings, PDF
    uv run python tools/build_book.py --check    # the gate: nothing may differ from what is committed

Four steps, each of which can fail the build:

1. **values and drawings** -- every number quoted in the text is computed here with qassian, asserted against
   an independent closed form where one exists, and written as a LaTeX macro to
   ``docs/book/generated/values.tex``. The text never contains a hand-typed result. The circuit and graph
   figures are drawn by ``qassian.viz`` as TikZ files in the same folder.
2. **figures** -- the data figures of ``docs/book/figures`` (matplotlib, vector PDF, no dates in
   the files). The diagrams are TikZ and live in the chapters.
3. **listings** -- each ``docs/book/listings/*.py`` is run in a fresh namespace; they assert
   every value they show.
4. **latex** -- ``latexmk`` in ``docs/book/build`` (ignored by git), then the PDF is copied next to
   the sources. Undefined references or citations fail the build.

``--check`` recomputes the values and compares them with the committed file, runs the listings and
compiles; it does not rewrite the committed figures or PDF.
"""

from __future__ import annotations

import argparse
import itertools
import math
import runpy
import shutil
import subprocess
import sys
import warnings
from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np

from qassian import backends, ir, viz
from qassian.core import conventions as cv
from qassian.core import gf2
from qassian.core import linalg as la
from qassian.core import units as u
from qassian.experiments import Sweep, random_circuit, sweep
from qassian.gaussian import GaussianChannel, GaussianState, NoiseLedger, photon
from qassian.gaussian import symplectic as sy
from qassian.hardware import excess, jsa, sources
from qassian.mbqc import (
    Circuit,
    Graph,
    M,
    OpenGraph,
    Pattern,
    QubitCircuit,
    X,
    Z,
    causal_flow,
    check_order,
    circuit_of_flow,
    find_cv_flow,
    find_qubit_flow,
    flow_of_pattern,
    gadgets,
    graph_rules,
    graph_states,
    graphs,
    pattern_map,
    precontract,
    qubit_causal_flow,
    remove_pauli_measurements,
    to_program,
    transpile,
    transpile_qubits,
    witnesses,
)
from qassian.mbqc import qubit_patterns as qp
from qassian.mbqc.qubit_circuits import _as_rotations
from qassian.mbqc.qubit_flows import QubitFlow
from qassian.mbqc.stepping import measurement_steps
from qassian.qubit import DensityMatrix, StabilizerState, StateVector, clifford, gates
from qassian.qubit import channels as qchannels
from qassian.reference import qubit_dense

BOOK = Path(__file__).resolve().parents[1] / "docs" / "book"
MAIN = "qassian-guide"

# Categorical colours in fixed order (blue, orange, aqua, yellow), validated for colour-vision
# deficiencies on a white page; every series is also told apart by a label or a line style.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


# ------------------------------------------------------------------------------- shared models
def default_supermodes() -> jsa.Supermodes:
    """The crystal used throughout the book: 2 nm pump at 397.5 nm, sinc phase matching."""
    pump = jsa.Pump.gaussian(u.angular_bandwidth(2 * u.NM, 397.5 * u.NM))
    crystal = jsa.PhaseMatching.sinc(gvm=400 * u.FS, gvd_signal=300 * u.FS**2, gvd_pump=400 * u.FS**2)
    return jsa.supermodes(pump, crystal)


def lossy_squeezer(r: float = 1.0, eta_escape: float = 0.9, eta_detector: float = 0.8) -> NoiseLedger:
    """The chain of listing 3: squeezer, escape loss, detector loss."""
    return (
        NoiseLedger.start(GaussianState.vacuum(1))
        .gate(cv.squeezing(r), component="squeezer")
        .channel(GaussianChannel.loss(eta_escape), component="escape", kind="loss")
        .channel(GaussianChannel.loss(eta_detector), component="detector", kind="loss")
    )


# ------------------------------------------------------------------------------- values
def teleportation(r: float, gain: float, alpha: complex, efficiency: float = 1.0, u=None, v=None) -> ir.Program:
    """Coherent-state teleportation through S2(r) with the corrections X(g√2 u), Z(g√2 v) (chapter on the IR)."""
    return (
        ir.Program(["input", "alice", "bob"])
        >> ir.op("Coherent", 0, alpha=alpha)
        >> ir.op("S2", (1, 2), r=r)
        >> ir.op("BS", (0, 1), theta=math.pi / 4)
        >> ir.op("Homodyne", 1, phi=0.0, efficiency=efficiency, outcome=u, label="u")
        >> ir.op("Homodyne", 0, phi=math.pi / 2, efficiency=efficiency, outcome=v, label="v")
        >> ir.op("X", 2, s=gain * math.sqrt(2) * ir.ref("u"))
        >> ir.op("Z", 2, t=gain * math.sqrt(2) * ir.ref("v"))
    )


def cz_wire(r: float, w: float, m: float) -> ir.Program:
    """One-edge CZ wire on a squeezed, displaced input, corrected by X(−m/w) (chapter on the IR)."""
    return (
        ir.Program(["input", "ancilla"])
        >> ir.op("Squeezed", 0, r=0.3, phi=0.8)
        >> ir.op("X", 0, s=0.4)
        >> ir.op("Z", 0, t=-0.2)
        >> ir.op("Squeezed", 1, r=r, phi=math.pi)
        >> ir.op("CZ", (0, 1), g=w)
        >> ir.op("Homodyne", 0, phi=math.pi / 2, outcome=m, label="m")
        >> ir.op("X", 1, s=-ir.ref("m") / w)
    )


def lossy(state: GaussianState, eta: float) -> GaussianState:
    """``state`` after a loss of transmission ``eta`` on every mode."""
    channel = GaussianChannel.loss(eta)
    for k in range(state.num_modes):
        state = channel.apply(state, [k])
    return state


def largest_squeezing_db(state: GaussianState) -> float:
    """Largest squeezing of the Bloch-Messiah spectrum of a pure state, in dB (eigenvalues of 2V are e^{+-2 r_k})."""
    return float(cv.db_from_r(0.5 * math.log(float(la.eigvalsh(2 * state.cov).max()))))


def recipes(A: graphs.Graph, rs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(largest squeezing used in dB, approximation error) of the CZ and of the interferometer recipes."""
    can, lab = [], []
    for r in rs:
        canonical = graph_states.canonical_graph_state(A, r)
        interferometer = graph_states.interferometer_graph_state(A, r)
        can.append(
            (largest_squeezing_db(canonical), graph_states.approximation_error(graph_states.canonical_graph(A, r)))
        )
        lab.append(
            (
                largest_squeezing_db(interferometer),
                graph_states.approximation_error(graph_states.interferometer_graph(A, r)),
            )
        )
    return np.array(can), np.array(lab)


def wire_sweep(rs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The wire of S15 (w = 1.3, alpha = 0.3, beta = 0.2) on a squeezed displaced input, outcome 0.37: the largest
    error of the moments, 1 - F for that outcome, and 1 - F averaged over outcomes, against the ideal map.

    Each run is first asserted against the exact finite-squeezing closed form of the wire (chapter "Measurement
    patterns"); the averaged state is that closed form with the outcome-dependent mean averaged out.
    """
    w, alpha, beta, m0 = 1.3, 0.3, 0.2, 0.37
    inputs = [ir.op("Squeezed", 0, r=0.4, phi=0.6), ir.op("X", 0, s=0.5), ir.op("Z", 0, t=-0.2)]
    data = backends.run(ir.Program(["n0"], inputs)).state
    S, d = gadgets.wire_map(w, alpha, beta)
    ideal = GaussianState(S @ data.mean + d, S @ data.cov @ S.T)
    a = np.array([2 * beta, 1.0])
    moments, single, averaged = [], [], []
    for r in rs:
        out = backends.run(to_program(gadgets.wire(float(r), w, alpha, beta), inputs), outcomes={"m0": m0}).state
        s = a @ data.cov @ a + w**2 * math.exp(2 * r) / 2
        c = S @ data.cov @ a
        noise = np.diag([0.0, math.exp(-2 * r) / 2])
        assert np.allclose(
            out.mean, ideal.mean + c * (m0 - a @ data.mean - alpha) / s, rtol=0, atol=1e-12 * math.exp(2 * r)
        )
        assert np.allclose(out.cov, ideal.cov + noise - np.outer(c, c) / s, rtol=0, atol=1e-12 * math.exp(2 * r))
        moments.append(max(float(np.abs(out.mean - ideal.mean).max()), float(np.abs(out.cov - ideal.cov).max())))
        single.append(1 - gadgets.fidelity_to_ideal(out, data, (S, d)))
        averaged.append(1 - GaussianState(ideal.mean, ideal.cov + noise).fidelity(ideal))
    return np.array(moments), np.array(single), np.array(averaged)


def figure_2() -> OpenGraph:
    """The open graph of Fig. 2 of Booth and Markham (2023): inputs 0-2, middle nodes 3-5, outputs 6-8."""
    edges = [(0, 3, 3), (0, 4, 1), (1, 4, 1), (1, 5, 1), (2, 3, 6), (2, 5, 4),
             (3, 6, 3), (3, 7, 1), (4, 6, 2), (4, 8, 4), (5, 7, 1), (5, 8, 1)]  # fmt: skip
    return OpenGraph(Graph.from_edges(9, edges), inputs=[0, 1, 2], outputs=[6, 7, 8])


def flow_spread(rs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The flow pattern of Fig. 2 with and without its corrections: the largest change of the output (mean or
    covariance) over three sets of outcomes, on a random three-mode input (seeds 16 and 17)."""
    flow = find_cv_flow(figure_2())
    assert flow is not None
    rng = np.random.default_rng(16)
    inputs = [ir.op("Symplectic", [0, 1, 2], S=sy.random_symplectic(rng, 3, 0.5))]
    inputs += [ir.op("X", n, s=float(rng.normal())) for n in (0, 1, 2)]
    sets = [{f"m{j}": float(v) for j, v in enumerate(np.random.default_rng(17 + k).normal(0, 2, 6))} for k in range(3)]
    settings = {j: (0.1 * j, 0.05) for j in range(6)}

    def spread(pattern: Pattern) -> float:
        states = [backends.run(to_program(pattern, inputs), outcomes=o).state for o in sets]
        return max(
            max(float(np.abs(s.mean - states[0].mean).max()), float(np.abs(s.cov - states[0].cov).max()))
            for s in states
        )

    corrected, bare = [], []
    for r in rs:
        pattern = flow.to_pattern(float(r), settings)
        corrected.append(spread(pattern))
        bare.append(spread(Pattern([c for c in pattern.commands if not isinstance(c, (X, Z))], pattern.inputs)))
    return np.array(corrected), np.array(bare)


def l1_against_l2(count: int, seed: int) -> tuple[int, int, int, int]:
    """Random weighted open graphs of 3 to 6 nodes (inputs measured): how many have a flow, in how many the L1 flow
    needs fewer feed-forward operations than the L2 flow, and the total numbers of operations of each.

    Asserts the two optimality properties: L1 has the least sum of ``|c_k|``, L2 the least sum of squares."""
    rng = np.random.default_rng(seed)
    flows = fewer = ops_l2 = ops_l1 = 0
    for _ in range(count):
        n = int(rng.integers(3, 7))
        edges = [(j, k, float(rng.choice([-1, 1]) * rng.uniform(0.5, 2)))
                 for j in range(n) for k in range(j + 1, n) if rng.random() < 0.5]  # fmt: skip
        nodes = rng.permutation(n)
        n_out = int(rng.integers(1, n))
        pool = nodes[n_out:]
        inputs = sorted(
            int(v) for v in rng.choice(pool, size=int(rng.integers(0, min(n_out, len(pool)) + 1)), replace=False)
        )
        og = OpenGraph(Graph.from_edges(n, edges), inputs=inputs, outputs=sorted(int(v) for v in nodes[:n_out]))
        l2, l1 = find_cv_flow(og, "l2"), find_cv_flow(og, "l1")
        assert (l2 is None) == (l1 is None)
        if l2 is None or l1 is None:
            continue
        for j in og.measured:
            a, b = l2.corrections[j].values(), l1.corrections[j].values()
            assert sum(map(abs, b)) <= sum(map(abs, a)) + 1e-9 and sum(v * v for v in a) <= sum(v * v for v in b) + 1e-9
        counts = [sum(isinstance(c, (X, Z)) for c in f.to_pattern(1.0).commands) for f in (l2, l1)]
        flows += 1
        fewer += counts[1] < counts[0]
        ops_l2, ops_l1 = ops_l2 + counts[0], ops_l1 + counts[1]
    return flows, fewer, ops_l2, ops_l1


def ladder_space(lengths: list[int]) -> tuple[list[int], list[int]]:
    """Live modes of the flow pattern of a ``2 x n`` grid (inputs on the left): standard form, space minimised."""
    before, after = [], []
    for n in lengths:
        flow = find_cv_flow(OpenGraph(graphs.grid(2, n), inputs=[0, n], outputs=[n - 1, 2 * n - 1]))
        assert flow is not None
        pattern = flow.to_pattern(1.0)
        before.append(pattern.standardize().max_space())
        after.append(pattern.minimize_space().max_space())
    return before, after


def two_mode_gate() -> Circuit:
    """The circuit of tutorial 11 and of the book: a squeezer on mode 0, then a beam splitter."""
    return Circuit(2, [ir.op("S", 0, r=0.4), ir.op("BS", (0, 1), theta=0.6, phi=0.2)])


def ordered_map(circuit: Circuit, r: float, unit_weights: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(X, d, Y)`` of the transpiled circuit at squeezing ``r``, rows in the order of the logical modes."""
    t = transpile(circuit, r, unit_weights)
    m = pattern_map(t.pattern)
    rows = [m.outputs.index(n) for n in t.outputs]
    rows += [len(rows) + k for k in rows]
    return m.X[rows], m.d[rows], m.Y[np.ix_(rows, rows)]


def gate_infidelity(rs: np.ndarray, unit_weights: bool = False) -> np.ndarray:
    """``1 − F`` of the averaged output of the two-mode gate's pattern, coherent input ``(0.5, 0.3i)``."""
    circuit = two_mode_gate()
    S, d = circuit.gaussian_map()
    coherent = GaussianState.coherent([0.5, 0.3j])
    ideal = GaussianState(S @ coherent.mean + d, S @ coherent.cov @ S.T)
    out = []
    for r in rs:
        X, dd, Y = ordered_map(circuit, float(r), unit_weights)
        assert np.abs(X - S).max() < 1e-11 and np.abs(dd - d).max() < 1e-11  # exact at every r
        out.append(1 - GaussianState(X @ coherent.mean + dd, X @ coherent.cov @ X.T + Y).fidelity(ideal))
    return np.array(out)


STUDY_DB = [8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0]


@cache
def random_gates_study() -> Sweep:
    """The sweep of the book: 12 random two-mode circuits of four gates, with weighted and unit-weight steps.

    Each trial transpiles its circuit at ``r = 2`` and ``r = 3``, checks that ``X`` and ``d`` are the circuit's and
    that ``Y(3) = e^{-2} Y(2)`` (the exact law of a deterministic pattern, column ``law``), and uses that law for the
    infidelity at each level of ``STUDY_DB``, for a squeezed input drawn from the trial's generator.
    """
    draw = np.random.default_rng(1806)
    circuits = [random_circuit(draw, 2, 4) for _ in range(12)]

    def trial(rng: np.random.Generator, circuit: int, weights: str) -> dict[str, float]:
        c, unit = circuits[circuit], weights == "unit"
        S, d = c.gaussian_map()
        X2, d2, Y2 = ordered_map(c, 2.0, unit)
        X3, d3, Y3 = ordered_map(c, 3.0, unit)
        assert max(np.abs(X - S).max() for X in (X2, X3)) < 1e-9 and max(np.abs(x - d).max() for x in (d2, d3)) < 1e-9
        law = float(np.abs(Y3 - math.exp(-2) * Y2).max() / max(float(np.abs(Y3).max()), 1e-300))
        Y0 = math.exp(4) * Y2
        state = GaussianState.squeezed(rng.uniform(0.0, 0.5, size=2), rng.uniform(-math.pi, math.pi, size=2))
        ideal = GaussianState(S @ state.mean + d, S @ state.cov @ S.T)
        row = {"ancillas": len(transpile(c, 1.0, unit).pattern.nodes) - 2, "noise0": float(np.trace(Y0)), "law": law}
        for db in STUDY_DB:
            Y = math.exp(-2 * float(cv.r_from_db(db))) * Y0
            out = GaussianState(S @ state.mean + d, S @ state.cov @ S.T + Y)
            row[f"inf{int(db)}"] = 1 - out.fidelity(ideal)
        return row

    return sweep(trial, {"circuit": list(range(12)), "weights": ["weighted", "unit"]}, seed=1807)


def steps_example() -> Pattern:
    """The pattern of the step figure: the CZ gadget of weight 0.7 at ``r = 1``, its inputs measured with
    ``β = 0.15`` and ``−0.1`` (the measurements of ``gadgets.cz_gadget`` with a shear added)."""
    gadget = gadgets.cz_gadget(1.0, 0.7)
    betas = {0: 0.15, 1: -0.1}
    commands = [M(c.node, 0.0, betas[c.node]) if isinstance(c, M) else c for c in gadget.commands]
    return Pattern(commands, gadget.inputs)


def qubit_chain(thetas: tuple[float, float, float], outcomes: dict[str, int] | None = None) -> ir.Program:
    """Tutorial 14's chain: ``RY(0.9)|0⟩`` on qubit 0, ``|+⟩`` on 1-3, CZs, three adapted XY measurements, the
    corrections ``X^(s1 + s3)`` and ``Z^s2``; the output is ``H RZ(−θ3) H RZ(−θ2) H RZ(−θ1)`` of the input."""
    t1, t2, t3 = thetas
    s1, s2, s3 = ir.ref("s1"), ir.ref("s2"), ir.ref("s3")
    ops = [ir.op("qRY", 0, theta=0.9), *(ir.op("qPlus", q) for q in (1, 2, 3))]
    ops += [ir.op("qCZ", (q, q + 1)) for q in range(3)]
    ops += [
        ir.op("qMeasure", 0, plane="XY", angle=t1, label="s1"),
        ir.op("qMeasure", 1, plane="XY", angle=t2 * (1 - 2 * s1), label="s2"),
        ir.op("qMeasure", 2, plane="XY", angle=t3 * (1 - 2 * s2), label="s3"),
        ir.op("qX", 3, power=s1 + s3),
        ir.op("qZ", 3, power=s2),
    ]
    program = ir.Program(4, ops)
    return program if outcomes is None else backends.with_outcomes(program, outcomes)


def chain_target(thetas: tuple[float, float, float]) -> np.ndarray:
    """``H RZ(−θ3) H RZ(−θ2) H RZ(−θ1) RY(0.9)|0⟩``, the output the chain should give."""
    psi = StateVector.zero(1).apply(gates.ry(0.9), [0])
    for t in thetas:
        psi = psi.apply(gates.H @ gates.rz(-t), [0])
    return psi.vector


QUBIT_THETAS = (1.848, -1.815, 1.926)


def qubit_chain_noise(ps: np.ndarray, qubits: tuple[int, ...]) -> np.ndarray:
    """Fidelity of the chain's output (zero branch) with the target when every qubit of ``qubits`` is depolarised
    with probability ``p`` after the CZs."""
    target = chain_target(QUBIT_THETAS)
    out = []
    for p in ps:
        ops = list(qubit_chain(QUBIT_THETAS, {"s1": 0, "s2": 0, "s3": 0}).ops)
        ops[7:7] = [ir.op("qDepolarizing", q, p=float(p)) for q in qubits]  # after the three CZs
        rho = backends.run(ir.Program(4, ops)).state
        assert isinstance(rho, DensityMatrix)
        out.append(float(np.real(np.vdot(target, rho.matrix @ target))))
    return np.array(out)


def qubit_wires(thetas: tuple[float, ...]) -> qp.QubitPattern:
    """Tutorial 15's pattern: one wire per angle, each corrected at once (``X`` on its output); input node 0."""
    commands: list = []
    for k, t in enumerate(thetas):
        commands += [qp.N(k + 1), qp.E(k, k + 1), qp.M(k, "XY", t), qp.X(k + 1, {k})]
    return qp.QubitPattern(commands, [0])


QUBIT_INPUT = (ir.op("qZero", 0), ir.op("qRY", 0, theta=0.9))  # the input of tutorial 14's chain


def qubit_cnot() -> qp.QubitPattern:
    """The CNOT of the measurement calculus: control 0, target 1 to 3, X measurements of 1 and 2."""
    E, M, N, X, Z = qp.E, qp.M, qp.N, qp.X, qp.Z
    return qp.QubitPattern([N(2), N(3), E(0, 2), E(1, 2), E(2, 3), M(1), M(2), X(3, {2}), Z(3, {1}), Z(0, {1})], [0, 1])


def worst_branch(pattern: qp.QubitPattern, inputs: tuple, target: np.ndarray) -> float:
    """``max 1 − |⟨target|out⟩|`` over every branch of ``pattern``, each branch post-selected; every branch must have
    probability ``2^-k``."""
    program = qp.to_program(pattern, inputs)
    k = len(pattern.measured)
    worst = 0.0
    for bits in itertools.product((0, 1), repeat=k):
        result = backends.run(program, outcomes={f"m{j}": b for j, b in zip(pattern.measured, bits, strict=True)})
        assert isinstance(result.state, StateVector)
        assert abs(math.exp(result.log_density) - 2.0**-k) < 1e-12
        worst = max(worst, 1 - abs(np.vdot(target, result.state.vector)))
    return worst


def branch_spread(pattern: qp.QubitPattern) -> float:
    """Distance ``1 − |⟨first|other⟩|`` of the branches of ``pattern`` from the one of outcomes 0, its largest value,
    with a different input state on each input; every branch must have probability ``2^-k``."""
    inputs: tuple = ()
    for k, n in enumerate(pattern.inputs):
        inputs += (ir.op("qZero", n), ir.op("qRY", n, theta=1.1 - 0.5 * k), ir.op("qRZ", n, theta=0.4 + 0.3 * k))
    zeros = {f"m{j}": 0 for j in pattern.measured}
    first = backends.run(qp.to_program(pattern, inputs), outcomes=zeros).state
    assert isinstance(first, StateVector)
    return worst_branch(pattern, inputs, first.vector)


def g_flow_without_cv_flow() -> OpenGraph:
    """The seven-node graph of chapter "Qubit flows": a g-flow of two layers, no CV flow."""
    edges = [(0, 1), (0, 3), (1, 5), (2, 4), (2, 5), (3, 4), (3, 6), (4, 6)]
    return OpenGraph(graphs.Graph.from_edges(7, edges), inputs=[], outputs=[1, 2, 3])


CHAIN_LENGTH, CHAIN_DRAWS = 20, 40


def chain_rounds() -> tuple[int, np.ndarray]:
    """Rounds of a chain of ``CHAIN_LENGTH`` measured nodes: with planes only, and, for each number of general angles
    (rows) and random placement (columns), with the other nodes measured along ``X``."""
    og = OpenGraph(graphs.line(CHAIN_LENGTH + 1), inputs=[0], outputs=[CHAIN_LENGTH])
    planes = find_qubit_flow(og)
    assert planes is not None
    rng = np.random.default_rng(316)
    rounds = np.zeros((CHAIN_LENGTH + 1, CHAIN_DRAWS), dtype=int)
    for general in range(CHAIN_LENGTH + 1):
        for k in range(CHAIN_DRAWS):
            kept = set(rng.choice(CHAIN_LENGTH, size=general, replace=False).tolist())
            flow = find_qubit_flow(og, {u: "XY" if u in kept else "X" for u in range(CHAIN_LENGTH)})
            assert flow is not None
            rounds[general, k] = flow.depth
    return planes.depth, rounds


LADDER_COLUMNS, LADDER_RUNGS, LADDER_DRAWS = 9, (1, 4, 6), 20
LADDER_GENERAL = {6: 0.7, 11: -1.2}  # the two angles of the figure that are not multiples of π/2


def ladder_graph() -> OpenGraph:
    """Two wires of ``LADDER_COLUMNS`` nodes (wire ``w``, column ``c`` is node ``2c + w``) with CZ rungs."""
    edges = [(2 * c + w, 2 * c + 2 + w) for w in (0, 1) for c in range(LADDER_COLUMNS - 1)]
    edges += [(2 * c, 2 * c + 1) for c in LADDER_RUNGS]
    n = 2 * LADDER_COLUMNS
    return OpenGraph(graphs.Graph.from_edges(n, edges), inputs=[0, 1], outputs=[n - 2, n - 1])


def ladder(rng: np.random.Generator, general: dict[int, float]) -> tuple[qp.QubitPattern, dict[int, float]]:
    """The flow pattern of the ladder and its angles: those of ``general``, random multiples of ``π/2`` elsewhere."""
    og = ladder_graph()
    angles = {u: general.get(u, float(rng.integers(4)) * math.pi / 2) for u in og.measured}
    flow = find_qubit_flow(og)
    assert flow is not None
    return flow.to_pattern({u: ("XY", a) for u, a in angles.items()}), angles


def ladder_target(angles: dict[int, float], psi: np.ndarray) -> np.ndarray:
    """The circuit of the ladder applied to ``psi``, as matrices: the rungs, then ``H RZ(−angle)`` on each wire."""
    for c in range(LADDER_COLUMNS - 1):
        if c in LADDER_RUNGS:
            psi = gates.CZ @ psi
        psi = np.kron(*(gates.H @ gates.rz(-angles[2 * c + w]) for w in (0, 1))) @ psi
    return psi


@cache
def ladder_sizes() -> np.ndarray:
    """``[general angles, draw, (nodes, space, nodes left, space left)]`` for random ladders, the general angles on
    random nodes; space is after ``minimize_space``."""
    rng = np.random.default_rng(417)
    measured = ladder_graph().measured
    rows = []
    for general in range(0, len(measured) + 1, 2):
        for _ in range(LADDER_DRAWS):
            chosen = rng.choice(measured, size=general, replace=False)
            full, _ = ladder(rng, {int(u): float(rng.uniform(0.2, 1.3)) for u in chosen})
            left = remove_pauli_measurements(full).pattern
            assert len(left.nodes) <= 4 + general
            rows.append([f for p in (full, left) for f in (len(p.nodes), p.minimize_space().max_space())])
    return np.array(rows).reshape(-1, LADDER_DRAWS, 4)


MAXCUT_SIDES = ((0, 1), (1, 2), (2, 3), (3, 0))
CIRCUIT_DRAWS = 20


def maxcut_circuit() -> QubitCircuit:
    """One step of the optimisation of the cut of a square (tutorial 18), with ``gamma`` and ``beta`` free."""
    gamma, beta = ir.Parameter("gamma"), ir.Parameter("beta")
    mixer = [ir.op("qRX", k, theta=2 * beta) for k in range(4)]
    return QubitCircuit(4, [*(ir.op("qRZZ", side, theta=-gamma) for side in MAXCUT_SIDES), *mixer])


def from_plus(circuit: QubitCircuit) -> tuple[qp.QubitPattern, list[int]]:
    """The pattern of ``circuit`` with its inputs prepared in ``|+>``, and the output axis of each qubit."""
    pattern, outputs = transpile_qubits(circuit)
    n = circuit.num_qubits
    return qp.QubitPattern([*(qp.N(k) for k in range(n)), *pattern.commands]), [
        sorted(outputs).index(x) for x in outputs
    ]


def maxcut_cut(pattern: qp.QubitPattern, axes: list[int], gamma: float, beta: float, rng: np.random.Generator) -> float:
    """Mean number of cut sides in the output of one run of the pattern."""
    run = backends.run(qp.to_program(pattern.bind(gamma=gamma, beta=beta)), "statevector", rng=rng)
    probabilities = np.abs(run.state.vector.reshape((2,) * 4).transpose(axes)) ** 2
    bits = np.indices((2,) * 4)
    return float(sum((probabilities * (bits[a] != bits[b])).sum() for a, b in MAXCUT_SIDES))


@cache
def circuit_sizes() -> np.ndarray:
    """``[gates, draw, (nodes without merging, measured, left without Pauli measurements)]`` for random circuits of
    CX, H and rotations by any angle on four qubits started in ``|+>``."""
    rng = np.random.default_rng(518)
    rows = []
    for count in range(0, 41, 5):
        for _ in range(CIRCUIT_DRAWS):
            gates_ = []
            for _ in range(count):
                name = str(rng.choice(["qH", "qCX", "qRX", "qRY", "qRZ"]))
                where = tuple(int(q) for q in rng.permutation(4)[: 2 if name == "qCX" else 1])
                gates_.append(ir.op(name, where, **({"theta": float(rng.uniform(0.2, 1.3))} if "R" in name else {})))
            circuit = QubitCircuit(4, gates_)
            plain = sum({"qH": 1, "qCZ": 0}.get(h.name, 2) for g in circuit for h in _as_rotations(g))
            pattern, _ = from_plus(circuit)
            left = remove_pauli_measurements(pattern).pattern
            rotations = sum("qR" in g.name for g in circuit)
            assert len(left.measured) <= rotations and len(pattern.measured) <= plain
            rows.append([plain, len(pattern.measured), len(left.measured)])
    return np.array(rows).reshape(-1, CIRCUIT_DRAWS, 3)


def pattern_cells(pattern: qp.QubitPattern) -> str:
    """The commands of ``pattern`` as one ``\\code`` box each, so that a table cell can break between them."""
    return " ".join(f"\\mbox{{\\code{{{qp._text(c)}}}}}" for c in pattern.commands)


def compute_values() -> dict[str, str]:
    """``{macro name: formatted value}``; every entry is asserted against a reference first."""
    out: dict[str, str] = {}

    out["valDbPerNeper"] = f"{cv.DB_PER_NEPER:.3f}"
    assert math.isclose(cv.DB_PER_NEPER, 20 / math.log(10))

    # lossy squeezer (chapter on the ledger)
    led = lossy_squeezer()
    rows = {row.label: row.variance for row in led.budget()}
    assert math.isclose(rows["signal"], 0.72 * math.exp(-2.0))
    assert math.isclose(rows["escape"], 0.08) and math.isclose(rows["detector"], 0.2)
    measured = float(cv.db_from_variance(led.state.cov[0, 0]))
    assert math.isclose(measured, 10 * math.log10(0.72 * math.exp(-2.0) + 0.28))
    out["valLedgerSignal"] = f"{rows['signal']:.4f}"
    out["valLedgerDb"] = f"{measured:.2f}"
    out["valLedgerLost"] = f"{cv.DB_PER_NEPER + measured:.2f}"
    out["valLedgerEsc"] = f"{led.db_recovered('escape'):.2f}"
    out["valLedgerDet"] = f"{led.db_recovered('detector'):.2f}"
    out["valLedgerBoth"] = f"{led.db_recovered('escape') + led.db_recovered('detector'):.2f}"

    # sources
    sm = default_supermodes()
    out["valGridN"] = str(sm.grid.size)
    out["valSchmidtK"] = f"{sm.schmidt_number:.1f}"
    out["valSchmidtKept"] = str(sm.kept)
    out["valSchmidtFirst"] = f"{sm.coefficients[0]:.3f}"
    assert math.isclose(float(np.sum(sm.coefficients**2)), 1.0, rel_tol=1e-12)

    opo = sources.SPOPO.from_cavity(sm)
    sq, anti = opo.output().quadrature_db()
    sig = 0.5
    x = sources.DEFAULT_ANALYSIS_FREQUENCY / opo.linewidth
    eta = opo.escape_efficiency
    assert math.isclose(10 ** (sq[0] / 10), 1 - eta * 4 * sig / ((1 + sig) ** 2 + x**2), rel_tol=1e-12)
    assert math.isclose(10 ** (anti[0] / 10), 1 + eta * 4 * sig / ((1 - sig) ** 2 + x**2), rel_tol=1e-12)
    out["valOpoEta"] = f"{eta:.3f}"
    out["valOpoGammaMHz"] = f"{u.hertz(opo.linewidth) / u.MHZ:.2f}"
    out["valOpoSq"] = f"{sq[0]:.2f}"
    out["valOpoAnti"] = f"{anti[0]:.2f}"
    out["valOpoSqLast"] = f"{sq[-1]:.2f}"

    guide = sources.Waveguide(sm)
    gsq, ganti = guide.output().quadrature_db()
    a = guide.attenuation_length
    vx = 0.5 * (math.exp(-(2 + a)) + a * (1 - math.exp(-(2 + a))) / (2 + a))  # r = 1, before the coupler
    assert math.isclose(10 ** (gsq[0] / 10), 0.9 * 2 * vx + 0.1, rel_tol=1e-12)
    out["valWgEtaProp"] = f"{guide.propagation_transmissivity:.3f}"
    out["valWgEtaEff"] = f"{guide.effective_transmissivity()[0]:.3f}"
    out["valWgSq"] = f"{gsq[0]:.2f}"
    out["valWgAnti"] = f"{ganti[0]:.2f}"

    # calibration of the published -0.45 dB / +0.7 dB reading under pure loss
    fit = excess.calibrate(-0.45, 0.7)
    vm, vp = 10**-0.045, 10**0.07
    assert math.isclose(fit.efficiency, (vp - 1) * (1 - vm) / (vp + vm - 2), rel_tol=1e-12)
    out["valCalR"] = f"{fit.r:.3f}"
    out["valCalEta"] = f"{fit.efficiency:.3f}"
    out["valCalRdB"] = f"{cv.db_from_r(fit.r):.2f}"

    # heralded photon, r = 0.5, detector efficiency 0.6
    lam2 = math.tanh(0.5) ** 2
    h = photon.herald(GaussianState.two_mode_squeezed(0.5), [1], [1], 25, efficiency=0.6)
    assert math.isclose(h.probability, 0.6 * lam2 * (1 - lam2) / (1 - 0.4 * lam2) ** 2, rel_tol=1e-10)
    assert math.isclose(h.dm[1, 1].real, (1 - 0.4 * lam2) ** 2, rel_tol=1e-10)
    out["valHeraldP"] = f"{h.probability:.4f}"
    out["valHeraldF"] = f"{h.dm[1, 1].real:.4f}"

    # feed-forward: teleportation with gain tanh r, r = 0.8, alpha = 0.5 + 0.3i, 20 sampled runs
    r, alpha = 0.8, 0.5 + 0.3j
    expected = GaussianState.coherent(math.tanh(r) * alpha)
    rng = np.random.default_rng(612)
    program = teleportation(r, math.tanh(r), alpha)
    runs = [backends.run(program, rng=rng) for _ in range(20)]
    dev = max(
        max(float(np.abs(x.state.mean - expected.mean).max()), float(np.abs(x.state.cov - expected.cov).max()))
        for x in runs
    )
    assert dev < 1e-12 and len({x.outcome("u").value for x in runs}) == 20
    out["valTeleTanhDev"] = sci(max(dev, 1e-16))
    fock = backends.run(teleportation(0.35, math.tanh(0.35), 0.3 + 0.1j, u=0.4, v=-0.3), "fock", cutoff=14).state
    mean_f, cov_f = fock.moments()
    small = GaussianState.coherent(math.tanh(0.35) * (0.3 + 0.1j))
    fock_err = max(float(np.abs(mean_f - small.mean).max()), float(np.abs(cov_f - small.cov).max()))
    assert fock_err < 1e-8
    out["valTeleFockErr"] = sci(fock_err)
    # unit gain at r = 1: fidelity 1/(1 + e^{-2}); the efficiency at which detector noise equals it
    out["valTeleFidOne"] = f"{1 / (1 + math.exp(-2)):.3f}"
    out["valTeleBreakEven"] = f"{1 / (1 + math.exp(-2)):.3f}"
    assert math.isclose((1 - 1 / (1 + math.exp(-2))) / (1 / (1 + math.exp(-2))), math.exp(-2))
    # CZ wire: decay rate of the distance to S(ln w) F between r = 3.5 and 4
    w = 2.0
    S = cv.squeezing(math.log(w)) @ cv.fourier()
    inp = GaussianState.from_symplectic(cv.squeezing(0.3, 0.8), mean=[0.4, -0.2])
    target = GaussianState(S @ inp.mean, S @ inp.cov @ S.T)

    def distance(rr: float) -> float:
        st = backends.run(cz_wire(rr, w, 0.9)).state
        return max(float(np.abs(st.mean - target.mean).max()), float(np.abs(st.cov - target.cov).max()))

    rate = math.log(distance(3.5) / distance(4.0)) / 0.5
    assert abs(rate - 2.0) < 0.05
    out["valWireRate"] = f"{rate:.3f}"
    out["valWireDist"] = sci(distance(4.0), 1)

    # shaped local oscillator mis-shaped by 30 degrees towards an empty mode: a loss of cos^2(30 deg)
    theta, r0 = math.radians(30), 1.0
    lo = [math.cos(theta), math.sin(theta)]
    program = ir.Program(2) >> ir.op("Squeezed", 0, r=r0) >> ir.op("HomodyneLO", (0, 1), lo=lo, label="b")
    density = backends.run(program, outcomes="zero").outcome("b").density
    variance = 1 / (2 * math.pi * density**2)  # the zero-branch density is the Gaussian's peak
    eta_mm = math.cos(theta) ** 2
    assert math.isclose(variance, eta_mm * math.exp(-2 * r0) / 2 + (1 - eta_mm) / 2, rel_tol=1e-12)
    out["valMismatchEta"] = f"{eta_mm:.2f}"
    out["valMismatchDb"] = f"{10 * math.log10(variance / 0.5):.2f}"
    out["valMatchedDb"] = f"{10 * math.log10(math.exp(-2 * r0)):.2f}"

    # graph states (S14): a 2 x 3 lattice squeezed by 10 dB
    A = graphs.grid(2, 3)
    rg = float(cv.r_from_db(10.0))
    eps = math.exp(-2 * rg)
    state = graph_states.canonical_graph_state(A, rg)
    null = graph_states.nullifier_covariance(state, A)
    assert np.allclose(null, eps / 2 * np.eye(6), rtol=0, atol=1e-13)
    out["valGraphR"] = f"{rg:.4f}"
    out["valGraphNull"] = f"{eps / 2:.3f}"
    err_can = graph_states.approximation_error(graph_states.canonical_graph(A, rg))
    assert math.isclose(err_can, 6 * eps / 2, rel_tol=1e-12)
    lam = la.eigvalsh(A.adjacency)
    err_lab = graph_states.approximation_error(graph_states.interferometer_graph(A, rg))
    assert math.isclose(err_lab, float(np.sum(eps * (1 + lam**2) / (1 + eps**2 * lam**2))) / 2, rel_tol=1e-12)
    out["valGraphErrCan"] = f"{err_can:.3f}"
    out["valGraphErrLab"] = f"{err_lab:.3f}"
    can, lab = recipes(A, np.linspace(0.3, 2.0, 30))
    lo, hi = max(can[0, 0], lab[0, 0]), min(can[-1, 0], lab[-1, 0])
    grid_db = np.linspace(lo, hi, 50)
    ratio = np.interp(grid_db, lab[:, 0], lab[:, 1]) / np.interp(grid_db, can[:, 0], can[:, 1])
    assert ratio.max() < 1.0
    out["valGraphDbLo"], out["valGraphDbHi"] = f"{lo:.1f}", f"{hi:.1f}"
    out["valGraphRatioLo"], out["valGraphRatioHi"] = f"{ratio.min():.2f}", f"{ratio.max():.2f}"
    out["valGraphCanDb"] = f"{largest_squeezing_db(state):.1f}"
    # loss at which the pair witnesses stop certifying every cut: eta* = 3 / (7 - 2 eps) (a cut with one
    # degree-3 node, whose best pair links it to a degree-2 neighbour)
    lo_eta, hi_eta = 0.2, 0.9
    for _ in range(60):
        mid = (lo_eta + hi_eta) / 2
        lo_eta, hi_eta = (lo_eta, mid) if witnesses.fully_inseparable(lossy(state, mid), A) else (mid, hi_eta)
    eta_star = 3 / (7 - 2 * eps)
    assert abs(hi_eta - eta_star) < 1e-12
    assert all(lossy(state, eta_star * 0.98).log_negativity([k]) > 0 for k in range(6))
    out["valGraphEtaStar"] = f"{eta_star:.3f}"
    # the one-edge wire through the graph rules: output -1/(t + cot theta) + i e^{-2r}
    t, theta, rw = 0.4 + 0.7j, 1.1, 1.0
    wire = graph_rules.homodyne(np.array([[t, 1.0], [1.0, 1j * math.exp(-2 * rw)]]), 0, theta).adjacency[0, 0]
    assert abs(wire - (-1 / (t + 1 / math.tan(theta)) + 1j * math.exp(-2 * rw))) < 1e-14

    # patterns (S15): the wire against squeezing; exponents fitted on r in [1.8, 3], where the corrections of
    # relative size e^{-2r} are a few per cent
    rs = np.linspace(1.8, 3.0, 6)
    moments, single, averaged = wire_sweep(rs)
    slopes = [-np.polyfit(rs, np.log(y), 1)[0] for y in (moments, averaged, single)]
    assert abs(slopes[0] - 2) < 0.05 and abs(slopes[1] - 2) < 0.05 and abs(slopes[2] - 4) < 0.05
    out["valPatSlopeMom"], out["valPatSlopeAvg"], out["valPatSlopeOne"] = (f"{v:.2f}" for v in slopes)
    r15 = float(cv.r_from_db(15.0))
    _, s15, a15 = wire_sweep(np.array([r15]))
    out["valPatRFifteen"] = f"{r15:.3f}"
    out["valPatNoiseFifteen"] = f"{math.exp(-2 * r15) / 2:.4f}"
    out["valPatFidOneFifteen"] = f"{1 - s15[0]:.5f}"
    out["valPatFidAvgFifteen"] = f"{1 - a15[0]:.4f}"
    assert s15[0] < a15[0] ** 1.5  # one outcome is far closer to the ideal than the average
    # CZ gadget at r = 3, with and without its Z corrections
    g = 0.7
    cz = gadgets.cz_gadget(3.0, g)
    two = [
        ir.op("Squeezed", 0, r=0.3),
        ir.op("Squeezed", 1, r=0.5, phi=1.2),
        ir.op("X", 0, s=0.4),
        ir.op("Z", 1, t=-0.3),
    ]
    pair = backends.run(ir.Program(["n0", "n1"], two)).state
    values = {"m0": 0.25, "m1": -0.6}
    f_cz = gadgets.fidelity_to_ideal(backends.run(to_program(cz, two), outcomes=values).state, pair, gadgets.cz_map(g))
    no_z = Pattern([c for c in cz.commands if not isinstance(c, Z)], cz.inputs)
    f_no = gadgets.fidelity_to_ideal(
        backends.run(to_program(no_z, two), outcomes=values).state, pair, gadgets.cz_map(g)
    )
    assert 1 - f_cz < 1e-4 and f_no < 0.95
    out["valPatCzFid"] = f"{f_cz:.6f}"
    out["valPatCzNoZ"] = f"{f_no:.3f}"
    # the standard form of a three-step chain gives the same state as the chain
    chain = gadgets.chain(3.0, [(0.2, -0.1), (0.0, 0.4), (0.5, -0.3)], 1.3)
    vals = {"m0": 0.3, "m1": -0.8, "m2": 0.5}
    a_st = backends.run(to_program(chain), outcomes=vals).state
    b_st = backends.run(to_program(chain.standardize()), outcomes=vals).state
    gap = max(float(np.abs(a_st.mean - b_st.mean).max()), float(np.abs(a_st.cov - b_st.cov).max()))
    assert gap < 1e-11 and not chain.is_standard and chain.standardize().is_standard

    # CV flow (S16): the corrections of Fig. 2 of Booth and Markham against the fractions printed there
    flow = find_cv_flow(figure_2())
    assert flow is not None and flow.layers == ((6, 7, 8), (3, 4, 5), (0, 1, 2))
    paper = {0: (2 / 9, 1 / 3, -1 / 3), 1: (-2 / 9, 2 / 3, 1 / 3), 2: (1 / 18, -1 / 6, 1 / 6),
             3: (2 / 7, 1 / 7, -1 / 7), 4: (1 / 14, -3 / 14, 3 / 14), 5: (-2 / 7, 6 / 7, 1 / 7)}  # fmt: skip
    gap = max(
        abs(flow.corrections[j].get(k, 0.0) - v)
        for j, vs in paper.items()
        for k, v in zip((3, 4, 5) if j < 3 else (6, 7, 8), vs, strict=True)
    )
    assert gap < 1e-12
    out["valFlowFigTwoGap"] = sci(max(gap, 1e-16))
    # the Z correction on node 7 after M0: (A c)_7 = A_73 c_3 + A_75 c_5 = 2/9 - 1/3 = -1/9
    assert abs(flow.z_corrections(0)[7] + 1 / 9) < 1e-12
    # the hexagon: no causal flow, a CV flow of one layer with c = (1/2, -1/2, 1/2)
    hexagon = OpenGraph(graphs.ring(6), inputs=[], outputs=[1, 3, 5])
    hex_flow = find_cv_flow(hexagon)
    assert causal_flow(hexagon) is None and hex_flow is not None and hex_flow.depth == 1
    assert max(abs(hex_flow.corrections[0][k] - v) for k, v in zip((1, 3, 5), (0.5, -0.5, 0.5), strict=True)) < 1e-12
    # determinism: the corrected spread falls as e^{-2r} (fit on r in [3, 5]), the uncorrected one does not fall
    rs = np.linspace(3.0, 5.0, 5)
    corrected, bare = flow_spread(rs)
    slope = -np.polyfit(rs, np.log(corrected), 1)[0]
    assert abs(slope - 2) < 0.05 and bare.min() > 1
    out["valFlowSlope"] = f"{slope:.2f}"
    out["valFlowSpreadFive"] = sci(corrected[-1], 1)
    out["valFlowBareFive"] = f"{bare[-1]:.2f}"
    # L1 against L2 on 150 random graphs
    flows, fewer, ops_l2, ops_l1 = l1_against_l2(150, 1016)
    assert 0 < fewer < flows and ops_l1 < ops_l2
    out["valFlowRandomFlows"], out["valFlowLOneFewer"] = str(flows), str(fewer)
    out["valFlowOpsLTwo"], out["valFlowOpsLOne"] = str(ops_l2), str(ops_l1)
    # space: ladders hold three live modes whatever their length; Fig. 2 goes from 9 to 5
    before, after = ladder_space(list(range(2, 9)))
    assert before == [2 * n for n in range(2, 9)] and after == [3] * 7
    small = flow.to_pattern(1.0)
    out["valFlowSpaceBefore"] = str(small.standardize().max_space())
    out["valFlowSpaceAfter"] = str(small.minimize_space().max_space())
    assert (small.standardize().max_space(), small.minimize_space().max_space()) == (9, 5)
    # signal shifting: the standard form of the Fig. 2 pattern has three outcome-dependent settings, none after
    standard = flow.to_pattern(2.0, {j: (0.1 * j, 0.05) for j in range(6)}).standardize()
    shifted, _ = standard.shift_signals()

    def adaptive(p: Pattern) -> int:
        return sum(isinstance(v, ir.Poly) for c in p.commands if isinstance(c, M) for v in (c.alpha, c.beta, c.gamma))

    assert (adaptive(standard), adaptive(shifted)) == (3, 0)
    out["valFlowAdaptive"] = str(adaptive(standard))

    # circuits (S17): the four-step decomposition of F and of a matrix with c = 0
    assert gadgets.shear_steps(cv.fourier())[0] == 0.0 and gadgets.shear_steps(np.eye(2))[0] == 1.0
    # the two-mode gate: size of its pattern, noise exponent, squeezing for F = 0.99
    gate = two_mode_gate()
    t = transpile(gate, 1.0)
    out["valCircAncillas"] = str(len(t.pattern.nodes) - gate.num_modes)
    out["valCircAncillasUnit"] = str(len(transpile(gate, 1.0, unit_weights=True).pattern.nodes) - gate.num_modes)
    rs = np.linspace(2.5, 4.0, 7)
    noise = [float(np.trace(ordered_map(gate, float(r))[2])) for r in rs]
    slope = -np.polyfit(rs, np.log(noise), 1)[0]
    assert abs(slope - 2) < 1e-6  # every share is exactly proportional to e^{-2r} for a deterministic pattern
    out["valCircNoiseSlope"] = f"{slope:.4f}"
    grid = np.linspace(0.5, 4.0, 15)
    for key, unit in (("valCircDbNinetyNine", False), ("valCircDbNinetyNineUnit", True)):
        infid = gate_infidelity(grid, unit)
        assert infid.min() < 0.01 < infid.max()
        out[key] = f"{float(np.interp(0.99, 1 - infid, cv.db_from_r(grid))):.1f}"
    # the choice of correction: L1 and L2 of a sequential order with a real choice give the same map
    og = OpenGraph(Graph.from_edges(4, [(0, 2, 1.8), (1, 3, 0.9), (2, 3, -1.8)]), inputs=[1, 2], outputs=[0, 3])
    maps = [pattern_map(check_order(og, [2, 1], method).to_pattern(1.0)) for method in ("l2", "l1")]
    assert np.allclose(maps[0].X, maps[1].X, rtol=0, atol=1e-12) and np.allclose(
        maps[0].Y, maps[1].Y, rtol=0, atol=1e-12
    )
    # the wire's map is its closed form, and the shares of a chain sum to Y
    wire = pattern_map(gadgets.wire(1.5, 1.3, 0.3, 0.2))
    assert np.allclose(wire.Y, np.diag([0.0, math.exp(-3.0) / 2]), rtol=0, atol=1e-12)
    chain_map = pattern_map(gadgets.chain(1.0, [(0.2, -0.1), (0.0, 0.4), (0.5, 0.3)]))
    assert np.allclose(sum(s.cov for s in chain_map.shares), chain_map.Y, rtol=0, atol=1e-12)
    # pre-contraction of the transpiled gate after signal shifting: same output for the same outcomes
    shifted, _ = t.pattern.standardize().shift_signals()
    pc = precontract(shifted)
    out["valCircRemoved"], out["valCircResource"] = str(len(pc.removed)), str(len(pc.resource_nodes))
    rng = np.random.default_rng(1117)
    outcomes = {f"m{j}": float(rng.normal(0, 3)) for j in shifted.measured}
    inputs = [ir.op("Coherent", 0, alpha=0.5), ir.op("Squeezed", 1, r=0.2, phi=1.0)]
    a = backends.run(to_program(shifted, inputs), outcomes=outcomes).state
    rest = {k: v for k, v in outcomes.items() if int(k[1:]) not in pc.removed}
    b = backends.run(pc.to_program(inputs, outcomes), outcomes=rest).state
    assert max(float(np.abs(a.mean - b.mean).max()), float(np.abs(a.cov - b.cov).max())) < 1e-10
    # experiments (S18): the study of random gates
    study = random_gates_study()
    assert len(study) == 24 and float(study.column("law").max()) < 1e-9
    out["valExpTrials"], out["valExpCircuits"] = str(len(study)), "12"
    out["valExpLaw"] = sci(float(study.column("law").max()))
    weighted, unit = study.where(weights="weighted"), study.where(weights="unit")
    assert np.all(weighted.column("ancillas") <= unit.column("ancillas"))  # same circuit order in both
    assert np.all(weighted.column("noise0") <= unit.column("noise0"))
    coefficients = weighted.column("noise0")[weighted.column("noise0") > 0]
    out["valExpCoefRatio"] = f"{float(coefficients.max() / coefficients.min()):.0f}"
    medians = {w: float(np.median(study.where(weights=w).column("inf20"))) for w in ("weighted", "unit")}
    assert medians["weighted"] < medians["unit"]
    out["valExpMedianW"], out["valExpMedianU"] = f"{medians['weighted']:.3f}", f"{medians['unit']:.3f}"
    again = study.rows[5]
    assert Sweep.from_json(study.to_json()) == study and study.generator(5).uniform(0.0, 0.5) == np.random.default_rng(
        np.random.SeedSequence(1807).spawn(24)[5]
    ).uniform(0.0, 0.5)
    assert again["trial"] == 5
    # the pattern step by step: every step against the Schur complement written by hand
    steps = measurement_steps(steps_example())
    err = 0.0
    for before, after in zip(steps[:-1], steps[1:], strict=True):
        Zb = before.graph.adjacency.astype(complex)
        k = before.nodes.index(after.measured)
        keep = [j for j in range(len(before.nodes)) if j != k]
        z = Zb[k, k] + 2 * after.setting.beta
        expected = Zb[np.ix_(keep, keep)] - np.outer(Zb[keep, k], Zb[k, keep]) / z
        err = max(err, float(np.abs(after.graph.adjacency - expected).max()))
    assert err < 1e-12
    out["valStepFrames"], out["valStepSchur"] = str(len(steps)), sci(err) if err > 0 else "0"
    # qubits (Q1): the Clifford group, the oracle, the chain on every branch, noise on the output
    table = clifford.MULTIPLY
    triples = sum(
        table[table[i][j]][k] == table[i][table[j][k]] for i in range(24) for j in range(24) for k in range(24)
    )
    assert triples == 24**3 and len(set(clifford.INVERSE)) == 24
    out["valQubitTriples"] = str(triples)
    psi = StateVector.plus(3).apply(gates.CZ, [0, 2]).apply(gates.ry(0.4), [1]).apply(gates.CX, [2, 1])
    ref = qubit_dense.apply(
        qubit_dense.apply(
            qubit_dense.apply(np.full(8, 8**-0.5, dtype=complex), qubit_dense.gate("CZ"), [0, 2]),
            qubit_dense.gate("RY", theta=0.4),
            [1],
        ),
        qubit_dense.gate("CX"),
        [2, 1],
    )
    deviation = float(np.abs(psi.vector - ref).max())
    assert deviation < 1e-12
    out["valQubitOracle"] = sci(deviation) if deviation > 0 else "0"
    target = chain_target(QUBIT_THETAS)
    worst = 0.0
    for bits in itertools.product((0, 1), repeat=3):
        result = backends.run(qubit_chain(QUBIT_THETAS, dict(zip(("s1", "s2", "s3"), bits, strict=True))))
        assert isinstance(result.state, StateVector) and result.backend == "statevector"
        assert abs(math.prod(o.density for o in result.outcomes) - 1 / 8) < 1e-12
        worst = max(worst, 1 - abs(np.vdot(target, result.state.vector)))
    assert worst < 1e-12
    out["valQubitChainWorst"] = sci(max(worst, 1e-16))
    k = clifford.index_of(gates.H @ gates.rz(0.0) @ gates.H @ gates.rz(-math.pi / 2) @ gates.H @ gates.rz(0.0))
    assert k == 21  # angles (0, π/2, 0); tutorial 14 checks the chain against qClifford(21)
    out["valQubitCliffordIndex"], out["valQubitCliffordName"] = str(k), clifford.NAMES[k].replace("SDG", "S^\\dagger")
    ps = np.array([0.3])
    f_output, f_all = qubit_chain_noise(ps, (3,))[0], qubit_chain_noise(ps, (0, 1, 2, 3))[0]
    assert abs(f_output - (1 - 2 * 0.3 / 3)) < 1e-12 and f_all < f_output
    out["valQubitNoiseOutput"], out["valQubitNoiseAll"] = f"{f_output:.3f}", f"{f_all:.3f}"
    rho = DensityMatrix.plus(1).apply_kraus(qchannels.depolarizing(0.3), [0])
    assert abs(rho.expectation(gates.X, [0]) - (1 - 4 * 0.3 / 3)) < 1e-12
    # qubit patterns (Q2): the chain as wires, standardised and shifted, on every branch; the CNOT; the Clifford rules
    wires = qubit_wires(QUBIT_THETAS)
    standard = wires.standardize()
    shifted, signals = standard.shift_signals()
    assert standard.is_standard and signals == {2: frozenset({0})}
    corrections = {type(c).__name__: c.domain for c in shifted.commands if isinstance(c, (qp.X, qp.Z))}
    assert corrections == {"X": frozenset({0, 2}), "Z": frozenset({1})}  # tutorial 14's X^(s1+s3) Z^s2
    target = chain_target(QUBIT_THETAS)
    worst = max(worst_branch(p, QUBIT_INPUT, target) for p in (wires, standard, shifted))
    assert worst < 1e-12
    out["valQPatChainWorst"] = sci(max(worst, 1e-16))
    cnot_input = (ir.op("qZero", 0), ir.op("qZero", 1), ir.op("qRY", 0, theta=0.9), ir.op("qRY", 1, theta=-0.4))
    cnot_input += (ir.op("qCX", (0, 1)), ir.op("qRX", 0, theta=0.5))
    phi = qubit_dense.zero(2)
    for gate, qubits in (("RY", [0]), ("RY", [1]), ("CX", [0, 1]), ("RX", [0])):
        theta = {"RY": 0.9 if qubits == [0] else -0.4, "RX": 0.5}.get(gate, 0.0)
        phi = qubit_dense.apply(phi, qubit_dense.gate(gate, theta=theta), qubits)
    cnot_worst = worst_branch(qubit_cnot(), cnot_input, qubit_dense.apply(phi, qubit_dense.gate("CX"), [0, 1]))
    assert cnot_worst < 1e-12
    out["valQPatCnotWorst"] = sci(max(cnot_worst, 1e-16))
    cases = 0
    for k in range(24):
        C = np.eye(2, dtype=complex)
        for letter in clifford.WORDS[k]:
            C = C @ qubit_dense.gate(letter)
        for plane in ("XY", "YZ", "XZ"):
            for angle in (0.0, 0.3, -2.1, math.pi / 2):
                new_plane, new_angle = qp._plane_angle(plane, angle, k)
                expected = C.conj().T @ qubit_dense.plane_observable(plane, angle) @ C
                assert np.allclose(qubit_dense.plane_observable(new_plane, new_angle), expected, rtol=0, atol=1e-14)
                cases += 1
    out["valQPatAbsorbCases"] = str(cases)
    keep_z = [k for k in range(24) if clifford.PAULI_IMAGE[k]["Z"][1] == "Z"]
    assert keep_z == [0, 1, 2, 3, 4, 5, 9, 10]
    out["valQPatKeepZ"] = str(len(keep_z))
    # qubit flows (Q3): Fig. 2 of Browne et al., the CNOT in one round, the two fields, a chain with Pauli measurements
    a, b, c, d, e, f = range(6)
    edges = [(a, d), (a, f), (b, d), (b, e), (b, f), (c, e), (c, f)]
    og = OpenGraph(graphs.Graph.from_edges(6, edges), [a, b, c], [d, e, f])
    published, found = QubitFlow(og, {a: {d}, b: {e}, c: {d, f}}), find_qubit_flow(og)
    assert qubit_causal_flow(og) is None and found is not None and (published.depth, found.depth) == (3, 1)
    assert found.corrections == {a: {e, f}, b: {d, e, f}, c: {d, f}}
    settings = {a: ("XY", 0.3), b: ("XY", -1.2), c: ("XY", 0.8)}
    worst = max(branch_spread(g.to_pattern(settings)) for g in (published, found))
    assert worst < 1e-12
    out["valQFlowFigTwoPublished"], out["valQFlowFigTwoFound"] = "three", "one"
    out["valQFlowFigTwoWorst"] = sci(max(worst, 1e-16))
    cnot_og = qubit_cnot().open_graph()
    planes, axes = find_qubit_flow(cnot_og), find_qubit_flow(cnot_og, {1: "X", 2: "X"})
    assert planes is not None and axes is not None and (planes.depth, axes.depth) == (2, 1)
    cnot_worst = worst_branch(axes.to_pattern(), cnot_input, qubit_dense.apply(phi, qubit_dense.gate("CX"), [0, 1]))
    assert cnot_worst < 1e-12
    out["valQFlowCnotWorst"] = sci(max(cnot_worst, 1e-16))
    hexagon_rank = gf2.rank(hexagon.graph.adjacency.real[np.ix_([0, 2, 4], [1, 3, 5])])
    assert hexagon_rank == 2 and find_qubit_flow(hexagon) is None
    out["valQFlowHexagonRank"] = str(hexagon_rank)
    seven = g_flow_without_cv_flow()
    seven_flow = find_qubit_flow(seven)
    assert seven_flow is not None and find_cv_flow(seven) is None
    assert seven_flow.layers == ((1, 2, 3), (6,), (0, 4, 5))
    seven_worst = branch_spread(
        seven_flow.to_pattern({0: ("XY", 0.3), 4: ("XY", -1.2), 5: ("XY", 0.8), 6: ("XY", 2.1)})
    )
    assert seven_worst < 1e-12
    out["valQFlowSevenWorst"], out["valQFlowSevenBranches"] = sci(max(seven_worst, 1e-16)), str(2**4)
    plane_rounds, rounds = chain_rounds()
    assert plane_rounds == CHAIN_LENGTH and (rounds[0] == 1).all() and (rounds[-1] == CHAIN_LENGTH).all()
    out["valQFlowChainLength"], out["valQFlowChainDraws"] = str(CHAIN_LENGTH), str(CHAIN_DRAWS)
    # stabiliser states (Q4): local complementation on every graph of four nodes, the ladder without Pauli measurements
    pairs = list(itertools.combinations(range(4), 2))
    lc_worst, lc_cases = 0.0, 0
    for bits in itertools.product((False, True), repeat=len(pairs)):
        edges = [pair for pair, there in zip(pairs, bits, strict=True) if there]
        vector = StateVector.plus(4)
        for edge in edges:
            vector = vector.apply(gates.CZ, edge)
        for a in range(4):
            other = StabilizerState(4, edges).local_complement(a).to_state_vector()
            lc_worst, lc_cases = max(lc_worst, 1 - abs(np.vdot(vector.vector, other.vector))), lc_cases + 1
    assert lc_worst < 1e-12 and lc_cases == 4 * 2**6
    out["valStabLcWorst"], out["valStabLcCases"] = sci(max(lc_worst, 1e-16)), str(lc_cases)
    full, angles = ladder(np.random.default_rng(418), LADDER_GENERAL)
    left = remove_pauli_measurements(full).pattern
    assert set(left.nodes) == {0, 1, 6, 11, 16, 17}
    psi = np.kron(gates.ry(0.9) @ [1, 0], gates.ry(-0.5) @ [1, 0])
    inputs = tuple(o for n, t in ((0, 0.9), (1, -0.5)) for o in (ir.op("qZero", n), ir.op("qRY", n, theta=t)))
    ladder_worst = worst_branch(left, inputs, ladder_target(angles, psi))
    assert ladder_worst < 1e-12
    out["valStabLadderNodes"], out["valStabLadderLeft"] = str(len(full.nodes)), str(len(left.nodes))
    out["valStabLadderBranches"] = str(2 ** len(left.measured))
    out["valStabLadderWorst"] = sci(max(ladder_worst, 1e-16))
    sizes = ladder_sizes()
    assert (sizes[:, :, 1] == sizes[0, 0, 1]).all()
    out["valStabLadderSpace"], out["valStabDraws"] = str(sizes[0, 0, 1]), str(LADDER_DRAWS)
    out["valStabMoreSpace"] = str(int((sizes[:, :, 3] > sizes[:, :, 1]).sum()))
    out["valStabDrawsTotal"] = str(sizes.shape[0] * sizes.shape[1])
    # qubit circuits (Q5): nodes per gate, the optimisation step of tutorial 18 against its closed form, node counts
    for label, name, where, expected in (
        ("H", "qH", 0, 1), ("RZ", "qRZ", 0, 2), ("RY", "qRY", 0, 4), ("CX", "qCX", (0, 1), 2),
        ("RZZ", "qRZZ", (0, 1), 4), ("CCX", "qCCX", (0, 1, 2), 14),
    ):  # fmt: skip
        gate = QubitCircuit(3, [ir.op(name, where, **({"theta": 0.7} if "R" in name else {}))])
        count = len(transpile_qubits(gate).pattern.measured)
        assert count == expected
        out[f"valQCircNodes{label}"] = str(count)
    circuit = maxcut_circuit()
    full, axes = from_plus(circuit)
    small = remove_pauli_measurements(full).pattern
    full_flow = flow_of_pattern(full)
    small_flow = find_qubit_flow(small.open_graph(), {u: plane for u, (plane, _) in small.measurements.items()})
    assert full_flow is not None and full_flow.is_causal and small_flow is not None
    assert len(small.measured) == 8 and small_flow.depth == 2  # one node per rotation, one round per angle
    out["valQCircNodesFull"], out["valQCircNodesLeft"] = str(len(full.nodes)), str(len(small.nodes))
    out["valQCircRoundsFull"], out["valQCircRoundsLeft"] = str(full_flow.depth), str(small_flow.depth)
    rng = np.random.default_rng(519)
    trials = rng.uniform(-1.5, 1.5, size=(50, 2))
    worst = max(abs(maxcut_cut(small, axes, g, b, rng) - (2 + math.sin(4 * b) * math.sin(2 * g))) for g, b in trials)
    tolerance = 1e-12  # printed instead of the error itself, whose last digit depends on the number of threads
    assert worst < tolerance
    out["valQCircTrials"], out["valQCircTolerance"] = str(len(trials)), sci(tolerance)
    back = circuit_of_flow(full_flow, full.measurements)
    values = {"gamma": 0.7, "beta": -0.3}
    U, W = circuit.bind(values).unitary(), back.circuit.bind(values).unitary()
    assert abs(abs(np.vdot(U, W)) / 16 - 1) < 1e-12
    out["valQCircBackGates"] = str(len(back.circuit))
    sizes = circuit_sizes()
    out["valQCircDraws"] = str(CIRCUIT_DRAWS)
    out["valQCircPlain"], out["valQCircMerged"], out["valQCircLeft"] = (f"{x:.0f}" for x in sizes[-1].mean(axis=0))
    return out


def drawings() -> dict[str, str]:
    """``{file name: TikZ picture}`` of the book's circuit and graph figures, drawn by ``qassian.viz``.

    Each drawing is checked by structure first: every operation of the program, every node, edge and
    self-loop of the graph.
    """
    program = teleportation(0.6, 1.0, 0.5 + 0.2j)
    out = {}
    for style in viz.STYLES:
        d = viz.draw(program, style=style)
        owners = {s.owner for s in d.scene.shapes if s.owner is not None}
        assert owners == set(range(len(program.ops)))
        out[f"tikz_teleportation_{style}.tex"] = d.tikz()
    Z = graph_states.canonical_graph(graphs.grid(2, 3), 1.0)
    d = viz.draw(Z, positions=viz.layouts.grid(2, 3))
    roles = [s.role for s in d.scene.shapes]
    assert roles.count("node") == 6 and roles.count("edge") == 7 and roles.count("loop") == 2 * 6
    out["tikz_cluster.tex"] = d.tikz()
    cz = gadgets.cz_gadget(2.0, 0.7)
    d = viz.draw(cz)
    roles = [s.role for s in d.scene.shapes]
    assert roles.count("node") == 4 and roles.count("edge") == 3 and roles.count("input") == 2
    assert roles.count("output") == 2 and roles.count("setting") == 2
    out["tikz_cz_gadget.tex"] = d.tikz()
    chain = gadgets.chain(3.0, [(0.2, -0.1), (0.0, 0.4), (0.5, -0.3)], 1.3).standardize()
    d = viz.draw(chain)
    settings = [s.text for s in d.scene.shapes if s.role == "setting"]
    assert len(settings) == 3 and all(t.startswith(f"M{k}:") for k, t in enumerate(settings))
    out["tikz_chain_standard.tex"] = d.tikz()
    flow = find_cv_flow(figure_2())
    assert flow is not None
    d = viz.draw(flow)
    roles = [s.role for s in d.scene.shapes]
    arrows = sum(len(c) for c in flow.corrections.values())
    assert roles.count("node") == 9 and roles.count("edge") == 12 and roles.count("correction") == 3 * arrows
    out["tikz_flow_figure_2.tex"] = d.tikz()
    hexagon = find_cv_flow(OpenGraph(graphs.ring(6), inputs=[], outputs=[1, 3, 5]))
    assert hexagon is not None
    d = viz.draw(hexagon)
    roles = [s.role for s in d.scene.shapes]
    assert roles.count("node") == 6 and roles.count("output") == 3 and roles.count("correction") == 3 * 9
    out["tikz_flow_hexagon.tex"] = d.tikz()
    d = viz.draw(two_mode_gate())
    assert {s.owner for s in d.scene.shapes if s.owner is not None} == {0, 1}
    out["tikz_circuit_gate.tex"] = d.tikz()
    S = cv.squeezing(0.4) @ cv.rotation(0.3)
    d = viz.draw(gadgets.single_mode(2.0, S))
    settings = [s.text for s in d.scene.shapes if s.role == "setting"]
    assert len(settings) == 2 and settings[0].startswith("M0:")  # two weighted steps
    out["tikz_single_mode.tex"] = d.tikz()
    view = viz.steps(steps_example())
    assert len(view) == 3
    for k, scene in enumerate(view.scenes):
        roles = [s.role for s in scene.shapes]
        assert roles.count("node") == 4 - k and roles.count("measure") == (1 if k < 2 else 0)
        out[f"tikz_steps_{k}.tex"] = viz.Drawing(scene).tikz()
    d = viz.draw(qubit_chain(QUBIT_THETAS))
    assert {s.owner for s in d.scene.shapes if s.owner is not None} == set(range(len(qubit_chain(QUBIT_THETAS).ops)))
    out["tikz_qubit_chain.tex"] = d.tikz()
    standard = qubit_wires(QUBIT_THETAS).standardize()
    program = qp.to_program(standard, QUBIT_INPUT)
    d = viz.draw(program)
    assert {s.owner for s in d.scene.shapes if s.owner is not None} == set(range(len(program.ops)))
    out["tikz_qubit_pattern.tex"] = d.tikz()
    seven = find_qubit_flow(g_flow_without_cv_flow())
    assert seven is not None
    d = viz.draw(seven)
    roles = [s.role for s in d.scene.shapes]
    arrows = sum(len(p - {u}) for u, p in seven.corrections.items())
    assert roles.count("node") == 7 and roles.count("edge") == 8 and roles.count("correction") == 2 * arrows
    out["tikz_qubit_flow_seven.tex"] = d.tikz()
    circuit = maxcut_circuit()
    d = viz.draw(circuit)
    assert {s.owner for s in d.scene.shapes if s.owner is not None} == set(range(len(circuit)))
    out["tikz_qubit_circuit.tex"] = d.tikz()
    small = remove_pauli_measurements(from_plus(circuit)[0]).pattern
    reduced = find_qubit_flow(small.open_graph(), {u: plane for u, (plane, _) in small.measurements.items()})
    assert reduced is not None
    d = viz.draw(reduced)
    roles = [s.role for s in d.scene.shapes]
    assert roles.count("node") == 12 and roles.count("output") == 4
    out["tikz_qubit_circuit_flow.tex"] = d.tikz()
    star = StabilizerState(4, edges=[(0, 1), (0, 2), (0, 3)])
    places = [(0.0, 0.0), (0.0, -1.5), (-1.3, 0.75), (1.3, 0.75)]
    for name, state, count in (("star", star, 3), ("complete", star.local_complement(0), 6)):
        d = viz.draw(graphs.Graph.from_edges(4, state.edges), positions=places)
        assert [s.role for s in d.scene.shapes].count("edge") == count
        out[f"tikz_stab_{name}.tex"] = d.tikz()
    full, _ = ladder(np.random.default_rng(418), LADDER_GENERAL)
    og = ladder_graph()
    d = viz.draw(og.graph, positions=[(1.3 * (u // 2), 1.3 * (u % 2)) for u in og.nodes])
    assert [s.role for s in d.scene.shapes].count("edge") == 2 * (LADDER_COLUMNS - 1) + len(LADDER_RUNGS)
    out["tikz_stab_ladder.tex"] = d.tikz()
    left = remove_pauli_measurements(full).pattern
    kept = find_qubit_flow(left.open_graph(), {c.node: c.plane for c in left.commands if isinstance(c, qp.M)})
    assert kept is not None
    d = viz.draw(kept)
    assert [s.role for s in d.scene.shapes].count("node") == len(left.nodes)
    out["tikz_stab_removed.tex"] = d.tikz()
    shifted, _ = standard.shift_signals()
    rows = [("written", qubit_wires(QUBIT_THETAS)), ("standard form", standard), ("signals shifted", shifted)]
    body = "\n".join(f"{name} & {pattern_cells(p)} \\\\" for name, p in rows)
    out["tab_qubit_patterns.tex"] = (
        "\\begin{tabularx}{\\linewidth}{@{}lX@{}}\n\\toprule\nform & commands (time order) \\\\\n\\midrule\n"
        + body
        + "\n\\bottomrule\n\\end{tabularx}\n"
    )
    return out


def sci(x: float, digits: int = 0) -> str:
    """``x`` as LaTeX math in scientific notation, e.g. ``6\\times10^{-16}`` (for use inside ``$...$``)."""
    mantissa, exponent = f"{x:.{digits}e}".split("e")
    return f"{mantissa}\\times10^{{{int(exponent)}}}"


def values_tex(values: dict[str, str]) -> str:
    lines = ["% Generated by tools/build_book.py -- do not edit; every value is asserted there."]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in sorted(values.items())]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------- figures
def _style() -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "lines.linewidth": 1.5,
            "legend.frameon": False,
            "figure.dpi": 150,
            "pdf.fonttype": 42,
            "svg.hashsalt": "qassian",
        }
    )


def _save(fig: object, name: str) -> None:
    path = BOOK / "figures" / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None, "Producer": None})  # type: ignore[attr-defined]
    print(f"figure  {path.relative_to(BOOK)}")


def fig_wigner() -> None:
    """Wigner functions of the vacuum, a squeezed vacuum and the same after loss."""
    import matplotlib.pyplot as plt

    q = np.linspace(-3, 3, 241)
    squeezed = GaussianState.squeezed(0.8)
    cases = [
        ("vacuum", GaussianState.vacuum(1)),
        ("squeezed, $r = 0.8$", squeezed),
        ("then 40 % loss", GaussianChannel.loss(0.6).apply(squeezed)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.25), sharey=True)
    circle = np.linspace(0, 2 * np.pi, 200)
    for ax, (title, state) in zip(axes, cases):
        W = state.wigner_grid(q, q)
        ax.contourf(q, q, W, levels=np.linspace(0.02, 0.5, 9) / np.pi * 2, cmap="Blues", extend="max")
        # dashed circle: one standard deviation of the vacuum, radius sqrt(1/2)
        ax.plot(math.sqrt(0.5) * np.cos(circle), math.sqrt(0.5) * np.sin(circle), color=INK, lw=0.7, ls="--")
        ax.set_title(f"{title}\npurity {state.purity():.2f}", fontsize=8)
        ax.set_xlabel("$x$")
        ax.set_aspect("equal")
        ax.grid(False)
    axes[0].set_ylabel("$p$")
    _save(fig, "wigner")
    plt.close(fig)


def fig_budget() -> None:
    """Left: the additive variance budget of the lossy squeezer. Right: squeezing against efficiency."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.4), gridspec_kw={"width_ratios": [1, 1.25]})
    rows = lossy_squeezer().budget()
    names = [row.label for row in rows] + ["total"]
    widths = [row.variance for row in rows] + [sum(row.variance for row in rows)]
    lefts = [0.0, widths[0], widths[0] + widths[1], 0.0]  # a waterfall: each part starts where the last ended
    ypos = [3, 2, 1, 0]
    ax1.barh(ypos, widths, left=lefts, color=[BLUE, ORANGE, AQUA, MUTED], height=0.55)
    for y, left, width in zip(ypos, lefts, widths):
        ax1.text(left + width + 0.015, y, f"{width:.3f}", va="center")
    ax1.set_yticks(ypos, names)
    ax1.set_xlim(0, 0.56)
    ax1.set_xlabel("variance of $x$ (shot-noise units)")
    ax1.grid(axis="y", visible=False)

    eta = np.linspace(0.0, 1.0, 201)
    for r, colour, style in ((0.5, BLUE, "-"), (1.0, ORANGE, "--"), (1.5, AQUA, "-.")):
        db = 10 * np.log10(eta * math.exp(-2 * r) + 1 - eta)
        ax2.plot(eta, db, color=colour, ls=style)
        ax2.text(1.01, db[-1], f"$r = {r}$", va="center")
    with np.errstate(divide="ignore"):
        ax2.plot(eta, 10 * np.log10(1 - eta), color=MUTED, lw=0.8, ls=":")
    ax2.text(0.6, -11.5, "loss limit $10\\log_{10}(1-\\eta)$ (dotted)", color=INK, ha="right")
    ax2.set_ylim(-14, 0.5)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("total efficiency $\\eta$")
    ax2.set_ylabel("squeezing (dB)")
    _save(fig, "budget")
    plt.close(fig)


def fig_jsa(sm: jsa.Supermodes) -> None:
    """The joint spectral amplitude, its Schmidt coefficients and the first supermodes."""
    import matplotlib.pyplot as plt

    thz = sm.grid.detunings / (2 * np.pi) / 1e12
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.2), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    ax = axes[0]
    ax.pcolormesh(thz, thz, np.abs(sm.jsa), cmap="Blues", shading="auto", rasterized=True)
    ax.set_xlabel("signal detuning (THz)")
    ax.set_ylabel("idler detuning (THz)")
    ax.set_aspect("equal")
    ax.set_xlim(-70, 70)
    ax.set_ylim(-70, 70)
    ax.grid(False)
    ax.set_title("$|J(\\Omega_s, \\Omega_i)|$", fontsize=8)

    ax = axes[1]
    k = np.arange(sm.kept)
    ax.vlines(k, 0, sm.coefficients[: sm.kept], color=BLUE, lw=1.2)
    ax.plot(k, sm.coefficients[: sm.kept], "o", color=BLUE, ms=2.5)
    ax.set_xlabel("supermode $k$")
    ax.set_title(f"Schmidt coefficients $s_k$, $K = {sm.schmidt_number:.1f}$", fontsize=8)
    ax.set_ylim(0, None)

    ax = axes[2]
    functions = np.abs(sm.functions) * math.sqrt(2 * np.pi * 1e12)  # per sqrt(THz)
    for j, colour, style in ((0, BLUE, "-"), (1, ORANGE, "--"), (2, AQUA, "-.")):
        ax.plot(thz, functions[:, j], color=colour, ls=style, label=f"$k = {j}$")
    ax.set_xlim(-30, 30)
    ax.set_xlabel("detuning (THz)")
    ax.set_title("$|u_k(\\Omega)|$ (THz$^{-1/2}$)", fontsize=8)
    ax.legend(loc="upper right", handlelength=2.2)
    fig.tight_layout()
    _save(fig, "jsa")
    plt.close(fig)


def fig_spopo(sm: jsa.Supermodes) -> None:
    """Squeezing and antisqueezing spectra of three supermodes of the SPOPO."""
    import matplotlib.pyplot as plt

    opo = sources.SPOPO.from_cavity(sm)
    x = np.logspace(-2, 1.3, 300)
    spec = opo.spectrum(x * opo.linewidth)
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for j, colour in ((0, BLUE), (15, ORANGE), (31, AQUA)):
        ax.plot(x, 10 * np.log10(spec.squeezed[j]), color=colour, label=f"supermode {j}")
        ax.plot(x, 10 * np.log10(spec.antisqueezed[j]), color=colour, ls="--")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("analysis frequency $\\Omega/\\gamma$")
    ax.set_ylabel("noise (dB, shot noise = 0)")
    ax.text(0.011, 5.6, "antisqueezed (dashed)", color=INK)
    ax.text(0.011, -5.9, "squeezed (solid)", color=INK)
    ax.set_ylim(-6.8, 6.8)
    ax.legend(loc="center right")
    _save(fig, "spopo")
    plt.close(fig)


def fig_waveguide(sm: jsa.Supermodes) -> None:
    """Distributed against lumped propagation loss in a single-pass waveguide."""
    import matplotlib.pyplot as plt

    loss = np.linspace(0.0, 3.0, 61)
    exact, lumped, eta_eff, eta_prop = [], [], [], []
    for db_cm in loss:
        g = sources.Waveguide(sm, loss_db_per_cm=float(db_cm), output_coupling=1.0)
        exact.append(g.output().quadrature_db()[0][0])
        eta = g.propagation_transmissivity
        lumped.append(10 * math.log10(eta * math.exp(-2 * g.r0) + 1 - eta))
        eta_prop.append(eta)
        eta_eff.append(g.effective_transmissivity()[0])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.4))
    ax1.plot(loss, exact, color=BLUE, label="loss along the guide (exact)")
    ax1.plot(loss, lumped, color=ORANGE, ls="--", label="same loss after the guide")
    ax1.set_xlabel("propagation loss (dB/cm), 10 mm guide")
    ax1.set_ylabel("squeezing of supermode 0 (dB)")
    ax1.legend(loc="lower right")
    ax1.set_ylim(-9, -2)
    ax2.plot(eta_prop, eta_eff, color=BLUE)
    ax2.plot([0.5, 1], [0.5, 1], color=MUTED, lw=0.8, ls=":")
    ax2.text(0.74, 0.70, "equal", color=INK, rotation=38)
    ax2.set_xlabel("propagation transmissivity $e^{-\\kappa\\ell}$")
    ax2.set_ylabel("effective transmissivity $\\eta_\\mathrm{eff}$")
    ax2.set_xlim(0.5, 1)
    ax2.set_ylim(0.5, 1.02)
    fig.tight_layout()
    _save(fig, "waveguide")
    plt.close(fig)


def fig_herald() -> None:
    """Heralded single photon: fidelity and heralding probability against detector efficiency."""
    import matplotlib.pyplot as plt

    etas = np.linspace(0.1, 1.0, 10)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.3))
    fine = np.linspace(0.1, 1.0, 200)
    for r, colour, style, marker in ((0.3, BLUE, "-", "o"), (0.6, ORANGE, "--", "s"), (0.9, AQUA, "-.", "^")):
        lam2 = math.tanh(r) ** 2
        state = GaussianState.two_mode_squeezed(r)
        hs = [photon.herald(state, [1], [1], 30, efficiency=float(e)) for e in etas]
        ax1.plot(fine, (1 - (1 - fine) * lam2) ** 2, color=colour, ls=style, label=f"$r = {r}$")
        ax1.plot(etas, [h.dm[1, 1].real for h in hs], marker, color=colour, ms=3)
        ax2.plot(fine, fine * lam2 * (1 - lam2) / (1 - (1 - fine) * lam2) ** 2, color=colour, ls=style)
        ax2.plot(etas, [h.probability for h in hs], marker, color=colour, ms=3)
    ax1.set_xlabel("heralding efficiency $\\eta$")
    ax1.set_ylabel("fidelity with $|1\\rangle$")
    ax1.legend(loc="lower right")
    ax2.set_xlabel("heralding efficiency $\\eta$")
    ax2.set_ylabel("heralding probability")
    fig.tight_layout()
    _save(fig, "herald")
    plt.close(fig)


def fig_cutoff() -> None:
    """Population left above the Fock cutoff for squeezed vacua: how to choose a cutoff."""
    import matplotlib.pyplot as plt

    cutoffs = np.arange(4, 61, 4)
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    for r, colour, style, marker in ((0.5, BLUE, "-", "o"), (1.0, ORANGE, "--", "s"), (1.5, AQUA, "-.", "^")):
        missing = []
        for n in cutoffs:
            p = photon.pnr_distribution(GaussianState.squeezed(r), [0], int(n))
            missing.append(max(1.0 - float(p.sum()), 1e-17))
        ax.plot(cutoffs, missing, marker, color=colour, ls=style, ms=3, label=f"$r = {r}$ ({cv.db_from_r(r):.1f} dB)")
    ax.axhline(1e-8, color=INK, lw=0.6, ls=":")
    ax.text(59, 2e-8, "default warning level", ha="right", color=INK)
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 2)
    ax.set_xlabel("cutoff (levels per mode)")
    ax.set_ylabel("population above the cutoff")
    ax.legend(loc="lower left")
    _save(fig, "cutoff")
    plt.close(fig)


def fig_teleport() -> None:
    """Teleportation of a coherent state: mean fidelity against resource squeezing, for unit gain
    (closed form and sampled runs) and for gain tanh r (exact, outcome-independent)."""
    import matplotlib.pyplot as plt

    alpha = 0.5 + 0.3j
    inp = GaussianState.coherent(alpha)
    rng = np.random.default_rng(613)
    fine = np.linspace(0, 2.0, 200)
    rs = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
    runs = 300
    means, errs = [], []
    for r in rs:
        program = teleportation(float(r), 1.0, alpha)
        f = np.array([backends.run(program, rng=rng).state.fidelity(inp) for _ in range(runs)])
        means.append(f.mean())
        errs.append(f.std(ddof=1) / math.sqrt(runs))
    z = np.abs(np.array(means) - 1 / (1 + np.exp(-2 * rs))) / np.array(errs)
    assert z.max() < 5.0
    tanh_exact = [
        backends.run(teleportation(float(r), math.tanh(r), alpha, u=0.0, v=0.0)).state.fidelity(inp) for r in rs
    ]
    assert np.allclose(tanh_exact, np.exp(-(abs(alpha) ** 2) * (1 - np.tanh(rs)) ** 2), atol=1e-12, rtol=0)
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.plot(fine, 1 / (1 + np.exp(-2 * fine)), color=BLUE)
    ax.errorbar(rs, means, yerr=5 * np.array(errs), fmt="o", color=BLUE, ms=3, capsize=2)
    ax.plot(fine, np.exp(-(abs(alpha) ** 2) * (1 - np.tanh(fine)) ** 2), color=ORANGE, ls="--")
    ax.plot(rs, tanh_exact, "s", color=ORANGE, ms=3)
    ax.axhline(0.5, color=INK, lw=0.6, ls=":")
    ax.text(1.05, 0.83, "unit gain: $1/(1 + e^{-2r})$", color=BLUE)
    ax.text(0.02, 1.05, "gain $\\tanh r$: $e^{-|\\alpha|^2 (1 - \\tanh r)^2}$", color=ORANGE)
    ax.text(1.95, 0.52, "classical limit", color=INK, ha="right")
    ax.set_ylim(0.45, 1.09)
    ax.set_xlabel("resource squeezing $r$")
    ax.set_ylabel("mean fidelity with the input")
    _save(fig, "teleport")
    plt.close(fig)


def fig_graphs() -> None:
    """Approximation error of a 2 x 3 cluster against the largest squeezing actually used, for the CZ recipe and
    for equal squeezers with one interferometer; and the pair witnesses against detector loss."""
    import matplotlib.pyplot as plt

    A = graphs.grid(2, 3)
    can, lab = recipes(A, np.linspace(0.3, 2.0, 40))
    assert np.allclose(can[:, 1], 3 * np.exp(-2 * np.linspace(0.3, 2.0, 40)), rtol=1e-12, atol=0)
    state = graph_states.canonical_graph_state(A, float(cv.r_from_db(10.0)))
    etas = np.linspace(0.05, 1.0, 60)
    worst = np.array([max(witnesses.bipartition_witnesses(lossy(state, e), A).values()) for e in etas])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.6))
    ax1.semilogy(can[:, 0], can[:, 1], color=BLUE)
    ax1.semilogy(lab[:, 0], lab[:, 1], color=ORANGE, ls="--")
    ax1.text(19, 0.35, "squeezers + CZ", color=BLUE)
    ax1.text(3, 0.12, "squeezers +\ninterferometer", color=ORANGE)
    ax1.set_xlabel("largest squeezing used (dB)")
    ax1.set_ylabel("$\\frac{1}{2}\\,\\mathrm{tr}\\,\\mathrm{Im}\\,Z$")
    ax2.plot(etas, worst, color=BLUE)
    ax2.axhline(0, color=INK, lw=0.6, ls=":")
    ax2.text(0.08, 0.15, "no verdict", color=INK)
    ax2.text(0.08, -1.6, "fully inseparable", color=INK)
    ax2.set_xlabel("transmission $\\eta$")
    ax2.set_ylabel("largest witness over 31 cuts")
    fig.tight_layout()
    _save(fig, "graphs")
    plt.close(fig)


def fig_patterns() -> None:
    """The wire against the squeezing of its ancilla: moments, and infidelity for one outcome and averaged."""
    import matplotlib.pyplot as plt

    rs = np.linspace(0.35, 3.0, 14)
    moments, single, averaged = wire_sweep(rs)
    db = cv.db_from_r(rs)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.semilogy(db, moments, color=BLUE)
    ax.semilogy(db, averaged, color=AQUA, ls="--")
    ax.semilogy(db, single, color=ORANGE, ls="-.")
    ax.text(db[5], moments[5] * 1.8, "moments", color=BLUE)
    ax.text(db[7], averaged[7] / 9, "$1-F$, averaged", color=AQUA)
    ax.text(db[2], single[2] / 60, "$1-F$, one outcome", color=ORANGE)
    ax.set_xlabel("ancilla squeezing (dB)")
    ax.set_ylabel("distance to the ideal wire")
    _save(fig, "patterns")
    plt.close(fig)


def fig_flows() -> None:
    """Left: the output's dependence on the outcomes for the flow of Fig. 2, with and without corrections. Right:
    live modes of the flow pattern of a ladder, standard form and space minimised."""
    import matplotlib.pyplot as plt

    rs = np.linspace(1.0, 5.0, 9)
    corrected, bare = flow_spread(rs)
    lengths = list(range(2, 11))
    before, after = ladder_space(lengths)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.6))
    ax1.semilogy(rs, bare, color=ORANGE, ls="--")
    ax1.semilogy(rs, corrected, color=BLUE)
    ax1.text(1.2, bare[0] * 2.2, "without corrections", color=ORANGE)
    ax1.text(1.2, corrected[3] / 8, "with the flow's corrections", color=BLUE)
    ax1.set_xlabel("squeezing $r$ of the prepared nodes")
    ax1.set_ylabel("change of the output\nover three outcome sets")
    ax2.plot(lengths, before, color=ORANGE, ls="--", marker="s", ms=3)
    ax2.plot(lengths, after, color=BLUE, marker="o", ms=3)
    ax2.text(5.2, 13, "standard form", color=ORANGE)
    ax2.text(5.2, 4.2, "space minimised", color=BLUE)
    ax2.set_xlabel("ladder length $n$")
    ax2.set_ylabel("modes alive at once")
    fig.tight_layout()
    _save(fig, "flows")
    plt.close(fig)


def fig_circuits() -> None:
    """Left: infidelity of the averaged output of the two-mode gate's pattern against squeezing. Right: the share of
    each ancilla in the noise of p of mode 0 at 15 dB."""
    import matplotlib.pyplot as plt

    grid = np.linspace(0.5, 4.0, 15)
    infid, infid_unit = gate_infidelity(grid), gate_infidelity(grid, unit_weights=True)
    gate = two_mode_gate()
    t = transpile(gate, float(cv.r_from_db(15.0)))
    m = pattern_map(t.pattern)
    row = 2 + m.outputs.index(t.outputs[0])
    shares = [(s.component, s.cov[row, row]) for s in m.shares]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.6), gridspec_kw={"width_ratios": [1, 1.3]})
    ax1.semilogy(cv.db_from_r(grid), infid, color=BLUE)
    ax1.semilogy(cv.db_from_r(grid), infid_unit, color=ORANGE, ls="--")
    ax1.text(13, 0.5, "unit weights", color=ORANGE)
    ax1.text(4.5, 0.05, "weighted", color=BLUE)
    ax1.axhline(0.01, color=MUTED, lw=0.8)
    ax1.text(4.5, 0.013, "$F = 0.99$", color=MUTED)
    ax1.set_xlabel("ancilla squeezing (dB)")
    ax1.set_ylabel("$1 - F$, averaged output")
    ax2.bar(range(len(shares)), [v for _, v in shares], color=BLUE)
    ax2.set_xticks(range(0, len(shares), 4), [shares[k][0] for k in range(0, len(shares), 4)])
    ax2.set_xlabel("ancilla")
    ax2.set_ylabel("share of the $p$ variance")
    fig.tight_layout()
    _save(fig, "circuits")
    plt.close(fig)


def fig_experiments() -> None:
    """Left: infidelity against squeezing for each random circuit (weighted steps) and the medians of both kinds of
    step. Right: the noise coefficient ``tr Y₀`` of each circuit, unit-weight against weighted steps."""
    import matplotlib.pyplot as plt

    study = random_gates_study()
    columns = [f"inf{int(db)}" for db in STUDY_DB]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.6))
    for weights, colour, style in (("weighted", BLUE, "-"), ("unit", ORANGE, "--")):
        rows = study.where(weights=weights)
        curves = np.array([rows.column(c) for c in columns])
        if weights == "weighted":
            ax1.semilogy(STUDY_DB, curves, color=MUTED, lw=0.5)
        median = np.median(curves, axis=1)
        ax1.semilogy(STUDY_DB, median, color=colour, ls=style)
        ax1.text(STUDY_DB[-1] + 0.6, median[-1], f"{weights}\n(median)", color=colour, va="center")
    ax1.set_xlim(STUDY_DB[0] - 0.5, STUDY_DB[-1] + 6.5)
    ax1.set_xticks([10, 15, 20, 25])
    ax1.set_xlabel("ancilla squeezing (dB)")
    ax1.set_ylabel("$1 - F$, averaged output")
    w, un = study.where(weights="weighted").column("noise0"), study.where(weights="unit").column("noise0")
    keep = (w > 0) & (un > 0)
    ax2.loglog(w[keep], un[keep], "o", color=BLUE, ms=3.5)
    line = np.array([w[keep].min(), w[keep].max()])
    ax2.loglog(line, line, color=MUTED, lw=0.8)
    ax2.text(line[1] * 0.6, line[1] * 0.25, "equal", color=MUTED, ha="right")
    ax2.set_xlabel(r"tr $Y_0$, weighted steps")
    ax2.set_ylabel(r"tr $Y_0$, unit-weight steps")
    fig.tight_layout()
    _save(fig, "experiments")
    plt.close(fig)


def fig_qubits() -> None:
    """Fidelity of the cluster chain's output with the target against the depolarising probability, with noise on the
    output qubit only (and its closed form 1 − 2p/3) and on all four qubits."""
    import matplotlib.pyplot as plt

    ps = np.linspace(0.0, 0.3, 7)
    output, every = qubit_chain_noise(ps, (3,)), qubit_chain_noise(ps, (0, 1, 2, 3))
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.plot(ps, 1 - 2 * ps / 3, color=MUTED, lw=0.8)
    ax.plot(ps, output, "o", color=BLUE, ms=3.5)
    ax.plot(ps, every, "s--", color=ORANGE, ms=3.5)
    ax.text(0.16, 0.92, "output qubit only", color=BLUE)
    ax.text(0.02, 0.66, "all four qubits", color=ORANGE)
    ax.text(0.235, 0.875, "$1 - 2p/3$", color=MUTED)
    ax.set_xlabel("depolarising probability $p$")
    ax.set_ylabel("fidelity with $U\\psi$")
    fig.tight_layout()
    _save(fig, "qubits")
    plt.close(fig)


def fig_qubit_flows() -> None:
    """Rounds of a chain against its number of general angles: planes only, and with Pauli axes (mean and range)."""
    import matplotlib.pyplot as plt

    planes, rounds = chain_rounds()
    general = np.arange(len(rounds))
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.plot(general, np.full(len(rounds), planes), color=ORANGE, ls="--")
    ax.fill_between(general, rounds.min(axis=1), rounds.max(axis=1), color=BLUE, alpha=0.15, lw=0)
    ax.plot(general, rounds.mean(axis=1), "o-", color=BLUE, ms=3)
    ax.text(0.5, planes - 1.6, "planes only", color=ORANGE)
    ax.text(10.5, 5.0, "with Pauli axes", color=BLUE)
    ax.set_xlabel("nodes with a general angle")
    ax.set_ylabel("measurement rounds")
    ax.set_xticks(range(0, CHAIN_LENGTH + 1, 5))
    ax.set_ylim(0, planes + 1)
    fig.tight_layout()
    _save(fig, "qubit_flows")
    plt.close(fig)


def fig_stabilizer() -> None:
    """Nodes of the ladder, and nodes alive at once, before and after the removal of its Pauli measurements."""
    import matplotlib.pyplot as plt

    sizes = ladder_sizes()
    general = 2 * np.arange(len(sizes))
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.4), sharex=True)
    for ax, before, title in ((axes[0], 0, "nodes"), (axes[1], 1, "nodes alive at once")):
        after = sizes[:, :, before + 2]
        ax.plot(general, sizes[:, 0, before], color=ORANGE, ls="--")
        ax.fill_between(general, after.min(axis=1), after.max(axis=1), color=BLUE, alpha=0.15, lw=0)
        ax.plot(general, after.mean(axis=1), "o-", color=BLUE, ms=3)
        ax.set_xlabel("angles not multiples of $\\pi/2$")
        ax.set_ylabel(title)
        ax.set_ylim(0, None)
    axes[0].text(0.3, 16.0, "original", color=ORANGE)
    axes[0].text(7.0, 7.0, "Paulis removed", color=BLUE)
    fig.tight_layout()
    _save(fig, "stabilizer")
    plt.close(fig)


def fig_qubit_circuits() -> None:
    """Measured nodes of random circuits: gate by gate, with merged rotations, without the Pauli measurements."""
    import matplotlib.pyplot as plt

    sizes = circuit_sizes()
    counts = 5 * np.arange(len(sizes))
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    for k, (color, text) in enumerate(((ORANGE, "gate by gate"), (BLUE, "merged"), (AQUA, "Paulis removed"))):
        ax.fill_between(counts, sizes[:, :, k].min(axis=1), sizes[:, :, k].max(axis=1), color=color, alpha=0.15, lw=0)
        mean = sizes[:, :, k].mean(axis=1)
        ax.plot(counts, mean, "o-", color=color, ms=3)
        ax.text(counts[-1] + 1, mean[-1], text, color=color, va="center")
    ax.set_xlim(0, 56)
    ax.set_xticks(range(0, 41, 10))
    ax.set_ylim(0, None)
    ax.set_xlabel("gates on four qubits")
    ax.set_ylabel("measured nodes")
    fig.tight_layout()
    _save(fig, "qubit_circuits")
    plt.close(fig)


def make_figures() -> None:
    _style()
    (BOOK / "figures").mkdir(exist_ok=True)
    sm = default_supermodes()
    fig_wigner()
    fig_budget()
    fig_jsa(sm)
    fig_spopo(sm)
    fig_waveguide(sm)
    fig_herald()
    fig_cutoff()
    fig_teleport()
    fig_graphs()
    fig_patterns()
    fig_flows()
    fig_circuits()
    fig_experiments()
    fig_qubits()
    fig_qubit_flows()
    fig_stabilizer()
    fig_qubit_circuits()


# ------------------------------------------------------------------------------- listings and LaTeX
def run_listings() -> None:
    for path in sorted((BOOK / "listings").glob("*.py")):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            runpy.run_path(str(path), run_name="__book_listing__")
        print(f"listing {path.name}: ok")


def run_latex(copy: bool) -> None:
    if shutil.which("latexmk") is None:
        raise SystemExit("latexmk not found: install TeX Live (latexmk, pgf, listings, algorithmicx) to build the book")
    build = BOOK / "build"
    cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", f"-outdir={build}", f"{MAIN}.tex"]
    done = subprocess.run(cmd, cwd=BOOK, capture_output=True, text=True, check=False)
    log = (build / f"{MAIN}.log").read_text(errors="replace") if (build / f"{MAIN}.log").exists() else done.stdout
    if done.returncode != 0:
        print(log[-4000:])
        raise SystemExit("LaTeX failed")
    bad = [line for line in log.splitlines() if "undefined" in line.lower() or "multiply defined" in line.lower()]
    if bad:
        print("\n".join(bad[:20]))
        raise SystemExit("LaTeX: undefined or multiply defined references")
    if copy:
        shutil.copyfile(build / f"{MAIN}.pdf", BOOK / f"{MAIN}.pdf")
    print(f"latex   {MAIN}.pdf: ok")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="verify against the committed files; write nothing")
    parser.add_argument("--no-latex", action="store_true", help="skip the LaTeX compilation")
    args = parser.parse_args(argv)

    steps: list[tuple[str, Callable[[], None]]] = []
    text = values_tex(compute_values())
    target = BOOK / "generated" / "values.tex"
    if args.check:
        if not target.exists() or target.read_text() != text:
            print("values.tex differs from the recomputed values: run tools/build_book.py and commit the result")
            return 1
        print("values  identical to the committed file")
        for name, tikz in drawings().items():
            if (BOOK / "generated" / name).read_text() != tikz:
                print(f"{name} differs from the drawing of the current code: run tools/build_book.py and commit")
                return 1
        print("drawings identical to the committed files")
    else:
        target.parent.mkdir(exist_ok=True)
        target.write_text(text)
        print(f"values  {len(text.splitlines()) - 1} macros written")
        for name, tikz in drawings().items():
            (BOOK / "generated" / name).write_text(tikz)
        print("drawings written")
        steps.append(("figures", make_figures))
    steps.append(("listings", run_listings))
    if not args.no_latex:
        steps.append(("latex", lambda: run_latex(copy=not args.check)))
    for _, step in steps:
        step()
    return 0


if __name__ == "__main__":
    sys.exit(main())
