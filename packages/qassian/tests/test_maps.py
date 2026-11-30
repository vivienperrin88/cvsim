"""qassian.gaussian.maps and mbqc.pattern_map (S17): the exact Gaussian map of a program with measurements.

Independent references:

* **Deferred measurement**: the same program with every homodyne measurement of ``p`` left undone and
  every correction ``X_k(c m_j)``, ``Z_k(c m_j)`` replaced by the unitary ``exp(−i c p_j p_k)``,
  ``exp(i c p_j q_k)`` (a controlled shift; derived in the test), run on the Gaussian backend with
  the measured modes traced out at the end. A detector of efficiency ``η`` and electronic noise
  ``v_el`` is the random displacement of variance ``(1 − η + v_el)/(2η)`` before an ideal measurement.
  The backend evolves states by symplectic matrices; ``program_map`` tracks rows of variables: the
  two share only the gate matrices of ``gaussian.program_ops``, themselves checked against the Fock
  oracle in ``test_circuits.py``. Round-off: 1e-11 relative to ``e^{2r}``.
* **Fock oracle**: the deferred program of the wire at ``r = 0.3`` on the dense Fock backend
  (cutoff 40: truncation below 1e-8 in the moments, so 1e-7).
* **Closed form**: the wire averaged over outcomes is the ideal map with ``½e^{−2r}`` added to ``p``
  (S15, derived in the guide book).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qassian import backends, ir
from qassian.core import conventions as cv
from qassian.errors import InputError
from qassian.gaussian import GaussianState
from qassian.gaussian import symplectic as sy
from qassian.gaussian.maps import program_map
from qassian.ir import Poly
from qassian.mbqc import Graph, OpenGraph, Pattern, X, find_cv_flow, gadgets, pattern_map, to_program

TOL = 1e-11


def controlled_shift(kind: str, c: float) -> np.ndarray:
    """Symplectic matrix on ``(j, k)`` of ``exp(−i c p_j p_k)`` (``kind = "X"``) or ``exp(i c p_j q_k)`` (``"Z"``).

    With ``U = e^{iG}``, ``U† A U = A − i[G, A]`` for a quadratic ``G``. ``G = −c p_j p_k``: ``q_k → q_k + c p_j``
    (``X_k(c m_j)`` with ``m_j = p_j``) and ``q_j → q_j + c p_k``. ``G = c p_j q_k``: ``p_k → p_k + c p_j``
    (``Z_k(c m_j)``) and ``q_j → q_j − c q_k``. Order ``(q_j, q_k, p_j, p_k)``.
    """
    S = np.eye(4)
    if kind == "X":
        S[1, 2] = c  # q_k += c p_j
        S[0, 3] = c  # q_j += c p_k
    else:
        S[3, 2] = c  # p_k += c p_j
        S[0, 1] = -c  # q_j -= c q_k
    assert cv.is_symplectic(S)
    return S


def deferred(program: ir.Program) -> ir.Program:
    """``program`` with its homodyne measurements of ``p`` deferred: measured modes kept, corrections made unitary."""
    measured: dict[str, int] = {}
    ops = []
    for o in program.ops:
        if o.name == "Homodyne":
            assert math.isclose(o.params["phi"], math.pi / 2)
            noise = (1 - o.params["efficiency"] + o.params["electronic"]) / (2 * o.params["efficiency"])
            if noise:
                ops.append(ir.op("AdditiveNoise", o.modes[0], sigma2=noise))
            measured[o.label] = o.modes[0]
        elif o.references:
            value = o.params["s" if o.name == "X" else "t"]
            assert isinstance(value, Poly)
            if value.constant:
                ops.append(ir.op(o.name, o.modes[0], **{"s" if o.name == "X" else "t": value.constant}))
            for mono, c in value.terms:
                if mono:
                    ((ref, _),) = mono
                    j, k = measured[ref.label], o.modes[0]
                    ops.append(ir.op("Symplectic", (j, k), S=controlled_shift(o.name, c)))
        else:
            ops.append(o)
    return ir.Program(program.modes, ops)


def averaged_output(pattern: Pattern, inputs: list[ir.Op], backend: str = "gaussian", **options):
    """The output of the deferred program: the state of the pattern's outputs averaged over outcomes."""
    program = to_program(pattern, inputs)
    result = backends.run(deferred(program), backend, **options)
    keep = [pattern.nodes.index(n) for n in pattern.outputs]
    state = result.state
    return state.reduce(keep) if isinstance(state, GaussianState) else state.reduce(keep).moments()


def input_ops(nodes: tuple[int, ...]) -> list[ir.Op]:
    rng = np.random.default_rng(len(nodes))
    ops = [ir.op("Symplectic", list(nodes), S=sy.random_symplectic(rng, len(nodes), 0.4))]
    return ops + [ir.op("X", n, s=float(rng.normal(0, 0.5))) for n in nodes]


def input_state(nodes: tuple[int, ...]) -> GaussianState:
    ops = input_ops(nodes)
    local = [ir.op(o.name, [nodes.index(m) for m in o.modes], **o.params) for o in ops]
    return backends.run(ir.Program([f"n{n}" for n in nodes], local)).state


def figure_2_pattern(r: float) -> Pattern:
    edges = [(0, 3, 3), (0, 4, 1), (1, 4, 1), (1, 5, 1), (2, 3, 6), (2, 5, 4),
             (3, 6, 3), (3, 7, 1), (4, 6, 2), (4, 8, 4), (5, 7, 1), (5, 8, 1)]  # fmt: skip
    flow = find_cv_flow(OpenGraph(Graph.from_edges(9, edges), [0, 1, 2], [6, 7, 8]))
    assert flow is not None
    return flow.to_pattern(r, {j: (0.1 * j, 0.05) for j in range(6)})


PATTERNS = {
    "wire": lambda r: gadgets.wire(r, 1.3, 0.3, 0.2),
    "chain": lambda r: gadgets.chain(r, [(0.2, -0.1), (0.0, 0.4), (0.5, 0.3)], 1.2),
    "cz_gadget": lambda r: gadgets.cz_gadget(r, 0.7, 1.1),
    "figure_2_flow": figure_2_pattern,
    "uncorrected_wire": lambda r: Pattern([c for c in gadgets.wire(r).commands if not isinstance(c, X)], [0]),
}


# ----------------------------------------------------------------------------- against references
@pytest.mark.parametrize("name", sorted(PATTERNS))
@pytest.mark.parametrize("r", [0.5, 2.0])
def test_map_equals_the_deferred_measurement_program(name, r):
    """For each pattern, ``map.apply(input)`` is the deferred program's output, at low and high squeezing; the
    uncorrected wire, whose output depends on the outcome, is no exception (its noise grows as ``e^{2r}``)."""
    pattern = PATTERNS[name](r)
    m = pattern_map(pattern)
    out = m.apply(input_state(pattern.inputs))
    ref = averaged_output(pattern, input_ops(pattern.inputs))
    scale = math.exp(2 * r)
    assert np.allclose(out.mean, ref.mean, rtol=0, atol=TOL * scale)
    assert np.allclose(out.cov, ref.cov, rtol=0, atol=TOL * scale)


def test_map_of_the_wire_against_the_fock_oracle():
    """The deferred wire at ``r = 0.3`` on the dense Fock backend (cutoff 40) has the map's moments (1e-7)."""
    pattern = gadgets.wire(0.3, 1.0)
    vacuum_in = [ir.op("Squeezed", 0, r=0.1)]
    mean, cov = averaged_output(pattern, vacuum_in, "fock", cutoff=40)
    out = pattern_map(pattern).apply(GaussianState.squeezed(0.1))
    assert np.allclose(mean, out.mean, rtol=0, atol=1e-7) and np.allclose(cov, out.cov, rtol=0, atol=1e-7)


@pytest.mark.parametrize("r", [0.5, 1.5, 3.0])
def test_wire_map_is_the_closed_form(r):
    """The wire's map is its ideal map exactly, with noise ``diag(0, ½e^{−2r})``, at any squeezing."""
    m = pattern_map(gadgets.wire(r, 1.3, 0.3, 0.2))
    S, d = gadgets.wire_map(1.3, 0.3, 0.2)
    assert np.allclose(m.X, S, rtol=0, atol=TOL) and np.allclose(m.d, d, rtol=0, atol=TOL)
    assert np.allclose(m.Y, np.diag([0.0, math.exp(-2 * r) / 2]), rtol=0, atol=TOL)


# ----------------------------------------------------------------------------- the ledger
def test_shares_sum_to_the_noise_and_name_the_nodes():
    """A three-step chain: one share per ancilla, ``N1``, ``N2``, ``N3`` (kind ``squeezing``), summing to ``Y``; the
    ledger of an input reproduces ``map.apply`` and books each share under its node, after a ``program`` step that
    carries the signal and adds no noise."""
    m = pattern_map(gadgets.chain(1.0, [(0.2, -0.1), (0.0, 0.4), (0.5, 0.3)]))
    assert [(s.component, s.kind) for s in m.shares] == [("N1", "squeezing"), ("N2", "squeezing"), ("N3", "squeezing")]
    assert np.allclose(sum(s.cov for s in m.shares), m.Y, rtol=0, atol=TOL)
    state = GaussianState.squeezed(0.3, 0.4)
    ledger = m.ledger(state)
    assert np.allclose(ledger.state.cov, m.apply(state).cov, rtol=0, atol=TOL)
    assert np.allclose(ledger.state.mean, m.apply(state).mean, rtol=0, atol=TOL)
    booked = ledger.by("component")
    assert set(booked) == {"program", "N1", "N2", "N3"} and not np.any(booked["program"])  # the signal step adds none
    assert np.allclose(booked["N3"], m.shares[2].cov, rtol=0, atol=TOL)


def test_last_step_noise_is_its_own_ancilla():
    """In a chain the last ancilla's noise reaches the output as ``½e^{−2r}`` in ``p``, untouched by later gates."""
    r = 1.2
    m = pattern_map(gadgets.chain(r, [(0.0, 0.3), (0.0, -0.2)]))
    assert np.allclose(m.shares[-1].cov, np.diag([0.0, math.exp(-2 * r) / 2]), rtol=0, atol=TOL)


def test_program_map_with_loss_and_a_noisy_detector():
    """A program with a loss, a detector of efficiency 0.8 and electronic noise 0.1, a channel that adds no noise and
    a correction with a constant term: the map
    equals the deferred program and books the loss, the detector and the ancilla separately; the shares sum to ``Y``."""
    m0 = ir.ref("m")
    program = ir.Program(
        ["a", "b"],
        [
            ir.op("Squeezed", 1, component="ancilla", r=1.0, phi=math.pi),
            ir.op("CZ", (0, 1), g=1.0),
            ir.op("Loss", 0, component="fibre", noise_kind="loss", eta=0.9),
            ir.op("Homodyne", 0, component="detector", label="m", phi=math.pi / 2, efficiency=0.8, electronic=0.1),
            ir.op("AdditiveNoise", 1, sigma2=0.0),
            ir.op("X", 1, s=0.25 - m0),
        ],
    )
    m = program_map(program, [0])
    state = GaussianState.coherent(0.3 + 0.2j)
    ref = backends.run(deferred(ir.Program(["a", "b"], [ir.op("Coherent", 0, alpha=0.3 + 0.2j), *program.ops]))).state
    out = m.apply(state)
    assert np.allclose(out.cov, ref.reduce([1]).cov, rtol=0, atol=TOL)
    assert np.allclose(out.mean, ref.reduce([1]).mean, rtol=0, atol=TOL)
    assert [s.component for s in m.shares] == ["ancilla", "fibre", "detector"]
    assert [s.kind for s in m.shares] == ["prepare", "loss", "measurement"]
    assert np.allclose(sum(s.cov for s in m.shares), m.Y, rtol=0, atol=TOL)


# ----------------------------------------------------------------------------- errors
def test_invalid_programs_and_uses():
    """Non-affine feed-forward, phase noise, heterodyne, a fixed outcome, a free parameter, bad inputs, a non-square
    map as a channel and a state of the wrong size raise InputError naming the problem."""
    m0 = ir.ref("m")
    base = [ir.op("Homodyne", 0, label="m", phi=math.pi / 2)]
    cases = [
        (ir.Program(["a", "b"], [*base, ir.op("X", 1, s=m0 * m0)]), [], "affine"),
        (ir.Program(["a"], [ir.op("PhaseNoise", 0, sigma=0.1)]), [], "not supported"),
        (ir.Program(["a"], [ir.op("Heterodyne", 0)]), [], "not supported"),
        (ir.Program(["a"], [ir.op("Homodyne", 0, outcome=0.1)]), [], "post-select"),
        (ir.Program(["a"], [ir.op("R", 0, theta=ir.Parameter("t"))]), [], "free parameters"),
        (ir.Program(["a"], [ir.op("Fock", 0, n=1)]), [], "not Gaussian"),
        (ir.Program(["a"], []), [0, 0], "distinct"),
        (ir.Program(["a"], []), [2], "distinct"),
    ]
    for program, inputs, match in cases:
        with pytest.raises(InputError, match=match):
            program_map(program, inputs)
    one_to_two = program_map(ir.Program(["a", "b"], []), [0])
    with pytest.raises(InputError, match="as many inputs as outputs"):
        one_to_two.channel()
    with pytest.raises(InputError, match="input modes"):
        one_to_two.apply(GaussianState.vacuum(2))
    square = pattern_map(gadgets.wire(1.0))
    assert np.allclose(square.channel().X, square.X, rtol=0, atol=0)


# ----------------------------------------------------------------------------- choice of correction
def test_l1_and_l2_corrections_give_the_same_map():
    """Node 2 measured first on the graph 0–2 (1.8), 1–3 (0.9), 2–3 (−1.8), inputs 1 and 2, outputs 0 and 3: its
    equation ``1.8 c₀ − 1.8 c₃ = 1`` has many solutions, ``(0.278, −0.278)`` by L2 and one node of weight 0.556 by L1.
    The two patterns have the same exact map, ``X``, ``Y`` and ``d``, at ``r = 0.3`` and ``1.5`` (1e-12): with as many
    inputs as outputs, the choice of correction changes the feed-forward, not the averaged computation or its noise."""
    from qassian.mbqc import check_order

    og = OpenGraph(Graph.from_edges(4, [(0, 2, 1.8), (1, 3, 0.9), (2, 3, -1.8)]), inputs=[1, 2], outputs=[0, 3])
    l2, l1 = check_order(og, [2, 1], "l2"), check_order(og, [2, 1], "l1")
    assert l2 is not None and l1 is not None
    assert np.allclose([l2.corrections[2][0], l2.corrections[2][3]], [1 / 3.6, -1 / 3.6], rtol=0, atol=TOL)
    assert len(l1.corrections[2]) == 1 and math.isclose(abs(next(iter(l1.corrections[2].values()))), 1 / 1.8)
    for r in (0.3, 1.5):
        a, b = pattern_map(l2.to_pattern(r)), pattern_map(l1.to_pattern(r))
        assert np.allclose(a.X, b.X, rtol=0, atol=1e-12) and np.allclose(a.Y, b.Y, rtol=0, atol=1e-12)
        assert np.allclose(a.d, b.d, rtol=0, atol=1e-12) and np.abs(a.Y).max() > 1e-3


# ----------------------------------------------------------------------------- one shot against the average
def wire_shot_spread(r: float) -> tuple[np.ndarray, float]:
    """For the wire (``w = 1.3``, ``α = 0.3``, ``β = 0.2``) on a squeezed input: the slope ``K`` of the output mean in
    the outcome (backend, two outcomes; the conditional mean is affine in ``m``) and the outcome's standard deviation
    ``√s``, ``s = aᵀVa + w² e^{2r}/2`` (S15 closed form, ``a = (2β, 1)``)."""
    w, alpha, beta = 1.3, 0.3, 0.2
    inputs = [ir.op("Squeezed", 0, r=0.4, phi=0.6)]
    program = to_program(gadgets.wire(r, w, alpha, beta), inputs)
    means = [backends.run(program, outcomes={"m0": m}).state.mean for m in (0.0, 1.0)]
    V = GaussianState.squeezed(0.4, 0.6).cov
    a = np.array([2 * beta, 1.0])
    return means[1] - means[0], math.sqrt(a @ V @ a + w**2 * math.exp(2 * r) / 2)


def test_one_shot_is_off_by_e_minus_r():
    """The slope of the output mean in the outcome is the closed form ``c/s`` (``c = S V a``, S15) to 1e-10, and the
    spread over shots ``|c|/√s`` falls by ``e`` (not ``e²``) per unit of ``r``: the slope falls as ``e^{−2r}`` while the
    outcome grows as ``e^{r}``. From ``r = 3`` to ``4`` the ratio is ``e`` within 5e-3: the next term,
    ``aᵀVa/(w² e^{2r}/2)``, is 3e-3 at ``r = 3``."""
    S, _ = gadgets.wire_map(1.3, 0.3, 0.2)
    V = GaussianState.squeezed(0.4, 0.6).cov
    c = S @ V @ np.array([0.4, 1.0])
    spreads = []
    for r in (3.0, 4.0):
        K, root_s = wire_shot_spread(r)
        assert np.allclose(K, c / root_s**2, rtol=1e-10, atol=0)
        spreads.append(np.abs(K).max() * root_s)
    assert spreads[0] / spreads[1] == pytest.approx(math.e, rel=5e-3)


def test_sampled_shots_have_the_predicted_spread():
    """4000 sampled shots of the wire at ``r = 3``: the standard deviation of the output mean over shots equals
    ``|K| √s`` for each quadrature within 5σ (the relative error of a standard deviation from ``N`` samples is
    ``1/√(2N)`` = 1.1 %), and their average equals the map's mean within 5 standard errors."""
    r = 3.0
    K, root_s = wire_shot_spread(r)
    program = to_program(gadgets.wire(r, 1.3, 0.3, 0.2), [ir.op("Squeezed", 0, r=0.4, phi=0.6)])
    shots = backends.run(program, rng=np.random.default_rng(42), shots=4000, keep_states=True)
    means = np.array([s.mean for s in shots.states])
    predicted = np.abs(K) * root_s
    assert np.all(np.abs(means.std(axis=0) - predicted) <= 5 * predicted / math.sqrt(2 * len(means)))
    expected = pattern_map(gadgets.wire(r, 1.3, 0.3, 0.2)).apply(GaussianState.squeezed(0.4, 0.6)).mean
    assert np.all(np.abs(means.mean(axis=0) - expected) <= 5 * predicted / math.sqrt(len(means)))
