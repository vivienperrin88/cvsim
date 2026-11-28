"""qassian.mbqc (S15): patterns, open graphs, the standard form, the ideal lowering and the gadgets.

Independent references:

* **Closed form of the finite-squeezing wire**, derived by hand in the test docstring: the output
  quadratures are a linear function of the input and of the ancilla's vacuum noise, and the
  measured ``p`` is another; the output state is their Gaussian conditional, exact at any ``r``.
  The backend computes it instead by symplectic evolution and homodyne conditioning of the program.
* **Wavefunction of the ideal wire** on a non-Gaussian input: the projection of ``E0,1`` on an
  infinitely squeezed ancilla is a Fourier integral done on a grid, compared with the operators of
  the Fock oracle (``qassian.reference.fock_dense``) for ``S(ln w) F U(α, β)``. Cutoff 80 holds the
  output to 2e-16 in norm; the trapezoidal Fourier integral on a 4001-point grid over ``[−14, 14]``
  of a function decaying as ``e^{−x²/2}`` is spectrally accurate: measured error 3e-14, so 1e-10.
* **Ideal limit**: the gadgets against the symplectic maps they implement as ``r → ∞``, through the
  rate ``e^{−2r}`` of the error (the ratio of errors at ``r`` and ``r + 1`` is ``e²``).
* **Standard form**: a pattern and its standard form give the same state for the same outcomes
  (two programs that differ in their order of operations); the rule for the cubic parameter, which
  no Gaussian backend runs, is checked as a polynomial identity.

Tolerances: closed forms and backend runs are short chains of floating-point operations on
matrices of norm up to ``e^{2r}`` (``r ≤ 6``): 1e-12 relative to that scale.
"""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pytest

from qassian import backends, ir
from qassian.core import conventions as cv
from qassian.errors import InputError
from qassian.gaussian import GaussianState
from qassian.gaussian import symplectic as sy
from qassian.ir import Ref
from qassian.mbqc import E, Graph, M, N, OpenGraph, Pattern, X, Z, find_cv_flow, gadgets, lowering, outcome, to_program
from qassian.reference import fock_dense as fd

TOL = 1e-12


def close(a, b, scale: float = 1.0) -> bool:
    return bool(np.allclose(a, b, rtol=0, atol=TOL * max(1.0, scale)))


def random_input(seed: int, nodes: list[int]) -> list[ir.Op]:
    """A random pure Gaussian state with a random mean on ``nodes``, as input operations."""
    rng = np.random.default_rng(seed)
    S = sy.random_symplectic(rng, len(nodes), 0.6)
    ops = [ir.op("Symplectic", nodes, S=S)]
    for n in nodes:
        ops += [ir.op("X", n, s=float(rng.normal())), ir.op("Z", n, t=float(rng.normal()))]
    return ops


def input_moments(seed: int, nodes: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of :func:`random_input`, from the symplectic matrix and the shifts."""
    rng = np.random.default_rng(seed)
    S = sy.random_symplectic(rng, len(nodes), 0.6)
    M_ = len(nodes)
    mean = np.zeros(2 * M_)
    for k in range(M_):
        mean[k], mean[M_ + k] = rng.normal(), rng.normal()
    return mean, S @ S.T / 2


def run(pattern: Pattern, inputs: list[ir.Op], values: dict[int, float]):
    result = backends.run(to_program(pattern, inputs), "gaussian", outcomes={f"m{n}": v for n, v in values.items()})
    return result.state


def wire_map(w: float, alpha: float, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """``S(ln w) F U(α, β)`` as ``x → B x + b``: first ``P(2β)``, then ``p → p + α``."""
    T = cv.squeezing(math.log(w)) @ cv.fourier()
    return T @ cv.shear(2 * beta), T @ np.array([0.0, alpha])


# ----------------------------------------------------------------------------- commands and validation
def test_commands_validate_their_parameters():
    """Commands reject what has no meaning: a negative node, one node for an edge, non-finite values."""
    with pytest.raises(InputError, match="node"):
        N(-1, 0.5)
    with pytest.raises(InputError, match="two different nodes"):
        E(2, 2)
    with pytest.raises(InputError, match="r"):
        N(0, math.inf)
    with pytest.raises(InputError, match="alpha"):
        M(0, math.nan)
    assert M(0, alpha=ir.ref("m3") * 0 + 0.5).alpha == 0.5  # a constant polynomial becomes a number


@pytest.mark.parametrize(
    ("commands", "inputs", "message"),
    [
        ([N(0, 1), N(0, 1)], [], "already prepared"),
        ([N(1, 1)], [1], "already prepared"),
        ([E(0, 1)], [0], "not prepared"),
        ([M(0), Z(0, 1.0)], [0], "measured"),
        ([N(1, 1), E(0, 1), X(1, outcome(0))], [0], "refers to outcome"),
        ([N(1, 1), M(1), X(0, ir.ref("a"))], [0], "refers to outcome"),
        ([N(1, 1), M(1, outcome(1))], [0], "refers to outcome"),
        (["N0"], [], "not N, E, M, X or Z"),
    ],
)
def test_pattern_rejects_what_cannot_run(commands, inputs, message):
    """A pattern is validated in time order: every node live when used, every outcome measured before."""
    with pytest.raises(InputError, match=message):
        Pattern(commands, inputs)


def test_pattern_rejects_repeated_inputs():
    """Inputs are distinct nodes."""
    with pytest.raises(InputError, match="distinct"):
        Pattern([], [0, 0])


def test_pattern_records_nodes_measured_and_outputs():
    """The views of a chain: every node, the measured ones in time order, the outputs sorted."""
    p = gadgets.chain(2.0, [(0.1, 0.0), (0.0, 0.2), (0.3, 0.1)])
    assert p.nodes == (0, 1, 2, 3)
    assert p.measured == (0, 1, 2)
    assert p.outputs == (3,)
    assert p.inputs == (0,)


def test_graph_sums_the_weights_of_repeated_edges():
    """Two ``E`` on the same pair compose: ``exp(i w1 q q') exp(i w2 q q') = exp(i (w1 + w2) q q')``."""
    p = Pattern([N(5, 1), N(7, 1), E(5, 7, 0.4), E(7, 5, 0.5), E(2, 7, -1.0)], inputs=[2])
    A = p.graph().adjacency
    assert close(A, [[0.0, 0.0, -1.0], [0.0, 0.0, 0.9], [-1.0, 0.9, 0.0]])


def test_open_graph_of_a_pattern():
    """The open graph keeps the node labels, the inputs, the outputs, and which nodes are measured."""
    og = gadgets.cz_gadget(2.0, 0.7).open_graph()
    assert og.nodes == (0, 1, 2, 3)
    assert (og.inputs, og.outputs, og.measured, og.prepared) == ((0, 1), (2, 3), (0, 1), (2, 3))
    assert close(og.graph.adjacency, [[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0.7], [0, 1, 0.7, 0]])


def test_open_graph_rejects_bad_labels():
    """Labels must name distinct nodes of the graph."""
    g = Graph.from_edges(2, [(0, 1, 1.0)])
    assert OpenGraph(g, [0], [1]).nodes == (0, 1)
    with pytest.raises(InputError, match="nodes must be 2 distinct"):
        OpenGraph(g, [0], [1], nodes=[4, 4])
    with pytest.raises(InputError, match="inputs must be distinct"):
        OpenGraph(g, [2], [1])
    with pytest.raises(InputError, match="outputs must be distinct"):
        OpenGraph(g, [0], [1, 1])


# ----------------------------------------------------------------------------- the wire
@pytest.mark.parametrize("r", [0.5, 2.0, 5.0])
def test_wire_matches_its_exact_finite_squeezing_state(r):
    """The wire at finite ``r``, against its closed form (derived here, exact for any input).

    With ancilla ``q1 = e^{r} q1⁰``, ``p1 = e^{−r} p1⁰`` (vacuum quadratures of variance 1/2), the
    edge gives ``p0 → p0 + w q1`` and ``p1 → p1 + w q0``; ``U`` gives ``p0 → p0 + 2βq0 + α``. The
    outcome is ``m = u + α + w q1`` with ``u = 2βq0 + p0``; after ``X1(−m/w)``,
    ``q1 − m/w = −(u + α)/w`` and ``p1 = w q0 + e^{−r} p1⁰``: output ``= B x + b + (0, e^{−r} p1⁰)``
    with ``(B, b)`` the ideal map. Conditioning on ``m`` (variance ``s = aᵀVa + w² e^{2r}/2``,
    covariance ``c = B V a`` with the output, ``a = (2β, 1)``) gives the state below.
    """
    w, alpha, beta, m0 = 1.7, 0.3, 0.2, 0.37
    mean_in, V = input_moments(11, [0])
    out = run(gadgets.wire(r, w, alpha, beta), random_input(11, [0]), {0: m0})
    B, b = wire_map(w, alpha, beta)
    a = np.array([2 * beta, 1.0])
    s = a @ V @ a + w**2 * math.exp(2 * r) / 2
    c = B @ V @ a
    mean = B @ mean_in + b + c * (m0 - a @ mean_in - alpha) / s
    cov = B @ V @ B.T + np.diag([0.0, math.exp(-2 * r) / 2]) - np.outer(c, c) / s
    assert close(out.mean, mean, math.exp(2 * r))
    assert close(out.cov, cov, math.exp(2 * r))


def test_ideal_wire_teleports_a_non_gaussian_wavefunction():
    """``r → ∞``: the output wavefunction is ``√w φ̃(−w q)``, ``φ = U(α, β)ψ`` (derivation below).

    The ancilla becomes ``|p = 0⟩``, flat in ``q1``; the edge multiplies by ``e^{iw q0 q1}``; projecting
    node 0 on ``⟨p = m|`` gives ``∫ dq0 e^{−i m q0} φ(q0) e^{iw q0 q1} = φ̃(m − w q1)``; ``X1(−m/w)``
    shifts ``q1`` by ``−m/w``: ``φ̃(−w q1)``, and ``√w`` normalises. Compared, up to a global phase,
    with ``S(ln w) F Z(α) P(2β)`` of the Fock oracle on the superposition ``|0⟩ + 0.6|1⟩ + 0.3i|2⟩``.
    """
    cutoff, w, alpha, beta = 80, 1.3, 0.4, 0.15
    c = np.zeros(cutoff, complex)
    c[:3] = [1.0, 0.6, 0.3j]
    c /= math.sqrt(np.vdot(c, c).real)
    T = (
        fd.squeezing(math.log(w), 0.0, 1, cutoff)
        @ fd.rotation(math.pi / 2, 1, cutoff)
        @ fd.displacement(1j * alpha / math.sqrt(2), 1, cutoff)
        @ fd.shear(2 * beta, 1, cutoff)
    )
    q = np.linspace(-9.0, 9.0, 721)
    oracle = (T @ c) @ fd.hermite_functions(cutoff, q)

    x = np.linspace(-14.0, 14.0, 4001)
    phi = (c @ fd.hermite_functions(cutoff, x)) * np.exp(1j * (alpha * x + beta * x**2))
    fourier = np.exp(-1j * np.outer(-w * q, x)) @ phi * (x[1] - x[0]) / math.sqrt(2 * math.pi)
    grid = math.sqrt(w) * fourier
    phase = np.vdot(grid, oracle) / abs(np.vdot(grid, oracle))
    assert np.allclose(grid * phase, oracle, rtol=0, atol=1e-10)


def test_fock_oracle_operators_are_the_symplectic_maps_used():
    """The Fock operators of the previous test are the gates of ``wire_map`` (Heisenberg maps)."""
    cutoff = 40
    pairs = [
        (fd.rotation(math.pi / 2, 1, cutoff), cv.fourier(), [0.0, 0.0]),
        (fd.shear(0.3, 1, cutoff), cv.shear(0.3), [0.0, 0.0]),
        (fd.squeezing(math.log(1.3), 0.0, 1, cutoff), cv.squeezing(math.log(1.3)), [0.0, 0.0]),
        (fd.displacement(1j * 0.4 / math.sqrt(2), 1, cutoff), np.eye(2), [0.0, 0.4]),
    ]
    for U, S, shift in pairs:
        S_fock, d_fock = fd.heisenberg_map(U, 1, cutoff)
        assert np.allclose(S_fock, S, rtol=0, atol=1e-8)
        assert np.allclose(d_fock, shift, rtol=0, atol=1e-8)


# ----------------------------------------------------------------------------- ideal limits
def error_to_ideal(state, mean: np.ndarray, cov: np.ndarray) -> float:
    return float(max(np.abs(state.mean - mean).max(), np.abs(state.cov - cov).max()))


def affine_chain(w: float, steps: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    B, b = np.eye(2), np.zeros(2)
    for alpha, beta in steps:
        Bk, bk = wire_map(w, alpha, beta)
        B, b = Bk @ B, Bk @ b + bk
    return B, b


def test_chain_tends_to_the_product_of_its_steps_as_exp_minus_2r():
    """A chain of three wires: the error to ``T₂ T₁ T₀`` falls by ``e²`` per unit of ``r``."""
    w, steps, values = 1.3, [(0.2, -0.1), (0.0, 0.4), (0.5, -0.3)], {0: 0.3, 1: -0.8, 2: 0.5}
    mean_in, V = input_moments(5, [0])
    B, b = affine_chain(w, steps)
    errors = [
        error_to_ideal(run(gadgets.chain(r, steps, w), random_input(5, [0]), values), B @ mean_in + b, B @ V @ B.T)
        for r in (4.0, 5.0, 6.0)
    ]
    assert errors[-1] < 1e-4
    for e1, e2 in zip(errors, errors[1:], strict=False):
        assert abs(e1 / e2 / math.e**2 - 1) < 0.02


def test_cz_gadget_tends_to_a_logical_cz_as_exp_minus_2r():
    """The CZ gadget implements ``CZ(g) (S(ln w) F)^{⊗2}`` on two inputs, error falling as ``e^{−2r}``."""
    w, g, values = 1.2, 0.7, {0: 0.4, 1: -0.6}
    mean_in, V = input_moments(9, [0, 1])
    T = cv.squeezing(math.log(w)) @ cv.fourier()
    B = cv.cz([[0.0, g], [g, 0.0]]) @ cv.embed(T, [0], 2) @ cv.embed(T, [1], 2)
    errors = [
        error_to_ideal(run(gadgets.cz_gadget(r, g, w), random_input(9, [0, 1]), values), B @ mean_in, B @ V @ B.T)
        for r in (4.0, 5.0, 6.0)
    ]
    assert errors[-1] < 1e-4
    for e1, e2 in zip(errors, errors[1:], strict=False):
        assert abs(e1 / e2 / math.e**2 - 1) < 0.02


def test_cz_gadget_without_its_z_corrections_is_wrong():
    """The ``Z`` corrections that an ``X`` leaves across the output edge are needed (a control test)."""
    w, g, r, values = 1.0, 0.7, 6.0, {0: 0.4, 1: -0.6}
    full = gadgets.cz_gadget(r, g, w)
    partial = Pattern([c for c in full.commands if not isinstance(c, Z)], full.inputs)
    mean_in, V = input_moments(9, [0, 1])
    T = cv.fourier()
    B = cv.cz([[0.0, g], [g, 0.0]]) @ cv.embed(T, [0], 2) @ cv.embed(T, [1], 2)
    assert error_to_ideal(run(full, random_input(9, [0, 1]), values), B @ mean_in, B @ V @ B.T) < 1e-4
    assert error_to_ideal(run(partial, random_input(9, [0, 1]), values), B @ mean_in, B @ V @ B.T) > 0.1


def test_gadgets_reject_a_zero_weight_and_an_empty_chain():
    """The corrections divide by the edge weight; a chain needs a step."""
    with pytest.raises(InputError, match="non-zero"):
        gadgets.wire(1.0, w=0.0)
    with pytest.raises(InputError, match="at least one step"):
        gadgets.chain(1.0, [])
    with pytest.raises(InputError, match="g"):
        gadgets.cz_gadget(1.0, math.nan)
    with pytest.raises(InputError, match="at least one step"):
        gadgets.chain_map([])


def test_ideal_maps_of_the_gadgets():
    """``wire_map``, ``chain_map`` and ``cz_map`` are the maps derived in this file (checked above by
    the Fock oracle and the ideal limits)."""
    steps = [(0.2, -0.1), (0.0, 0.4)]
    for got, expected in [
        (gadgets.wire_map(1.7, 0.3, 0.2), wire_map(1.7, 0.3, 0.2)),
        (gadgets.chain_map(steps, 1.3), affine_chain(1.3, steps)),
    ]:
        assert close(got[0], expected[0]) and close(got[1], expected[1])
    T = cv.squeezing(math.log(1.2)) @ cv.fourier()
    S, d = gadgets.cz_map(0.7, 1.2)
    assert close(S, cv.cz([[0.0, 0.7], [0.7, 0.0]]) @ cv.embed(T, [0], 2) @ cv.embed(T, [1], 2))
    assert close(d, np.zeros(4))


def test_wire_with_a_negative_weight_tends_to_its_map():
    """``w < 0``: ``D(w)`` is ``q → q/w``, ``p → wp`` (a squeezer times ``R(π)``); the wire tends to it."""
    w, values = -0.8, {0: 0.6}
    mean_in, V = input_moments(13, [0])
    S, d = gadgets.wire_map(w, 0.1, -0.2)
    assert close(S, -cv.squeezing(math.log(-w)) @ cv.fourier() @ cv.shear(2 * -0.2))  # R(π) = −I
    errors = [
        error_to_ideal(run(gadgets.wire(r, w, 0.1, -0.2), random_input(13, [0]), values), S @ mean_in + d, S @ V @ S.T)
        for r in (4.0, 5.0, 6.0)
    ]
    for e1, e2 in zip(errors, errors[1:], strict=False):
        assert abs(e1 / e2 / math.e**2 - 1) < 0.02


def test_fidelity_to_the_ideal_output():
    """``1 − F`` of the wire for a fixed outcome falls as ``e^{−4r}``; the ideal state has fidelity 1.

    The moments differ from the ideal ones by ``O(e^{−2r})`` (exact closed form above), but the
    output for a fixed outcome is pure and so is the ideal state: their fidelity is maximal at zero
    difference and loses only the square, ``O(e^{−4r})``. (Averaged over outcomes the output is
    mixed, and the loss is ``O(e^{−2r})``.) The losses at ``r = 3, 4, 5`` are 1e-6 to 1e-9, far above
    the fidelity's accuracy (1e-12 here), so the ratio ``e⁴`` per unit of ``r`` holds to 2 %.
    """
    w, alpha, beta = 1.3, 0.3, 0.2
    mean_in, V = input_moments(17, [0])
    inputs = GaussianState(mean_in, V)
    ideal = gadgets.wire_map(w, alpha, beta)
    S, d = ideal
    assert math.isclose(gadgets.fidelity_to_ideal(GaussianState(S @ mean_in + d, S @ V @ S.T), inputs, ideal), 1.0)
    outputs = [run(gadgets.wire(r, w, alpha, beta), random_input(17, [0]), {0: 0.2}) for r in (3.0, 4.0, 5.0)]
    losses = [1 - gadgets.fidelity_to_ideal(out, inputs, ideal) for out in outputs]
    for l1, l2 in zip(losses, losses[1:], strict=False):
        assert abs(l1 / l2 / math.e**4 - 1) < 0.02
    # averaged over m, the closed form gives the mixed state B V Bᵀ + diag(0, e^{−2r}/2) around B μ + b
    averaged = [
        1
        - GaussianState(S @ mean_in + d, S @ V @ S.T + np.diag([0.0, math.exp(-2 * r) / 2])).fidelity(
            GaussianState(S @ mean_in + d, S @ V @ S.T)
        )
        for r in (3.0, 4.0, 5.0)
    ]
    for l1, l2 in zip(averaged, averaged[1:], strict=False):
        assert abs(l1 / l2 / math.e**2 - 1) < 0.02
    with pytest.raises(InputError, match="acts on 2 modes"):
        gadgets.fidelity_to_ideal(inputs, inputs, gadgets.cz_map(0.5))


# ----------------------------------------------------------------------------- standard form
def test_standard_form_of_a_chain_absorbs_corrections_into_later_measurements():
    """A chain is not standard; its standard form is, and ends with corrections on the output only.

    ``X_{k+1}(s_k)``, ``s_k = −m_k / w``, reaches ``M_{k+1}`` and adds ``2β_{k+1} s_k`` to its ``α``;
    moved across the edge ``E_{k+1,k+2}`` it leaves ``Z_{k+2}(w s_k) = Z_{k+2}(−m_k)``, which reaches
    ``M_{k+2}`` and adds ``−m_k``.
    """
    w, steps = 1.3, [(0.2, -0.1), (0.0, 0.4), (0.5, -0.3)]
    p = gadgets.chain(3.0, steps, w)
    std = p.standardize()
    assert not p.is_standard and std.is_standard
    assert std.standardize() == std
    assert [type(c).__name__ for c in std.commands] == list("NNNEEEMMMZX")
    m0, m1 = 1.0, 0.5
    values = {ir.Ref("m0"): m0, ir.Ref("m1"): m1}
    first, second = std.commands[7], std.commands[8]
    assert isinstance(first, M) and isinstance(second, M) and (first.node, second.node) == (1, 2)
    expected_first = steps[1][0] + 2 * steps[1][1] * (-m0 / w)
    expected_second = steps[2][0] - m0 + 2 * steps[2][1] * (-m1 / w)
    assert math.isclose(first.alpha.evaluate(values), expected_first, rel_tol=0, abs_tol=TOL)
    assert math.isclose(second.alpha.evaluate(values), expected_second, rel_tol=0, abs_tol=TOL)
    assert (first.beta, second.beta) == (steps[1][1], steps[2][1])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_standard_form_gives_the_same_state_for_the_same_outcomes(seed):
    """A pattern with corrections everywhere and its standard form: the same output state."""
    rng = np.random.default_rng(seed)
    a0, a1 = outcome(0), outcome(1)
    p = Pattern(
        [
            N(1, 1.2), N(2, 0.8, 0.3), E(0, 1, 0.9), M(0, 0.2, -0.3), X(1, 0.5 * a0), Z(1, -a0),
            N(3, 1.0), E(1, 2, -0.7), E(1, 3, 1.1), M(1, a0, 0.25), X(2, a1 - 0.4 * a0), Z(3, 0.3 * a1 * a0),
            X(3, 0.2), E(2, 3, 0.6),
        ],
        inputs=[0],
    )  # fmt: skip
    values = {0: float(rng.normal()), 1: float(rng.normal())}
    inputs = random_input(seed, [0])
    a, b = run(p, inputs, values), run(p.standardize(), inputs, values)
    assert p.standardize().is_standard
    assert close(a.mean, b.mean, 10.0) and close(a.cov, b.cov, 10.0)


def test_cubic_rule_of_the_standard_form_is_a_polynomial_identity():
    """``X(s)`` then ``M^{α,β,γ}`` measures with ``U(q + s)``: the new parameters, up to a constant."""
    alpha, beta, gamma, s = 0.3, -0.7, 0.4, 1.1
    std = Pattern([X(0, s), M(0, alpha, beta, gamma)], inputs=[0]).standardize()
    m = std.commands[0]
    assert isinstance(m, M) and len(std.commands) == 1
    q = np.array([-1.0, 0.2, 0.9, 2.5])
    shifted = alpha * (q + s) + beta * (q + s) ** 2 + gamma * (q + s) ** 3
    new = m.alpha * q + m.beta * q**2 + m.gamma * q**3
    assert np.allclose(shifted - new, (shifted - new)[0], rtol=0, atol=TOL)
    assert m.gamma == gamma


# ----------------------------------------------------------------------------- signal shifting
def mixed_pattern() -> Pattern:
    """The pattern of the standard-form test above: outcome-dependent ``α``, corrections everywhere."""
    a0, a1 = outcome(0), outcome(1)
    return Pattern(
        [
            N(1, 1.2), N(2, 0.8, 0.3), E(0, 1, 0.9), M(0, 0.2, -0.3), X(1, 0.5 * a0), Z(1, -a0),
            N(3, 1.0), E(1, 2, -0.7), E(1, 3, 1.1), M(1, a0, 0.25), X(2, a1 - 0.4 * a0), Z(3, 0.3 * a1 * a0),
            X(3, 0.2), E(2, 3, 0.6),
        ],
        inputs=[0],
    )  # fmt: skip


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_signal_shifting_gives_the_same_state_for_the_shifted_outcomes(seed):
    """The shifted pattern with outcomes ``m'`` leaves the state the original leaves with ``m = m' + t(m')``: the
    output states agree for a chain (standard form) and for a pattern with non-affine corrections."""
    rng = np.random.default_rng(seed)
    for original in (gadgets.chain(1.1, [(0.3, 0.2), (-0.1, 0.4), (0.5, -0.2)], 1.3).standardize(), mixed_pattern()):
        shifted, shifts = original.shift_signals()
        new = {j: float(rng.normal()) for j in original.measured}
        values = {Ref(f"m{j}"): v for j, v in new.items()}
        old = {j: shifts[j].evaluate(values) if j in shifts else new[j] for j in original.measured}
        inputs = random_input(seed, [0])
        a, b = run(original, inputs, old), run(shifted, inputs, new)
        assert close(a.mean, b.mean, 10.0) and close(a.cov, b.cov, 10.0)


def test_signal_shifting_makes_a_gaussian_standard_form_non_adaptive():
    """After standardisation and signal shifting a chain measures with constant settings, the ``α`` of each step and
    its ``β``; only the output corrections depend on outcomes. The shift of node 1 is ``m₁ − 2β₁ m₀/w``: the
    ``2βs`` that the ``X`` correction ``s = −m₀/w`` brought into ``α`` (rule ``X M``)."""
    steps, w = [(0.3, 0.2), (-0.1, 0.4), (0.5, -0.2)], 1.3
    shifted, shifts = gadgets.chain(1.0, steps, w).standardize().shift_signals()
    ms = [c for c in shifted.commands if isinstance(c, M)]
    assert [(c.alpha, c.beta) for c in ms] == steps
    m0, m1 = Ref("m0"), Ref("m1")
    assert math.isclose(shifts[1].evaluate({m0: 1.0, m1: 0.0}), -2 * steps[1][1] / w, abs_tol=TOL)
    assert math.isclose(shifts[1].evaluate({m0: 0.0, m1: 1.0}), 1.0, abs_tol=TOL)
    corrections = [c.s if isinstance(c, X) else c.t for c in shifted.commands if isinstance(c, (X, Z))]
    assert corrections and all(isinstance(v, ir.Poly) for v in corrections)


def test_signal_shifting_keeps_an_adaptive_beta():
    """With a cubic phase the ``X`` correction makes ``β`` depend on the outcome (``β + 3γs``): it stays, only ``α``'s
    dependence is shifted. A pattern without outcome-dependent ``α`` is returned unchanged with no shifts."""
    p = Pattern([N(1, 1.0), E(0, 1), M(0), X(1, -outcome(0)), M(1, 0.0, 0.2, 0.1)], inputs=[0]).standardize()
    shifted, shifts = p.shift_signals()
    m1 = next(c for c in shifted.commands if isinstance(c, M) and c.node == 1)
    assert isinstance(m1.beta, ir.Poly) and not isinstance(m1.alpha, ir.Poly) and set(shifts) == {1}
    assert gadgets.wire(1.0).shift_signals() == (gadgets.wire(1.0), {})


# ----------------------------------------------------------------------------- space
def space_of_order(pattern: Pattern, order: tuple[int, ...]) -> int:
    """``max_space`` of measuring in ``order`` and preparing each node just in time, from the formula: before the
    ``i``-th measurement the live nodes are the inputs and the closed neighbourhoods of the first ``i`` measured
    nodes, minus the first ``i − 1``; at the end, the outputs."""
    g, nodes = pattern.graph(), pattern.nodes
    closed = {n: {n} | {nodes[k] for k in g.neighbours(nodes.index(n))} for n in nodes}
    largest = len(pattern.outputs)
    for i in range(len(order)):
        live = (set(pattern.inputs) | set().union(*(closed[j] for j in order[: i + 1]))) - set(order[:i])
        largest = max(largest, len(live))
    return largest


def least_space(pattern: Pattern) -> int:
    """The least ``max_space`` over every measurement order that respects the dependencies of the settings."""
    std = pattern.standardize()
    deps = {c.node: {int(r.label[1:]) for v in (c.alpha, c.beta, c.gamma) if isinstance(v, ir.Poly) for r in v.refs}
            for c in std.commands if isinstance(c, M)}  # fmt: skip
    valid = (o for o in itertools.permutations(deps) if all(deps[j] <= set(o[:i]) for i, j in enumerate(o)))
    return min(space_of_order(std, o) for o in valid)


def flow_pattern() -> Pattern:
    """The pattern of the CV flow of the open graph of Booth and Markham's Fig. 2 (see ``test_flows.py``)."""
    edges = [(0, 3, 3), (0, 4, 1), (1, 4, 1), (1, 5, 1), (2, 3, 6), (2, 5, 4),
             (3, 6, 3), (3, 7, 1), (4, 6, 2), (4, 8, 4), (5, 7, 1), (5, 8, 1)]  # fmt: skip
    flow = find_cv_flow(OpenGraph(Graph.from_edges(9, edges), [0, 1, 2], [6, 7, 8]))
    assert flow is not None
    return flow.to_pattern(1.0, {j: (0.1 * j, 0.05) for j in range(6)})


SPACE_CASES = {
    "chain": lambda: gadgets.chain(1.0, [(0.1, 0.2), (0.3, 0.4), (0.0, 0.5), (0.2, 0.1)]),
    "cz_gadget": lambda: gadgets.cz_gadget(1.0, 0.7),
    "figure_2_flow": flow_pattern,
    "mixed": mixed_pattern,
}


def test_max_space_counts_live_nodes():
    """A wire holds two nodes; a chain of four steps in standard form prepares all five before measuring; the CZ
    gadget holds its four nodes."""
    assert gadgets.wire(1.0).max_space() == 2
    assert gadgets.chain(1.0, [(0.0, 0.0)] * 4).standardize().max_space() == 5
    assert gadgets.cz_gadget(1.0, 0.5).max_space() == 4


@pytest.mark.parametrize("name", sorted(SPACE_CASES))
def test_minimize_space_is_the_same_computation_with_least_space(name):
    """The reordered pattern gives the same state for the same outcomes, its ``max_space`` is the formula's for its
    measurement order, and it reaches the least ``max_space`` of an exhaustive search over the orders."""
    pattern = SPACE_CASES[name]()
    small = pattern.minimize_space()
    order = tuple(c.node for c in small.commands if isinstance(c, M))
    assert small.max_space() == space_of_order(small, order) == least_space(pattern)
    assert small.max_space() <= pattern.standardize().max_space()
    rng = np.random.default_rng(5)
    values = {j: float(rng.normal()) for j in pattern.measured}
    inputs = random_input(5, list(pattern.inputs))
    a, b = run(pattern, inputs, values), run(small, inputs, values)
    assert close(a.mean, b.mean, 10.0) and close(a.cov, b.cov, 10.0)


def test_minimize_space_of_a_chain_holds_two_nodes():
    """A chain of any length needs only two live nodes once each step is prepared just before it is used."""
    assert gadgets.chain(1.0, [(0.1, 0.2)] * 6).minimize_space().max_space() == 2


# ----------------------------------------------------------------------------- text and JSON
def test_text_of_a_pattern():
    """``str`` lists the commands, omitting default parameters."""
    p = gadgets.wire(1.0, 1.3, 0.3, 0.2)
    assert str(p) == "N1(r=1) E0,1(w=1.3) M0(alpha=0.3, beta=0.2) X1(-0.769231*m0)"
    assert str(Pattern([N(0, 0.5, 0.1), N(1, 2), E(0, 1), M(0), Z(1, 1.5)])) == (
        "N0(r=0.5, θ=0.1) N1(r=2) E0,1 M0 Z1(1.5)"
    )


def test_json_round_trip():
    """``to_json`` then ``from_json`` gives back an equal pattern, expressions included."""
    for p in (gadgets.chain(2.0, [(0.2, -0.1), (0.0, 0.4)]).standardize(), gadgets.cz_gadget(1.5, 0.7, 1.2)):
        data = json.loads(p.to_json())
        assert data["schema"] == "qassian.pattern/1"
        assert Pattern.from_json(p.to_json()) == p
        assert Pattern.from_dict(p.to_dict()) == p


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{", "not JSON"),
        ('{"schema": "other"}', "not a qassian.pattern/1"),
        ('{"schema": "qassian.pattern/1"}', "malformed"),
        ('{"schema": "qassian.pattern/1", "commands": [{"Q": {}}]}', "unknown command"),
        ('{"schema": "qassian.pattern/1", "commands": [{"N": {}, "E": {}}]}', "one-key object"),
        ('{"schema": "qassian.pattern/1", "commands": [{"N": {"node": 0}}]}', "malformed"),
    ],
)
def test_json_errors(text, message):
    """Malformed JSON is refused with the reason."""
    with pytest.raises(InputError, match=message):
        Pattern.from_json(text)


# ----------------------------------------------------------------------------- lowering
def test_lowering_maps_each_command_to_operations():
    """N → Squeezed(r, 2θ), E → CZ(w), M → Z(α) P(2β) Homodyne(π/2), X and Z → shifts; modes ``n<node>``."""
    p = Pattern([N(4, 0.5, 0.3), E(0, 4, 0.9), M(0, 0.2, 0.1), X(4, 2 * outcome(0)), Z(4, 1.0)], inputs=[0])
    prog = to_program(p, [ir.op("Squeezed", 0, r=0.2)])
    assert [m.name for m in prog.modes] == ["n0", "n4"]
    assert lowering.mode_name(4) == "n4"
    got = [(o.name, o.modes, dict(o.params), o.label) for o in prog.ops]
    assert got == [
        ("Squeezed", (0,), {"r": 0.2, "phi": 0.0}, ""),
        ("Squeezed", (1,), {"r": 0.5, "phi": 0.6}, ""),
        ("CZ", (0, 1), {"g": 0.9}, ""),
        ("Z", (0,), {"t": 0.2}, ""),
        ("P", (0,), {"s": 0.2}, ""),
        ("Homodyne", (0,), {"phi": math.pi / 2, "efficiency": 1.0, "electronic": 0.0, "outcome": None}, "m0"),
        ("X", (1,), {"s": 2 * ir.ref("m0")}, ""),
        ("Z", (1,), {"t": 1.0}, ""),
    ]


def test_lowering_measures_p_and_reports_it():
    """``M`` of a node in a known state: the outcomes have the mean ``⟨p⟩ + α`` and the variance of ``p``."""
    p = Pattern([M(0, alpha=0.5)], inputs=[0])
    prog = to_program(p, [ir.op("Squeezed", 0, r=0.4), ir.op("Z", 0, t=1.2), ir.op("X", 0, s=-3.0)])
    rng = np.random.default_rng(3)
    shots = backends.run(prog, "gaussian", rng, shots=4000)
    values = shots.values("m0")
    variance = math.exp(2 * 0.4) / 2  # Squeezed(r, 0) squeezes q: p has variance e^{2r}/2
    n = values.size
    assert abs(values.mean() - 1.7) < 5 * math.sqrt(variance / n)  # 5σ
    assert abs(values.var() - variance) < 5 * variance * math.sqrt(2 / n)


def test_lowering_refuses_cubic_measurements_and_bad_inputs():
    """``γ ≠ 0`` has no Gaussian lowering (S32); inputs act on input nodes only, without measuring."""
    with pytest.raises(InputError, match="cubic"):
        to_program(Pattern([M(0, gamma=0.1)], inputs=[0]))
    p = gadgets.wire(1.0)
    with pytest.raises(InputError, match="input nodes"):
        to_program(p, [ir.op("Squeezed", 1, r=0.2)])
    with pytest.raises(InputError, match="input nodes"):
        to_program(p, [ir.op("Homodyne", 0, label="x")])
