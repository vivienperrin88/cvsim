"""Qubit patterns (roadmap Q2): commands, validation, standard form, signal shifting, lowering and execution.

The references are independent of the module under test: the dense pattern oracle of
``qubit_pattern_cases`` (the definitions of the commands with :mod:`qassian.reference.qubit_dense`),
closed forms (one-bit teleportation, the gate ``J(θ)`` of a measured wire), matrices for the Clifford
rules, and every branch of small patterns.
"""

from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
import pytest
from qubit_pattern_cases import (
    KEEP_Z,
    PLANES,
    every_branch,
    oracle_branch,
    oracle_clifford,
    random_pattern,
    random_pauli_pattern,
    same_up_to_phase,
)

from qassian import backends, ir
from qassian.errors import InputError
from qassian.ir import op
from qassian.mbqc import qubit_patterns as qp
from qassian.mbqc.pauli_removal import remove_pauli_measurements
from qassian.mbqc.qubit_flows import flow_of_pattern
from qassian.mbqc.qubit_patterns import C, E, M, N, QubitPattern, X, Z
from qassian.qubit import StateVector, gates
from qassian.reference import qubit_dense as dense

TOL = 1e-12  # round-off of a few gates


def assert_same_branches(a: QubitPattern, b: QubitPattern, relabel=lambda bits: bits) -> None:
    """Every branch of ``b`` has the probability and output state of branch ``relabel(bits)`` of ``a``."""
    assert a.outputs == b.outputs
    for bits, p, state in every_branch(b):
        p_a, state_a = oracle_branch(a, relabel(bits))
        assert p == pytest.approx(p_a, abs=1e-12)
        if p > 1e-12:
            assert same_up_to_phase(state, state_a)


# ----------------------------------------------------------------------------- commands
class TestCommands:
    def test_defaults_and_conversions(self):
        """N defaults to |+⟩ (plane XY, angle 0); domains become frozensets of nodes; C checks its index."""
        assert N(2) == N(2, "XY", 0.0)
        m = M(3, "YZ", 0.5, [0, 1], {2})
        assert m.s_domain == frozenset({0, 1}) and m.t_domain == frozenset({2})
        assert X(1, (0,)).domain == frozenset({0}) and Z(1).domain == frozenset()
        assert C(0, 6).index == 6

    @pytest.mark.parametrize(
        ("make", "message"),
        [
            (lambda: N(0, "XX"), "plane must be one of"),
            (lambda: N(0, angle=math.inf), "angle"),
            (lambda: N(-1), "node"),
            (lambda: E(1, 1), "two different nodes"),
            (lambda: M(0, s_domain="12"), "collection of nodes"),
            (lambda: M(0, t_domain=3), "collection of nodes"),
            (lambda: X(0, [-1]), "domain"),
            (lambda: C(0, 24), r"Clifford index in \[0, 24\)"),
            (lambda: C(0, 1.5), "index"),
        ],
    )
    def test_invalid_commands(self, make, message):
        """Each malformed command raises InputError saying what was expected."""
        with pytest.raises(InputError, match=message):
            make()


class TestValidation:
    def test_inputs_outputs_and_measured(self):
        """Outputs are the live nodes, sorted; measured nodes are in time order."""
        p = QubitPattern([N(2), E(0, 2), N(1), E(1, 2), M(2), M(0, s_domain={2})], inputs=[0])
        assert p.measured == (2, 0) and p.outputs == (1,) and p.nodes == (0, 1, 2)

    @pytest.mark.parametrize(
        ("commands", "inputs", "message"),
        [
            ([N(0)], [0], "node 0 is an input or already prepared"),
            ([N(1), N(1)], [], "already prepared"),
            ([E(0, 1)], [0], "acts on node 1, which is not prepared"),
            ([M(0), X(0)], [0], "acts on node 0, which is measured"),
            ([N(1), M(1, s_domain={0})], [0], r"depends on node\(s\) \[0\]"),
            ([N(1), Z(1, {1})], [], r"depends on node\(s\) \[1\]"),
            (["N1"], [], "not N, E, M, X, Z or C"),
        ],
    )
    def test_patterns_that_cannot_run(self, commands, inputs, message):
        """A pattern that cannot run raises InputError naming the command and the node."""
        with pytest.raises(InputError, match=message):
            QubitPattern(commands, inputs)

    def test_repeated_inputs(self):
        """Inputs must be distinct."""
        with pytest.raises(InputError, match="inputs must be distinct"):
            QubitPattern([], [0, 0])


class TestViews:
    def test_graph_and_open_graph(self):
        """The graph holds the E commands; an edge made twice is gone (CZ² = I)."""
        p = QubitPattern([N(1), N(2), E(0, 1), E(1, 2), E(2, 0), E(0, 2), M(0)], inputs=[0])
        adjacency = p.graph().adjacency
        assert np.array_equal(adjacency, [[0, 1, 0], [1, 0, 1], [0, 1, 0]])
        og = p.open_graph()
        assert og.inputs == (0,) and og.outputs == (1, 2) and og.nodes == (0, 1, 2)

    def test_text(self):
        """Commands print in time order, with planes, angles, domains and Clifford names."""
        p = QubitPattern(
            [
                N(1),
                N(2, "YZ", 0.5),
                E(0, 1),
                M(0, "XY", 0.25, {}, {}),
                M(1, "XZ", 1, {0}, {0}),
                X(2, {0, 1}),
                Z(2, {1}),
                C(2, 6),
            ],
            [0],
        )
        assert str(p) == "N1 N2(YZ, 0.5) E0,1 M0(XY, 0.25) M1(XZ, 1)[s={0}][t={0}] X2{0,1} Z2{1} C2(H)"

    def test_json_round_trip(self):
        """A pattern survives to_json and from_json, domains included."""
        p = random_pattern(np.random.default_rng(3), 2, 30)
        q = QubitPattern.from_json(p.to_json())
        assert q == p and q.to_dict()["schema"] == "qassian.qubit-pattern/1"

    @pytest.mark.parametrize(
        ("data", "message"),
        [
            ({"schema": "qassian.pattern/1", "commands": []}, "not a qassian.qubit-pattern/1"),
            ({"schema": qp.SCHEMA}, "malformed"),
            ({"schema": qp.SCHEMA, "commands": [{"N": {"node": 0}, "E": {}}]}, "one-key object"),
            ({"schema": qp.SCHEMA, "commands": [{"Q": {}}]}, "unknown command 'Q'"),
            ({"schema": qp.SCHEMA, "commands": [{"N": {"qubit": 0}}]}, "malformed"),
        ],
    )
    def test_bad_json(self, data, message):
        """Malformed data raises InputError."""
        with pytest.raises(InputError, match=message):
            QubitPattern.from_dict(data)

    def test_bad_json_text(self):
        """Text that is not JSON raises InputError."""
        with pytest.raises(InputError, match="not JSON"):
            QubitPattern.from_json("{")


# ----------------------------------------------------------------------------- Clifford rules
@pytest.mark.parametrize("index", range(24))
def test_measurement_after_a_clifford_is_a_plane_measurement(index):
    """``C† O C`` for every Clifford and plane equals the observable of the absorbed plane and angle, exactly."""
    C_ = oracle_clifford(index)
    for plane in PLANES:
        for angle in (0.0, 0.3, -2.1, math.pi / 2):
            new_plane, new_angle = qp._plane_angle(plane, angle, index)
            expected = C_.conj().T @ dense.plane_observable(plane, angle) @ C_
            assert np.allclose(dense.plane_observable(new_plane, new_angle), expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("index", range(24))
def test_paulis_pass_a_clifford(index):
    """``X^s Z^t C = C X^{s'} Z^{t'}`` up to a phase, for the four ``(s, t)``."""
    C_ = oracle_clifford(index)
    for s, t in itertools.product((0, 1), repeat=2):
        s_new, t_new = qp.through(index, frozenset({0}) if s else frozenset(), frozenset({0}) if t else frozenset())
        left = np.linalg.matrix_power(dense.gate("X"), s) @ np.linalg.matrix_power(dense.gate("Z"), t) @ C_
        right = (
            C_
            @ np.linalg.matrix_power(dense.gate("X"), len(s_new))
            @ np.linalg.matrix_power(dense.gate("Z"), len(t_new))
        )
        assert abs(abs(np.trace(right.conj().T @ left)) - 2) < 1e-12


def test_cliffords_that_pass_an_entangler():
    """The eight Cliffords that keep Z are I, X, Y, Z, S, SDG and graphix's 9 and 10; X-like ones leave a Z."""
    assert KEEP_Z == (0, 1, 2, 3, 4, 5, 9, 10)
    flips = {k for k in KEEP_Z if qp._z_flip(k, 0, 0)}
    assert flips == {1, 2, 9, 10}
    for k in KEEP_Z:  # C_0 CZ = CZ C_0 Z_1^flip as matrices, up to a phase
        left = dense.gate("CZ") @ np.kron(oracle_clifford(k), np.eye(2))
        right = np.kron(oracle_clifford(k), dense.gate("Z") if k in flips else np.eye(2)) @ dense.gate("CZ")
        assert abs(abs(np.trace(right.conj().T @ left)) - 4) < 1e-12


# ----------------------------------------------------------------------------- closed forms
def wire(theta: float) -> QubitPattern:
    """``J(θ) = H RZ(−θ)`` on input 0: output on node 1, corrected."""
    return QubitPattern([N(1), E(0, 1), M(0, "XY", theta), X(1, {0})], inputs=[0])


@pytest.mark.parametrize("theta", [0.0, 0.4, -1.3, math.pi])
def test_a_measured_wire_applies_J(theta):
    """Every branch of the wire gives ``H RZ(−θ) ψ`` with probability 1/2 (closed form), from the oracle."""
    psi = dense.gate("RY", theta=0.7) @ np.array([1, 0], dtype=complex)
    expected = dense.gate("H") @ dense.gate("RZ", theta=-theta) @ psi
    for _, p, state in every_branch(wire(theta), {0: psi}):
        assert p == pytest.approx(0.5, abs=1e-12)
        assert same_up_to_phase(state, expected)


@pytest.mark.parametrize("backend", ["statevector", "density_matrix"])
def test_teleportation_on_both_backends_with_every_outcome_policy(backend):
    """The lowered wire, input prepared by an operation, on both backends: fixed branches give exactly
    ``H RZ(−θ) ψ`` (the conditional Pauli restores the phase); the zero branch and sampled runs too."""
    theta = 0.9
    program = qp.to_program(wire(theta), [op("qZero", 0), op("qRY", 0, theta=0.7)])
    psi = StateVector.zero(1).apply(gates.ry(0.7), [0])
    expected = psi.apply(gates.rz(-theta), [0]).apply(gates.H, [0])
    rng = np.random.default_rng(11)
    for policy in ({"m0": 0}, {"m0": 1}, "zero", None):
        result = backends.run(program, backend, rng if policy is None else None, outcomes=policy)
        assert result.backend == backend and result.modes == (1,)
        assert result.outcome("m0").density == pytest.approx(0.5, abs=1e-12)
        state = result.state if backend == "statevector" else None
        if state is not None:
            assert state.isclose(expected)
        else:
            assert np.allclose(result.state.matrix, expected.density_matrix().matrix, rtol=0, atol=1e-12)
    shots = backends.run(program, backend, rng, shots=400)
    ones = int(shots.values("m0").sum())
    assert abs(ones - 200) < 5 * math.sqrt(400 * 0.25)  # 5σ of a fair coin


def test_lowering_one_for_one():
    """N, E, M with domains, X, Z and C become qPlus/qPlanar, qCZ, qX/qZ powers, qMeasure, qClifford; an input
    without a preparing operation starts in |+⟩; empty domains add nothing."""
    p = QubitPattern(
        [
            N(5, "YZ", 0.2),
            E(1, 5),
            M(1, "XZ", 0.3, {}, {}),
            N(7),
            E(5, 7),
            M(5, "XY", 0.1, {1}, {1}),
            X(7, {1, 5}),
            Z(7, {}),
            C(7, 4),
        ],
        [1],
    )
    program = qp.to_program(p)
    assert [m.name for m in program.modes] == ["n1", "n5", "n7"]
    names = [o.name for o in program.ops]
    assert names == ["qPlus", "qPlanar", "qCZ", "qMeasure", "qPlus", "qCZ", "qX", "qZ", "qMeasure", "qX", "qClifford"]
    x = program.ops[-2]
    assert x.params["power"] == ir.ref("m1") + ir.ref("m5")
    assert program.ops[3].label == "m1" and program.ops[3].params["plane"] == "XZ"
    with_input = qp.to_program(p, [op("qZero", 1), op("qH", 1)])
    assert [o.name for o in with_input.ops[:3]] == ["qZero", "qH", "qPlanar"]


@pytest.mark.parametrize(
    "bad",
    [op("qH", 2), op("Squeezed", 0, r=0.1), op("qMeasure", 0)],
)
def test_lowering_refuses_other_input_operations(bad):
    """Input operations must be qubit preparations or gates on input nodes."""
    with pytest.raises(InputError, match="inputs must be qubit preparations or gates on input nodes"):
        qp.to_program(QubitPattern([N(1), E(0, 1)], [0]), [bad])


@pytest.mark.parametrize("seed", range(6))
def test_lowered_random_patterns_match_the_oracle(seed):
    """Random patterns on the state-vector backend, one fixed branch per run: probabilities and states equal the
    pattern oracle's for every branch."""
    rng = np.random.default_rng(seed)
    pattern = random_pattern(rng, 2, 24)
    program = qp.to_program(pattern)
    for bits, p, state in every_branch(pattern):
        policy = {f"m{j}": b for j, b in bits.items()}
        if p < 1e-12:
            continue
        result = backends.run(program, "statevector", outcomes=policy)
        assert math.prod(r.density for r in result.outcomes) == pytest.approx(p, abs=1e-12)
        assert (state is None and result.state is None) or same_up_to_phase(result.state.vector, state)


# ----------------------------------------------------------------------------- determinism
def chain(thetas: tuple[float, ...]) -> QubitPattern:
    """``J(θ_n) … J(θ_1)`` on a line, each gadget corrected at once (``X`` on its output): deterministic by
    construction; the standard form has to find the domains itself."""
    commands: list = []
    for k, theta in enumerate(thetas):
        commands += [N(k + 1), E(k, k + 1), M(k, "XY", theta), X(k + 1, {k})]
    return QubitPattern(commands, [0])


@pytest.mark.parametrize("thetas", [(0.3,), (0.3, -1.1), (0.3, -1.1, 2.0), (0.5, 0.0, 1.0, -0.4)])
def test_chains_are_deterministic_over_every_branch(thetas):
    """Every branch of a chain of J gadgets gives ``J(θ_n) … J(θ_1) ψ`` with probability ``2^-n``, before and
    after standardisation and signal shifting."""
    psi = dense.gate("RX", theta=0.4) @ np.array([1, 0], dtype=complex)
    expected = psi
    for theta in thetas:
        expected = dense.gate("H") @ dense.gate("RZ", theta=-theta) @ expected
    pattern = chain(thetas)
    shifted, _ = pattern.standardize().shift_signals()
    for p_ in (pattern, pattern.standardize(), shifted):
        for _, p, state in every_branch(p_, {0: psi}):
            assert p == pytest.approx(2.0 ** -len(thetas), abs=1e-12)
            assert same_up_to_phase(state, expected)


def test_a_pattern_without_corrections_is_not_deterministic():
    """Without its X correction the wire's two branches differ (by X): the check would catch it."""
    p = QubitPattern([N(1), E(0, 1), M(0, "XY", 0.3)], [0])
    (_, _, a), (_, _, b) = every_branch(p)
    assert not same_up_to_phase(a, b)


# ----------------------------------------------------------------------------- standard form
@pytest.mark.parametrize("seed", range(20))
def test_standardize_keeps_every_branch(seed):
    """Random patterns (Cliffords that keep Z anywhere): the standard form is standard, and every branch has the
    same probability and output state as in the original pattern."""
    pattern = random_pattern(np.random.default_rng(seed), 2, 28, any_clifford=False)
    std = pattern.standardize()
    assert std.is_standard
    assert set(std.measured) == set(pattern.measured)
    assert_same_branches(pattern, std)


@pytest.mark.parametrize("seed", range(10))
def test_standardize_with_any_clifford_after_the_last_entangler(seed):
    """Any Clifford, placed after the last E of its node, is absorbed into the measurement or left on the output."""
    rng = np.random.default_rng(100 + seed)
    pattern = random_pattern(rng, 2, 20, any_clifford=False)
    extra = [C(n, int(rng.integers(24))) for n in pattern.outputs]
    commands = list(pattern.commands)
    for k, c in enumerate(commands):  # a Clifford just before each measurement
        if isinstance(c, M):
            commands.insert(k, C(c.node, int(rng.integers(24))))
            break
    full = QubitPattern([*commands, *extra], pattern.inputs)
    assert_same_branches(full, full.standardize())


def test_standard_form_shape():
    """Corrections on a measured node join its domains; X before an E leaves a Z on the neighbour; C goes last."""
    p = QubitPattern([N(1), N(2), E(0, 1), M(0), X(1, {0}), E(1, 2), M(1, "XY", 0.2), Z(2, {0}), C(2, 6)], [0])
    std = p.standardize()
    assert str(std) == "N1 N2 E0,1 E1,2 M0(XY, 0) M1(XY, 0.2)[s={0}] C2(H)"
    q = QubitPattern([N(1), M(0), N(2), X(1, {0}), E(1, 2), C(2, 4)], [0]).standardize()
    assert str(q) == "N1 N2 E1,2 M0(XY, 0) Z2{0} X1{0} C2(S)"


def test_entanglers_twice_cancel_in_the_standard_form():
    """Two E on the same pair leave no edge."""
    p = QubitPattern([N(1), E(0, 1), E(1, 0), M(0)], [0])
    assert str(p.standardize()) == "N1 M0(XY, 0)"
    assert_same_branches(p, p.standardize())


def test_a_clifford_that_does_not_keep_z_cannot_pass_an_entangler():
    """H before an E has no standard form (graphix raises too)."""
    p = QubitPattern([N(1), C(0, 6), E(0, 1)], [0])
    with pytest.raises(InputError, match=r"command 2 \(E\): the Clifford 'H' before it on node 0 does not keep Z"):
        p.standardize()


# ----------------------------------------------------------------------------- signal shifting
@pytest.mark.parametrize("seed", range(20))
def test_signal_shifting_relabels_the_outcomes(seed):
    """Branch ``m'`` of the shifted pattern is branch ``m_j = m'_j ⊕ parity(signal_j)`` of the original: same
    probability and output state; no measurement keeps the domain that only flips its outcome."""
    pattern = random_pattern(np.random.default_rng(200 + seed), 2, 28)
    shifted, signals = pattern.shift_signals()

    def relabel(bits):
        return {j: (b + sum(bits[k] for k in signals.get(j, ()))) % 2 for j, b in bits.items()}

    assert_same_branches(pattern, shifted, relabel)
    for c in shifted.commands:
        if isinstance(c, M):
            assert not (c.t_domain if c.plane == "XY" else c.s_domain)


def test_signal_shifting_by_plane():
    """XY gives up its t domain, YZ its s domain, XZ its s domain (which also joins t); later domains are expanded
    by the signals of the nodes they hold."""
    p = QubitPattern(
        [
            N(1),
            N(2),
            N(3),
            N(4),
            M(0),
            M(1, "XY", 0.1, {0}, {0}),
            M(2, "YZ", 0.2, {1}, {0}),
            M(3, "XZ", 0.3, {1}, {0}),
            X(4, {1, 2, 3}),
        ],
        [0],
    )
    shifted, signals = p.shift_signals()
    assert signals == {1: frozenset({0}), 2: frozenset({0, 1}), 3: frozenset({0, 1})}  # 1 in a domain expands to {0}
    assert str(shifted) == "N1 N2 N3 N4 M0(XY, 0) M1(XY, 0.1)[s={0}] M2(YZ, 0.2)[t={0}] M3(XZ, 0.3)[t={1}] X4{0,1,2,3}"


# ----------------------------------------------------------------------------- free parameters
def with_free_angles(pattern: QubitPattern, rng: np.random.Generator) -> tuple[QubitPattern, dict[str, float]]:
    """``pattern`` with each angle that is not a Pauli written as ``c a_k + d`` (one in three as ``a_k``), and the
    values of the ``a_k`` that give it back."""
    commands, values = [], {}
    for k, c in enumerate(pattern.commands):
        if isinstance(c, (N, M)) and gates.quarter_turns(c.angle) is None:
            scale, shift = (1.0, 0.0) if rng.random() < 1 / 3 else (float(rng.uniform(0.5, 2)), float(rng.normal()))
            values[f"a{k}"] = (c.angle - shift) / scale
            c = dataclasses.replace(c, angle=scale * ir.Parameter(f"a{k}") + shift)
        commands.append(c)
    return QubitPattern(commands, pattern.inputs), values


def assert_same_commands(a: QubitPattern, b: QubitPattern) -> None:
    """Equal commands, angles within the round-off of a few additions (1e-12)."""
    assert len(a.commands) == len(b.commands) and a.inputs == b.inputs
    for c, d in zip(a.commands, b.commands, strict=True):
        if isinstance(c, (N, M)):
            assert c.angle == pytest.approx(d.angle, rel=0, abs=1e-12)
            c = dataclasses.replace(c, angle=d.angle)
        assert c == d


@pytest.mark.parametrize("seed", range(12))
def test_rewriting_then_binding_is_binding_then_rewriting(seed):
    """Standard form, signal shifting, space minimisation and Pauli removal of a pattern with free angles, bound
    afterwards, give the commands that they give on the numbers (which the oracle checks in the tests above)."""
    rng = np.random.default_rng([84, seed])
    pattern = random_pauli_pattern(rng, int(rng.integers(0, 3)), 7, 2)
    free, values = with_free_angles(pattern, rng)
    assert free.parameters == set(values) and len(values) > 0
    assert_same_commands(free.bind(values), pattern)
    rewritings = {
        "standardize": lambda p: p.standardize(),
        "shift": lambda p: p.standardize().shift_signals()[0],
        "space": lambda p: p.minimize_space(),
        "pauli": lambda p: remove_pauli_measurements(p).pattern,
        "json": lambda p: QubitPattern.from_json(p.to_json()),
    }
    for rewrite in rewritings.values():
        result = rewrite(free)
        assert_same_commands(result.bind({k: values[k] for k in result.parameters}), rewrite(pattern))


def test_free_angles_in_programs_text_and_flows():
    """A pattern with free angles lowers to a program with the same free parameters, prints them, and is the pattern of
    its flow; a free angle is labelled with its plane even at a Pauli value."""
    t = ir.Parameter("t")
    pattern = wire(0.5 * t)
    assert str(pattern).startswith("N1 E0,1 M0(XY, 0.5*t)") and pattern.measurements == {0: ("XY", 0.5 * t)}
    program = qp.to_program(pattern)
    assert program.parameters == {"t"}
    for bit in (0, 1):
        a = backends.run(program.bind(t=1.4), outcomes={"m0": bit}).state
        b = backends.run(qp.to_program(wire(0.7)), outcomes={"m0": bit}).state
        assert np.allclose(a.vector, b.vector, rtol=0, atol=TOL)
    flow = flow_of_pattern(pattern, pauli=True)
    assert flow.labels == {0: "XY"} and flow.to_pattern(pattern.measurements) == pattern
    assert pattern.bind({"t": 2 * t}).measurements[0] == ("XY", t)


def test_binding_is_checked():
    """An unknown name, a value that is not a number and a malformed expression in JSON raise InputError."""
    pattern = wire(ir.Parameter("t") + 1)
    with pytest.raises(InputError, match=r"no free parameter\(s\) \['u'\]; free: \['t'\]"):
        pattern.bind(u=1.0)
    with pytest.raises(InputError, match="t must be a real number"):
        pattern.bind(t="1")
    data = {"schema": qp.SCHEMA, "inputs": [0], "commands": [{"M": {"node": 0, "angle": {"angle": 1}}}]}
    with pytest.raises(InputError, match=r"angle must be a real number, got \{"):
        QubitPattern.from_dict(data)
