"""Qubit operations of the IR and the qubit backends (Q1): ``statevector`` and ``density_matrix``.

Independent references:

* **The dense oracle** (``qassian.reference.qubit_dense``), driven by :func:`oracle_run` below: every
  operation of a program is applied with full ``2^n`` operators written from definitions, measured
  qubits removed by summing amplitudes; the outcomes are the program's (post-selected). Random
  programs of 4 qubits with gates, Cliffords, measurements in the three planes, channels and
  re-preparations: 1e-11 (round-off of some 30 operations on order-1 entries).
* **Closed forms**: one-bit teleportation (``X^m H ψ``, corrected to ``Hψ`` by ``RX(π m)``), outcome
  probabilities ``(1 + r·n)/2`` of a state of Bloch vector ``r`` measured along ``n``, the partial trace
  of a Bell pair.
* **Statistics at 5σ**: 4000 sampled outcomes against the exact probability.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qassian import backends, ir
from qassian.backends.base import most_live_modes
from qassian.errors import InputError, ShapeError
from qassian.ir import op, ref
from qassian.qubit import DensityMatrix, StateVector, clifford, gates
from qassian.reference import qubit_dense as dense

TOL = 1e-11
_ORACLE_GATES = {"qH": "H", "qS": "S", "qSDG": "SDG", "qCZ": "CZ", "qCX": "CX"}
_ORACLE_GATES |= {"qSWAP": "SWAP", "qCCX": "CCX"}


def oracle_kraus(o: ir.Op) -> list[np.ndarray]:
    """Kraus operators of a channel, written from the textbook definitions."""
    p = o.params
    eye, X, Y, Z = (dense.gate(n) for n in "IXYZ")
    if o.name == "qDepolarizing":
        return [math.sqrt(1 - p["p"]) * eye] + [math.sqrt(p["p"] / 3) * m for m in (X, Y, Z)]
    if o.name == "qDephasing":
        return [math.sqrt(1 - p["p"]) * eye, math.sqrt(p["p"]) * Z]
    if o.name == "qAmplitudeDamping":
        g = p["gamma"]
        return [np.array([[1, 0], [0, math.sqrt(1 - g)]]), np.array([[0, math.sqrt(g)], [0, 0]])]
    return list(np.atleast_3d(p["kraus"]).reshape(-1, *np.shape(p["kraus"])[-2:]))


def oracle_gate(o: ir.Op) -> np.ndarray:
    if o.name in ("qX", "qY", "qZ"):  # the Pauli multiplied by itself |power| times (P⁻¹ = P)
        return np.linalg.matrix_power(dense.gate(o.name[1]), abs(int(o.params["power"])))
    if o.name in _ORACLE_GATES:
        return dense.gate(_ORACLE_GATES[o.name])
    if o.name in ("qRX", "qRY", "qRZ", "qRZZ"):
        return dense.gate(o.name[1:], theta=o.params["theta"])
    matrix = np.eye(2, dtype=complex)  # qClifford: the product of its word, with the oracle's letters
    for letter in clifford.WORDS[o.params["index"]]:
        matrix = matrix @ dense.gate(letter)
    return matrix


def oracle_run(program: ir.Program, mixed: bool) -> tuple[np.ndarray | None, list[int], list[float]]:
    """``(state, live qubits, probabilities)`` of ``program`` on the oracle, every outcome given in the program."""
    n = program.num_modes
    psi = dense.zero(n)
    state: np.ndarray | None = np.outer(psi, psi.conj()) if mixed else psi
    live = list(range(n))
    probabilities, values = [], {}
    for o in program.ops:
        o = o.resolve(values) if o.references else o
        q = o.modes[0]
        if o.kind == "prepare":
            if q in live:  # trace the qubit out (it is in a product state in the pure case)
                parts = [dense.measure(state, live.index(q), "XZ", 0.0, b) for b in (0, 1)]
                live.remove(q)
                if not live:
                    state = None
                elif mixed:
                    state = sum(p * r for p, r in parts if r is not None)
                else:
                    state = max(parts, key=lambda pr: pr[0])[1]
            single = {
                "qZero": np.array([1, 0], dtype=complex),
                "qPlus": np.array([1, 1]) / math.sqrt(2),
            }.get(o.name)
            if single is None:
                _, V = np.linalg.eigh(dense.plane_observable(o.params["plane"], o.params["angle"]))
                single = V[:, 1]
            position = sum(x < q for x in live)
            if state is None:
                state = single if not mixed else np.outer(single, single.conj())
            else:
                state = dense.prepare(state, position, single)
            live.insert(position, q)
            continue
        local = [live.index(m) for m in o.modes]
        if o.kind == "gate":
            state = dense.apply(state, oracle_gate(o), local)
        elif o.kind == "channel":
            state = dense.kraus(state, oracle_kraus(o), local)
        else:
            bit = o.params["outcome"]
            p, state = dense.measure(state, local[0], o.params["plane"], o.params["angle"], bit)
            probabilities.append(p)
            if o.label:
                values[ir.Ref(o.label)] = float(bit)
            live.remove(q)
    return state, live, probabilities


def random_program(rng: np.random.Generator, n: int, length: int, mixed: bool) -> ir.Program:
    """Random qubit operations on ``n`` qubits, measurements with the more likely outcome fixed, feed-forward on
    rotation and measurement angles, channels when ``mixed``."""
    ops: list[ir.Op] = [op(str(rng.choice(["qPlus", "qZero"])), q) for q in range(n)]
    live, labels = list(range(n)), []
    singles = ["qX", "qY", "qZ", "qH", "qS", "qSDG", "qRX", "qRY", "qRZ", "qClifford"]
    channels = ["qDepolarizing", "qDephasing", "qAmplitudeDamping", "qKraus"] if mixed else []
    for _ in range(length):
        kind = rng.choice(
            ["one", "two", "three", "channel", "measure", "prepare"], p=[0.35, 0.25, 0.05, 0.1, 0.15, 0.1]
        )
        if kind == "prepare":
            q = int(rng.integers(n))
            if q in live and not mixed:
                continue
            ops.append(op("qPlanar", q, plane=str(rng.choice(ir.PLANES)), angle=float(rng.uniform(-3, 3))))
            live = sorted(set(live) | {q})
        elif kind == "two" and len(live) >= 2:
            a, b = (int(x) for x in rng.choice(live, size=2, replace=False))
            name = str(rng.choice(["qCZ", "qCX", "qSWAP", "qRZZ"]))
            angle = float(rng.uniform(-3, 3)) + (math.pi * ref(labels[-1]) if labels else 0.0)
            ops.append(op(name, (a, b), **({"theta": angle} if name == "qRZZ" else {})))
        elif kind == "three" and len(live) >= 3:
            ops.append(op("qCCX", [int(x) for x in rng.choice(live, size=3, replace=False)]))
        elif kind == "channel" and channels and live:
            q, name = int(rng.choice(live)), str(rng.choice(channels))
            if name == "qKraus":
                ops.append(op(name, q, kraus=[math.sqrt(0.6) * gates.I, math.sqrt(0.4) * gates.ry(1.0)]))
            else:
                ops.append(op(name, q, **{"gamma" if name == "qAmplitudeDamping" else "p": float(rng.uniform())}))
        elif kind == "measure" and len(live) >= 2:
            q, label = int(rng.choice(live)), f"m{len(labels)}"
            angle = float(rng.uniform(-3, 3)) + (0.5 * ref(labels[-1]) if labels else 0.0)
            ops.append(op("qMeasure", q, plane=str(rng.choice(ir.PLANES)), angle=angle, label=label))
            labels.append(label)
            live.remove(q)
        elif live:
            q, name = int(rng.choice(live)), str(rng.choice(singles))
            params = {"theta": float(rng.uniform(-3, 3)) + (math.pi * ref(labels[-1]) if labels else 0.0)}
            params = {"index": int(rng.integers(24))} if name == "qClifford" else params
            if name in ("qX", "qY", "qZ"):  # a correction P^s, or a fixed power
                params = {"power": sum(ref(x) for x in labels[-2:]) if labels else int(rng.integers(-2, 3))}
            ops.append(op(name, q, **(params if name in ("qRX", "qRY", "qRZ", "qClifford", "qX", "qY", "qZ") else {})))
    # fix each measurement, in order, to its more likely outcome, so that every post-selection has probability >= 1/2
    fixed: dict[str, int] = {}
    for k, o in enumerate(ops):
        if o.kind == "measure":
            probe = backends.with_outcomes(ir.Program(n, ops[: k + 1]), {**fixed, o.label: 0})
            fixed[o.label] = 0 if oracle_run(probe, mixed)[2][-1] >= 0.5 else 1
    return backends.with_outcomes(ir.Program(n, ops), fixed)


# ----------------------------------------------------------------------------- the IR
class TestOperations:
    def test_validation(self):
        """Planes, bits, Clifford indices, Pauli powers and Kraus shapes are checked; ``qKraus`` takes its number of
        qubits from its operators; only angles and Pauli powers may depend on outcomes; a program cannot mix qubit and
        mode operations."""
        assert op("qKraus", (0, 1), kraus=[np.eye(4)]).modes == (0, 1)
        assert op("qMeasure", 0).params == {"plane": "XY", "angle": 0.0, "outcome": None}
        cases = [
            (lambda: op("qMeasure", 0, plane="ZZ"), "plane"),
            (lambda: op("qMeasure", 0, outcome=2), "0 or 1"),
            (lambda: op("qClifford", 0, index=24), r"\[0, 23\]"),
            (lambda: op("qKraus", 0, kraus=np.eye(3)), "power of two"),
            (lambda: op("qKraus", 0, kraus=[[math.nan, 0], [0, 1]]), "non-finite"),
            (lambda: op("qClifford", 0, index=ref("m")), "cannot depend"),
            (lambda: ir.Program(2, [op("qH", 0), op("R", 1, theta=0.1)]), "not both"),
            (lambda: op("qDepolarizing", 0, p=1.5), r"\[0.0, 1.0\]"),
            (lambda: op("qX", 0, power="1"), "integer, got str"),
        ]
        for call, match in cases:
            with pytest.raises((InputError, ShapeError), match=match):
                call()
        with pytest.raises(ShapeError, match="2 mode"):
            op("qKraus", 0, kraus=[np.eye(4)])

    def test_json_and_repr(self):
        """A program with a Kraus array, planes and an outcome-dependent angle reads back equal from JSON; the
        representation shows the array's shape."""
        program = ir.Program(
            2,
            [
                op("qPlanar", 0, plane="YZ", angle=0.4),
                op("qKraus", (0, 1), kraus=[math.sqrt(0.5) * np.eye(4), math.sqrt(0.5) * np.kron(gates.X, gates.Y)]),
                op("qMeasure", 0, plane="XZ", angle=0.2, label="a"),
                op("qMeasure", 1, angle=-ref("a") + 0.1, label="b"),
            ],
        )
        assert ir.Program.from_json(program.to_json()) == program
        assert "kraus=<2x4x4>" in repr(program.ops[1])


# ----------------------------------------------------------------------------- against the oracle
@pytest.mark.parametrize("seed", range(12))
def test_random_programs_match_the_oracle(seed):
    """Random 4-qubit programs, pure and mixed: the final state (up to phase for vectors), the qubits left and the
    probability of every post-selected outcome agree with the oracle."""
    rng = np.random.default_rng(900 + seed)
    mixed = seed % 2 == 1
    program = random_program(rng, 4, 30, mixed)
    result = backends.run(program, "density_matrix" if mixed else "statevector")
    state, live, probabilities = oracle_run(program, mixed)
    assert list(result.modes) == live
    assert np.allclose([o.density for o in result.outcomes], probabilities, rtol=0, atol=TOL)
    if state is None:
        assert result.state is None
    elif mixed:
        assert isinstance(result.state, DensityMatrix) and result.state.isclose(DensityMatrix(state), atol=TOL)
    else:
        assert isinstance(result.state, StateVector) and result.state.isclose(StateVector(state), atol=TOL)


def test_the_two_backends_agree_on_pure_programs():
    """A pure program run on both backends: the density matrix is ``|ψ⟩⟨ψ|`` of the state vector."""
    program = random_program(np.random.default_rng(77), 3, 25, mixed=False)
    psi = backends.run(program, "statevector").state
    rho = backends.run(program, "density_matrix").state
    assert isinstance(psi, StateVector) and isinstance(rho, DensityMatrix)
    assert rho.isclose(psi.density_matrix(), atol=TOL)


# ----------------------------------------------------------------------------- closed forms
def test_one_bit_teleportation_with_feed_forward():
    """``ψ ⊗ |+⟩``, ``CZ``, ``X`` measurement of qubit 0 with outcome ``m``: qubit 1 holds ``X^m H ψ``; the correction
    ``RX(π m)`` gives ``Hψ`` up to phase, for both outcomes, each of probability 1/2."""
    theta, phi = 0.7, -1.2
    psi = StateVector.zero(1).apply(gates.ry(theta), [0]).apply(gates.rz(phi), [0])
    expected = psi.apply(gates.H, [0])
    for m in (0, 1):
        program = ir.Program(
            2,
            [
                op("qRY", 0, theta=theta),
                op("qRZ", 0, theta=phi),
                op("qPlus", 1),
                op("qCZ", (0, 1)),
                op("qMeasure", 0, plane="XY", angle=0.0, outcome=m, label="m"),
                op("qRX", 1, theta=math.pi * ref("m")),
            ],
        )
        result = backends.run(program)
        assert result.backend == "statevector" and result.modes == (1,)
        assert abs(result.outcomes[0].density - 0.5) < TOL and result.state.isclose(expected, atol=TOL)


def test_conditional_paulis_correct_exactly():
    """One-bit teleportation corrected by ``qX(power=m)``: ``X^m X^m H ψ = Hψ`` exactly, global phase included; a
    power of 2 is the identity, of −1 the Pauli; a power that is not an integer is refused, also from feed-forward."""
    psi = StateVector.zero(1).apply(gates.ry(0.7), [0])
    for m in (0, 1):
        program = ir.Program(
            2,
            [
                op("qRY", 0, theta=0.7),
                op("qPlus", 1),
                op("qCZ", (0, 1)),
                op("qMeasure", 0, plane="XY", angle=0.0, outcome=m, label="m"),
                op("qX", 1, power=ref("m")),
            ],
        )
        result = backends.run(program)
        assert np.allclose(result.state.vector, psi.apply(gates.H, [0]).vector, rtol=0, atol=TOL)
    twice = backends.run(ir.Program(1, [op("qH", 0), op("qZ", 0, power=2), op("qY", 0, power=-1)])).state
    assert np.allclose(twice.vector, gates.Y @ gates.H @ [1, 0], rtol=0, atol=TOL)
    with pytest.raises(InputError, match="integer"):
        op("qX", 0, power=0.5)
    half = ir.Program(1, [op("qMeasure", 0, plane="XZ", label="a"), op("qPlus", 0), op("qZ", 0, power=0.5 + ref("a"))])
    with pytest.raises(InputError, match="feed-forward"):
        backends.run(half, outcomes={"a": 0})


def test_sampled_outcomes_follow_born_rule():
    """``RY(θ)|0⟩`` (Bloch vector ``(sin θ, 0, cos θ)``) measured along ``n`` of the XZ plane at angle ``α``
    (``n = (sin α, 0, cos α)``): the frequency of 0 over 4000 shots is ``(1 + cos(θ − α))/2`` within 5σ."""
    theta, alpha, shots = 1.1, 0.3, 4000
    program = ir.Program(1, [op("qRY", 0, theta=theta), op("qMeasure", 0, plane="XZ", angle=alpha, label="m")])
    runs = backends.run(program, rng=np.random.default_rng(2024), shots=shots)
    p0 = (1 + math.cos(theta - alpha)) / 2
    frequency = float(np.mean(runs.values("m") == 0))
    assert abs(frequency - p0) < 5 * math.sqrt(p0 * (1 - p0) / shots)
    expected = np.where(runs.values("m") == 0, p0, 1 - p0)
    assert np.allclose(runs.densities("m"), expected, rtol=0, atol=TOL)


def test_preparing_a_qubit_again():
    """The density matrix traces a qubit of a Bell pair out (the other is left in ``I/2``) before preparing it again;
    the state vector refuses an entangled qubit and accepts one in a product state."""
    bell = [op("qPlus", 0), op("qCX", (0, 1))]
    result = backends.run(ir.Program(2, [*bell, op("qZero", 0)]), "density_matrix")
    expected = np.kron([[1, 0], [0, 0]], np.eye(2) / 2)
    assert np.allclose(result.state.matrix, expected, rtol=0, atol=TOL)
    with pytest.raises(InputError, match="entangled"):
        backends.run(ir.Program(2, [*bell, op("qZero", 0)]), "statevector")
    product = backends.run(ir.Program(2, [op("qPlus", 0), op("qH", 1), op("qZero", 1)]), "statevector")
    assert product.state.isclose(StateVector(np.kron(gates.plane_state("XY", 0.0), [1, 0])))
    single = backends.run(ir.Program(1, [op("qH", 0), op("qZero", 0)]), "statevector")
    assert single.state.isclose(StateVector.zero(1))


def test_preparing_a_qubit_in_a_basis_state_and_measuring_the_last_one():
    """A qubit in ``|1⟩`` (or ``|0⟩``) next to others is removed exactly when prepared again, on both backends (one of
    its projections has probability 0); the density matrix measures its last qubit like the state vector."""
    ops = [op("qX", 0), op("qH", 1), op("qPlus", 0)]
    expected = StateVector(np.kron(gates.plane_state("XY", 0.0), gates.plane_state("XY", 0.0)))
    assert backends.run(ir.Program(2, ops), "statevector").state.isclose(expected)
    assert backends.run(ir.Program(2, ops), "density_matrix").state.isclose(expected.density_matrix(), atol=TOL)
    last = [op("qRY", 0, theta=1.1), op("qMeasure", 0, plane="XZ", angle=0.0, outcome=1)]
    for name in ("statevector", "density_matrix"):
        result = backends.run(ir.Program(1, last), name)
        assert result.state is None and abs(result.outcomes[0].density - math.sin(0.55) ** 2) < TOL
        again = backends.run(ir.Program(1, [*last, op("qPlus", 0)]), name).state  # a new qubit after the last one
        assert np.allclose(again.expectation(gates.X, [0]), 1.0, rtol=0, atol=TOL)


# ----------------------------------------------------------------------------- selection and errors
def test_selection_and_errors():
    """The registry picks the state vector without channels and the density matrix with them; CV backends refuse
    qubit operations; size limits, an impossible post-selection, a sampled outcome without a generator and a
    Kraus set that is not trace preserving raise InputError; measuring every qubit leaves no state."""
    pure = ir.Program(2, [op("qH", 0), op("qCZ", (0, 1))])
    assert backends.select_backend(pure).name == "statevector"
    assert backends.select_backend(pure >> op("qDephasing", 0, p=0.1)).name == "density_matrix"
    with pytest.raises(InputError, match="gaussian"):
        backends.run(pure, "gaussian")
    with pytest.raises(InputError, match="at most 20"):
        backends.run(ir.Program(21, [op("qH", 0)]), "statevector")
    with pytest.raises(InputError, match="at most 10"):
        backends.run(ir.Program(11, [op("qH", 0)]), "density_matrix")
    with pytest.raises(InputError, match="probability 0"):
        backends.run(ir.Program(1, [op("qMeasure", 0, plane="XZ", outcome=1)]))
    with pytest.raises(InputError, match="rng"):
        backends.run(ir.Program(1, [op("qMeasure", 0)]))
    with pytest.raises(InputError, match="trace preserving"):
        backends.run(ir.Program(1, [op("qKraus", 0, kraus=[0.5 * np.eye(2)])]))
    done = backends.run(ir.Program(1, [op("qMeasure", 0, plane="XZ", label="m")]), rng=np.random.default_rng(1))
    assert done.state is None and done.modes == () and done.outcome("m").value == 0
    zero_branch = backends.run(ir.Program(2, [op("qPlus", 0), op("qMeasure", 0, label="a")]), outcomes="zero")
    assert zero_branch.outcome("a").postselected and abs(zero_branch.outcome("a").density - 1) < TOL


# ----------------------------------------------------------------------------- memory
def chain(n: int, outcomes: dict[int, int]) -> ir.Program:
    """A cluster chain measured in X node by node, each node prepared just before it is needed."""
    ops = [op("qPlus", 0)]
    for k in range(n - 1):
        ops += [op("qPlus", k + 1), op("qCZ", (k, k + 1)), op("qMeasure", k, outcome=outcomes.get(k, 0))]
    return ir.Program(n, ops)


def test_qubits_join_when_first_used():
    """A chain of 60 qubits with two held at once runs. Each X measurement with outcome m applies X^m H to the
    wire, so 59 of them with outcomes 0 give H|+⟩ = |0⟩, and one outcome 1 in the last gives X|0⟩ = |1⟩."""
    assert most_live_modes(chain(60, {})) == 2
    assert backends.run(chain(60, {}), "statevector").state.isclose(StateVector([1, 0]), atol=TOL)
    assert backends.run(chain(60, {58: 1}), "statevector").state.isclose(StateVector([0, 1]), atol=TOL)
    noisy = chain(60, {}) >> op("qDephasing", 59, p=0.2)
    assert np.allclose(backends.run(noisy).state.matrix, np.diag([1.0, 0.0]), rtol=0, atol=TOL)


def test_most_live_modes():
    """A mode counts from its first use to its measurement, again after a new preparation, and at the end when
    nothing used it."""
    assert most_live_modes(ir.Program(3)) == 3
    assert most_live_modes(ir.Program(3, [op("qMeasure", 0), op("qCZ", (1, 2))])) == 2
    assert most_live_modes(ir.Program(2, [op("qMeasure", 0), op("qPlus", 0)])) == 2
    unused = backends.run(ir.Program(3, [op("qX", 1)]), "statevector")
    assert unused.modes == (0, 1, 2)
    assert unused.state.isclose(StateVector(np.eye(8)[0b010]), atol=TOL)
