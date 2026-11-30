"""qassian.mbqc (S17): logical circuits, the four-step single-mode gadget and transpilation to patterns.

Independent references:

* **Fock oracle**: a circuit lowered gate by gate runs on the dense Fock backend, whose gates are the
  exponentials of their Hamiltonians in a truncated Fock space, sharing no code with
  ``core.conventions``; its first and second moments must be ``Circuit.gaussian_map`` applied to the
  input. Cutoff 30 with squeezing up to 0.4 and amplitudes below 0.6: the measured truncation error
  of the moments is below 1e-9, so 1e-8.
* **Matrix identities**: the four-step decomposition, and the reductions of CX and BS to CZ and
  single-mode gates, multiply back to the matrices of ``core.conventions`` (round-off: 1e-12).
* **Ideal limit of the transpiled pattern**: its exact Gaussian map (``pattern_map``, checked in
  ``test_maps.py`` against the deferred-measurement program and the Fock oracle) has ``X`` and ``d``
  equal to the circuit's map at every ``r``, and noise ``Y`` that falls by ``e²`` per unit of ``r``.
  The pattern also runs on the Gaussian backend with sampled outcomes, and its output moments approach
  the circuit's.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qassian import backends, ir
from qassian.core import conventions as cv
from qassian.errors import InputError
from qassian.gaussian import symplectic as sy
from qassian.mbqc import Circuit, gadgets, pattern_map, to_program, transpile
from qassian.mbqc.transpilation import _two_mode_cz

TOL = 1e-12


def mixed_circuit() -> Circuit:
    """Every gate of the set at least once, on three modes, with a beam splitter beyond ``π/2``."""
    return Circuit(
        3,
        [
            ir.op("S", 0, r=0.4, phi=0.3), ir.op("BS", (0, 1), theta=0.7, phi=0.2), ir.op("D", 1, alpha=0.3 - 0.2j),
            ir.op("CX", (1, 2), g=0.5), ir.op("P", 2, s=0.3), ir.op("F", 0), ir.op("CZ", (0, 1), g=-0.8),
            ir.op("R", 1, theta=1.1), ir.op("BS", (2, 0), theta=2.5, phi=-0.4), ir.op("X", 0, s=0.2),
            ir.op("Z", 2, t=-0.4),
        ],
    )  # fmt: skip


# ----------------------------------------------------------------------------- circuits
def test_circuit_map_against_the_fock_oracle():
    """Two modes, every kind of gate, small parameters: the Fock backend's moments equal the circuit's map applied to
    a squeezed and a coherent input (1e-8, truncation at cutoff 30)."""
    c = Circuit(
        2,
        [
            ir.op("S", 0, r=0.3, phi=0.4), ir.op("BS", (0, 1), theta=0.5, phi=0.3), ir.op("CZ", (0, 1), g=0.2),
            ir.op("CX", (1, 0), g=-0.15), ir.op("P", 1, s=0.2), ir.op("F", 0), ir.op("R", 1, theta=0.6),
            ir.op("D", 0, alpha=0.1 + 0.05j), ir.op("X", 1, s=0.1), ir.op("Z", 0, t=-0.1),
        ],
    )  # fmt: skip
    inputs = [ir.op("Squeezed", 0, r=0.2, phi=0.5), ir.op("Coherent", 1, alpha=0.3 - 0.2j)]
    fock = backends.run(c.to_program(inputs), "fock", cutoff=30).state
    mean, cov = fock.moments()
    start = backends.run(ir.Program(["a", "b"], inputs)).state
    S, d = c.gaussian_map()
    assert np.allclose(mean, S @ start.mean + d, rtol=0, atol=1e-8)
    assert np.allclose(cov, S @ start.cov @ S.T, rtol=0, atol=1e-8)


def test_circuit_lowering_is_one_operation_per_gate():
    """``to_program`` names the modes ``c0, c1, …``, puts the inputs first and the gates one for one, unchanged."""
    c = mixed_circuit()
    inputs = [ir.op("Squeezed", 1, r=0.2)]
    p = c.to_program(inputs)
    assert [m.name for m in p.modes] == ["c0", "c1", "c2"]
    assert list(p.ops) == [*inputs, *c.gates]
    assert len(c) == 11 and list(c) == list(c.gates) and (c >> ir.op("F", 2)).gates[-1] == ir.op("F", 2)
    assert c == mixed_circuit() and c != Circuit(3) and c != "circuit" and repr(c) == "Circuit(modes=3, gates=11)"


def test_circuit_rejects_what_is_not_a_logical_gate():
    """A non-gate, a gate outside the set, a mode out of range, an outcome-dependent or free parameter, and an input
    that measures raise InputError naming the problem."""
    cases = [
        (lambda: Circuit(1, [ir.op("Homodyne", 0)]), "among"),
        (lambda: Circuit(2, [ir.op("S2", (0, 1), r=0.1)]), "among"),
        (lambda: Circuit(1, ["F"]), "among"),
        (lambda: Circuit(1, [ir.op("BS", (0, 1), theta=0.1)]), "the circuit has 1"),
        (lambda: Circuit(1, [ir.op("X", 0, s=ir.ref("m"))]), "outcome-dependent"),
        (lambda: Circuit(1, [ir.op("R", 0, theta=ir.Parameter("t"))]), "free"),
        (lambda: Circuit(1).to_program([ir.op("Homodyne", 0)]), "preparations or gates"),
        (lambda: Circuit(0), "num_modes"),
    ]
    for call, match in cases:
        with pytest.raises(InputError, match=match):
            call()


# ----------------------------------------------------------------------------- the four-step gadget
@pytest.mark.parametrize("seed", range(10))
def test_shear_steps_multiply_back(seed):
    """``F P(s₄) F P(s₃) F P(s₂) F P(s₁)`` is the matrix asked for, random or with a zero lower-left entry."""
    rng = np.random.default_rng(seed)
    S = sy.random_symplectic(rng, 1, 1.0) if seed % 2 else np.array([[2.0, rng.normal()], [0.0, 0.5]])
    T = np.eye(2)
    for s in gadgets.shear_steps(S):
        T = cv.fourier() @ cv.shear(s) @ T
    assert np.allclose(T, S, rtol=0, atol=TOL)


def test_shear_steps_of_simple_gates():
    """The identity is one ``L(1)`` step and three that undo it; ``F`` itself needs the ``c ≠ 0`` branch only."""
    assert gadgets.shear_steps(np.eye(2)) == (1.0, 0.0, -1.0, 0.0)
    assert gadgets.shear_steps(cv.fourier())[0] == 0.0
    with pytest.raises(InputError, match="determinant 1"):
        gadgets.shear_steps([[1.0, 0.0], [0.0, 2.0]])


@pytest.mark.parametrize("seed", range(10))
def test_weighted_steps_multiply_back(seed):
    """``… D(w₂) F P(s₂) D(w₁) F P(s₁)`` is the matrix asked for: random matrices (two or three steps), matrices
    with ``d = 0`` (one step) and with ``|d| < |c|`` (a leading ``F`` step)."""
    rng = np.random.default_rng(20 + seed)
    S = [sy.random_symplectic(rng, 1, 1.0), cv.fourier() @ cv.squeezing(rng.normal()), cv.rotation(1.2)][seed % 3]
    steps = gadgets.weighted_steps(S)
    T = np.eye(2)
    for w, s in steps:
        T = np.diag([1 / w, w]) @ cv.fourier() @ cv.shear(s) @ T
    assert np.allclose(T, S, rtol=0, atol=TOL)
    (_, _), (c, d) = S
    assert len(steps) == (1 if d == 0 else 2 if abs(d) >= abs(c) else 3)


def test_weighted_steps_of_simple_gates():
    """``F`` is one step of weight 1; ``F⁻¹`` one of weight −1; the identity two steps of weight 1 and −1; a rotation by
    1.2 (``|d| < |c|``) three."""
    assert gadgets.weighted_steps(cv.fourier()) == ((1.0, 0.0),)
    assert gadgets.weighted_steps(cv.fourier().T) == ((-1.0, 0.0),)
    assert gadgets.weighted_steps(np.eye(2)) == ((1.0, 0.0), (-1.0, 0.0))
    assert len(gadgets.weighted_steps(cv.rotation(1.2))) == 3
    with pytest.raises(InputError, match="determinant 1"):
        gadgets.weighted_steps([[2.0, 0.0], [0.0, 2.0]])


@pytest.mark.parametrize("unit_weights", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_single_mode_gadget_tends_to_its_gate(seed, unit_weights):
    """The gadget's exact map, weighted or with unit weights, has ``X = S`` and ``d`` the shift at any ``r``; its noise
    falls by ``e²`` per unit of ``r`` (ratio within 1 %)."""
    rng = np.random.default_rng(10 + seed)
    S, d = sy.random_symplectic(rng, 1, 0.8), rng.normal(size=2)
    maps = [pattern_map(gadgets.single_mode(r, S, d, unit_weights)) for r in (3.0, 4.0)]
    for m in maps:
        assert np.allclose(m.X, S, rtol=0, atol=TOL) and np.allclose(m.d, d, rtol=0, atol=TOL)
    assert np.abs(maps[0].Y).max() / np.abs(maps[1].Y).max() == pytest.approx(math.e**2, rel=0.01)


# ----------------------------------------------------------------------------- transpilation
def test_cx_and_bs_reductions_are_exact():
    """The CZ and single-mode gates a CX or a beam splitter is reduced to multiply to its matrix, for angles on both
    sides of ``π/2``."""
    gates = [ir.op("CX", (0, 1), g=0.7), ir.op("CX", (1, 0), g=-1.3)]
    gates += [ir.op("BS", (0, 1), theta=t, phi=p) for t, p in ((0.6, 0.0), (1.2, 0.5), (2.9, -0.7), (-2.0, 1.0))]
    for g in gates:
        parts = _two_mode_cz(g)
        assert all(h.name == "CZ" or len(h.modes) == 1 for h in parts)
        assert np.allclose(Circuit(2, parts).gaussian_map()[0], Circuit(2, [g]).gaussian_map()[0], rtol=0, atol=TOL)


def output_map(circuit: Circuit, r: float, unit_weights: bool = False):
    """``(X, d, Y)`` of the transpiled pattern, its outputs put in the order of the circuit's modes."""
    t = transpile(circuit, r, unit_weights)
    m = pattern_map(t.pattern)
    order = [m.outputs.index(n) for n in t.outputs]
    rows = order + [len(order) + k for k in order]
    return m.X[rows], m.d[rows], m.Y[np.ix_(rows, rows)]


@pytest.mark.parametrize("unit_weights", [False, True])
def test_transpiled_circuit_has_the_circuits_map(unit_weights):
    """Every gate of the set on three modes, weighted or unit-weight steps: the pattern's ``X`` and ``d`` are the
    circuit's at ``r = 2, 3, 4``, and its noise falls by ``e²`` per unit of ``r`` (within 1 %)."""
    c = mixed_circuit()
    S, d = c.gaussian_map()
    noise = []
    for r in (2.0, 3.0, 4.0):
        X, dd, Y = output_map(c, r, unit_weights)
        assert np.allclose(X, S, rtol=0, atol=1e-11) and np.allclose(dd, d, rtol=0, atol=1e-11)
        noise.append(np.abs(Y).max())
    assert noise[1] / noise[2] == pytest.approx(math.e**2, rel=0.01)


def test_transpiled_circuit_on_the_backend_with_sampled_outcomes():
    """Run once with sampled outcomes at ``r = 10``: the output has the circuit's moments to 1e-3. For one outcome the
    mean is off by about ``m e^{−2r}``, and a sampled outcome is of the order of the ancilla's anti-squeezed
    quadrature, ``e^{r}``: the error of one shot falls as ``e^{−r}`` (5e-5 at ``r = 10``, times the gains of the
    corrections), not ``e^{−2r}``."""
    c = Circuit(2, [ir.op("S", 0, r=0.3), ir.op("BS", (0, 1), theta=0.4), ir.op("D", 1, alpha=0.2j)])
    t = transpile(c, 10.0)
    inputs = [ir.op("Coherent", 0, alpha=0.4), ir.op("Squeezed", 1, r=0.2, phi=1.0)]
    out = backends.run(to_program(t.pattern, inputs), rng=np.random.default_rng(3)).state
    order = [t.pattern.outputs.index(n) for n in t.outputs]
    rows = order + [2 + k for k in order]
    ref = backends.run(c.to_program(inputs)).state
    assert np.allclose(out.mean[rows], ref.mean, rtol=0, atol=1e-3)
    assert np.allclose(out.cov[np.ix_(rows, rows)], ref.cov, rtol=0, atol=1e-3)


def test_transpilation_of_simple_circuits():
    """A CZ alone is one edge and no ancilla; an empty circuit is its inputs; consecutive single-mode gates are fused
    into one block (two weighted steps here, four with unit weights); a displacement alone is a pair of constant
    shifts."""
    cz = transpile(Circuit(2, [ir.op("CZ", (0, 1), g=0.5)]), 1.0)
    assert str(cz.pattern) == "E0,1(w=0.5)" and cz.outputs == (0, 1)
    assert transpile(Circuit(2), 1.0).pattern.nodes == (0, 1)
    block = Circuit(1, [ir.op("S", 0, r=0.2), ir.op("R", 0, theta=0.3), ir.op("P", 0, s=0.1)])
    assert transpile(block, 1.0).outputs == (2,) and len(transpile(block, 1.0).pattern.nodes) == 3
    assert transpile(block, 1.0, unit_weights=True).outputs == (4,)
    shift = transpile(Circuit(1, [ir.op("D", 0, alpha=0.5 + 0.25j)]), 1.0).pattern
    assert [type(c).__name__ for c in shift.commands] == ["X", "Z"]
