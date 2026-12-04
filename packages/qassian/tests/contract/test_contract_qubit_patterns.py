"""Contract: Q2 qubit patterns against graphix 0.4.1 (Apache-2.0, extra ``compare``).

Convention map (CONVENTIONS.md, "Qubit patterns"; the Q1 map of ``test_contract_qubit.py`` holds):

* commands: qassian's ``N(node, plane, angle)`` is graphix's ``N(node, PlanarState(plane, angle/π))``
  (``N(node)`` is ``|+⟩`` in both); ``E(i, j)`` is ``E((i, j))``; ``M(node, plane, angle, s, t)`` is
  ``M(node, Measurement.<plane>(angle/π), s, t)``; ``X``, ``Z`` with a domain are the same; ``C(node, k)``
  is ``C(node, Clifford(k))``;
* inputs start in ``|+⟩`` in both;
* outputs: qassian lists them in increasing node order; the graphix pattern is given that order;
* outcomes: graphix's branch selector takes ``{node: bit}``, qassian's outcome policy ``{"m<node>": bit}``;
* standard form: the same commands, compared as sets, without graphix's no-ops (a correction with an
  empty domain, the identity Clifford), which qassian leaves out (graphix keeps edges in a set and corrections in
  dictionaries); measurement angles compared through their observables, since graphix reduces them
  to ``[0, 2)`` in units of ``π``.

Tolerances: 1e-12 for observables; 1e-10 for output states after up to 30 commands (round-off of a
few hundred products of order-1 numbers).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from qubit_pattern_cases import random_pattern

from qassian import backends
from qassian.errors import InputError
from qassian.mbqc import qubit_patterns as qp
from qassian.mbqc.qubit_patterns import C, E, M, N, QubitPattern, X, Z
from qassian.qubit import StateVector
from qassian.reference import qubit_dense as dense

pytestmark = pytest.mark.graphix


def to_graphix(pattern: QubitPattern):
    """The same pattern written with graphix's commands, outputs in increasing order."""
    from graphix import Clifford, Pattern, command
    from graphix.fundamentals import Plane
    from graphix.measurements import Measurement
    from graphix.states import PlanarState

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


def measurement_of(m) -> tuple[str, float]:
    """Plane name and angle in radians of a graphix measurement command."""
    bloch = m.measurement.to_bloch()
    return bloch.plane.name, float(bloch.angle) * math.pi


def command_key(c) -> tuple:
    """A graphix command as comparable data: kind, nodes, measurement and domains (sets, not their printing)."""
    fields = [c.kind.name, getattr(c, "node", None), getattr(c, "nodes", None)]
    if hasattr(c, "measurement"):
        fields += [measurement_of(c), frozenset(c.s_domain), frozenset(c.t_domain)]
    if hasattr(c, "domain"):
        fields.append(frozenset(c.domain))
    return tuple(fields)


def standard_parts(pattern) -> dict[str, object]:
    """The commands of a standard pattern (qassian's or graphix's) as comparable sets."""
    from graphix.command import CommandKind

    if isinstance(pattern, QubitPattern):
        return {
            "N": {(c.node, c.plane, round(c.angle, 12)) for c in pattern.commands if isinstance(c, N)},
            "E": {frozenset((c.i, c.j)) for c in pattern.commands if isinstance(c, E)},
            "M": {c.node: (c.plane, c.angle, c.s_domain, c.t_domain) for c in pattern.commands if isinstance(c, M)},
            "X": {c.node: c.domain for c in pattern.commands if isinstance(c, X)},
            "Z": {c.node: c.domain for c in pattern.commands if isinstance(c, Z)},
            "C": {c.node: c.index for c in pattern.commands if isinstance(c, C)},
        }
    parts: dict[str, dict] = {"M": {}, "X": {}, "Z": {}, "C": {}}
    n, e = set(), set()
    for c in pattern:
        if c.kind == CommandKind.N:
            n.add((c.node, c.state.plane.name, round(float(c.state.angle) * math.pi, 12)))
        elif c.kind == CommandKind.E:
            e.add(frozenset(c.nodes))
        elif c.kind == CommandKind.M:
            plane, angle = measurement_of(c)
            parts["M"][c.node] = (plane, angle, frozenset(c.s_domain), frozenset(c.t_domain))
        elif c.kind in (CommandKind.X, CommandKind.Z) and c.domain:
            parts[c.kind.name][c.node] = frozenset(c.domain)
        elif c.kind == CommandKind.C and c.clifford.value != 0:
            parts["C"][c.node] = c.clifford.value
    return {"N": n, "E": e, **parts}


def assert_same_standard_form(ours: QubitPattern, theirs) -> None:
    a, b = standard_parts(ours), standard_parts(theirs)
    for key in ("N", "E", "X", "Z", "C"):
        assert a[key] == b[key], key
    assert a["M"].keys() == b["M"].keys()
    for node, (plane, angle, s, t) in a["M"].items():
        plane_b, angle_b, s_b, t_b = b["M"][node]
        assert (plane, s, t) == (plane_b, s_b, t_b), node
        observable = dense.plane_observable(plane, angle)
        assert np.allclose(observable, dense.plane_observable(plane_b, angle_b), rtol=0, atol=1e-12), node


@pytest.mark.parametrize("seed", range(12))
def test_standard_form_matches_graphix(seed):
    """Random patterns (Cliffords that keep Z before edges): qassian's standard form has graphix's preparations,
    edges, measurement planes and domains, observables and output corrections."""
    from graphix.optimization import standardize

    pattern = random_pattern(np.random.default_rng(3000 + seed), 2, 28, any_clifford=False)
    theirs = standardize(to_graphix(pattern))
    assert theirs.is_standard()
    assert_same_standard_form(pattern.standardize(), theirs)


@pytest.mark.parametrize("seed", range(12))
def test_signal_shifting_matches_graphix(seed):
    """graphix's ``shift_signals`` gives the same signals, and the same commands with the same domains."""
    pattern = random_pattern(np.random.default_rng(3100 + seed), 2, 28)
    ours, signals = pattern.shift_signals()
    theirs = to_graphix(pattern)
    their_signals = theirs.shift_signals()
    assert {j: frozenset(d) for j, d in their_signals.items() if d} == signals
    assert [command_key(c) for c in theirs] == [command_key(c) for c in to_graphix(ours)]


def test_a_clifford_that_does_not_keep_z_before_an_entangler_is_refused_by_both():
    """H before an E: graphix raises NotImplementedError, qassian InputError."""
    from graphix.optimization import standardize

    pattern = QubitPattern([N(1), C(0, 6), E(0, 1)], [0])
    with pytest.raises(NotImplementedError):
        standardize(to_graphix(pattern))
    with pytest.raises(InputError, match="does not keep Z"):
        pattern.standardize()


@pytest.mark.parametrize("seed", range(8))
def test_output_states_match_graphix_on_fixed_branches(seed):
    """For four branches of random patterns, qassian's state-vector backend and graphix's simulator (no
    optimisation, fixed branch) give the same output state up to a global phase."""
    from graphix.branch_selector import FixedBranchSelector

    rng = np.random.default_rng(3200 + seed)
    pattern = random_pattern(rng, 2, 26)
    program = qp.to_program(pattern)
    for _ in range(4):
        bits = {j: int(rng.integers(2)) for j in pattern.measured}
        try:
            ours = backends.run(program, "statevector", outcomes={f"m{j}": b for j, b in bits.items()})
        except InputError as err:  # an impossible branch: graphix would divide by zero
            assert "probability 0" in str(err)
            continue
        theirs = to_graphix(pattern).simulate(
            "statevector", optimized=False, branch_selector=FixedBranchSelector(results=bits)
        )
        if ours.state is None:
            assert not pattern.outputs
            continue
        assert isinstance(ours.state, StateVector)
        assert ours.state.isclose(StateVector(np.asarray(theirs.flatten())), atol=1e-10)
