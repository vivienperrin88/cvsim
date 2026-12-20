"""Measurement patterns for qubits: commands, validation, standard form, signal shifting, lowering (roadmap Q2).

A qubit pattern is a list of commands in time order on numbered nodes, some of them inputs. The
commands are those of the measurement calculus (Danos, Kashefi and Panangaden, "The measurement
calculus", J. ACM 54, 8 (2007), arXiv:0704.1263) with graphix 0.4.1's parameters, in qassian's
conventions (CONVENTIONS.md, "Qubits" and "Qubit patterns"):

* ``N(node, plane, angle)``: prepare ``node`` in the ``+1`` eigenstate of ``cos α A + sin α B``
  (:func:`qassian.qubit.gates.plane_state`); the default ``XY``, ``0`` is ``|+⟩``;
* ``E(i, j)``: the controlled-Z on ``i`` and ``j``;
* ``M(node, plane, angle, s_domain, t_domain)``: apply ``X^s`` and ``Z^t`` to ``node``, where ``s`` and
  ``t`` are the parities of the outcomes of the nodes in the domains, then measure ``cos α A + sin α B``;
  the outcome (0 for ``+1``) is named :func:`~qassian.mbqc.patterns.outcome`\\ ``(node)``;
* ``X(node, domain)``, ``Z(node, domain)``: the Pauli raised to the parity of the outcomes of
  ``domain`` (nothing when the domain is empty);
* ``C(node, index)``: the single-qubit Clifford ``CLIFFORDS[index]`` (:mod:`qassian.qubit.clifford`,
  graphix's order).

Angles are in radians (graphix: units of π). An angle may hold free parameters (:class:`~qassian.ir.Affine`):
every rewriting below only changes its sign and adds multiples of ``π/2``, so a pattern is rewritten once
and bound afterwards (:meth:`QubitPattern.bind`) for each value of its parameters. Input nodes start in
``|+⟩`` unless other operations prepare them (:func:`to_program`).

**Standard form**: all ``N``, then all ``E``, then all ``M``, then the corrections left on outputs:
``Z``, ``X``, then ``C``. The rules, written as operators (the rightmost acts first), hold up to a
global phase, which no measurement sees:

* ``E_ij X_i^s = X_i^s Z_j^s E_ij`` and ``E_ij Z_i^t = Z_i^t E_ij``: conjugating
  ``CZ = (I + Z_i + Z_j − Z_i Z_j)/2`` by ``X_i`` flips ``Z_i`` and gives ``Z_j CZ``;
* ``E_ij C_i = C_i Z_j^c E_ij`` when ``C Z C† = (−1)^c Z`` (the eight Cliffords of
  :data:`~qassian.qubit.clifford.PAULI_IMAGE` that keep ``Z`` up to its sign; any other ``C`` before
  an ``E`` leaves a two-qubit Clifford, and the pattern has no standard form);
* ``X^s Z^t C = C X^{s'} Z^{t'}`` with ``C† X C`` and ``C† Z C`` read off the inverse's Pauli image:
  a correction after a Clifford moves before it;
* ``M_O X^s Z^t C = M_{C†OC} X^{s'} Z^{t'}``: a measurement of ``O`` after ``C`` measures ``C†OC``,
  which is again a plane observable, with the same outcome; the Paulis join the domains.

**Signal shifting** (Danos, Kashefi and Panangaden 2007, section 5; the rules as graphix's
``shift_signals``, re-derived here): a Pauli before a measurement that only flips its observable
only flips its outcome. In the ``XY`` plane ``Z`` flips ``cos α X + sin α Y``; in ``YZ`` ``X`` flips
``cos α Z + sin α Y``; in ``XZ`` ``X^s Z^t`` measures at ``(−1)^{s+t} α + sπ``, so the flip is ``X^s``
once ``Z`` takes the ``s`` domain too. That domain is removed from the measurement and its parity
added to every later use of the node's outcome.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ..core import _checks
from ..errors import InputError
from ..ir import Free, Op, Poly, Program, free_from_json, op
from ..qubit import clifford
from ..qubit.gates import PLANES
from .graphs import Graph
from .lowering import mode_name
from .open_graphs import OpenGraph
from .patterns import check_commands, greedy_order, most_alive, outcome, read_json, read_pattern, split_command

__all__ = ["SCHEMA", "C", "E", "M", "N", "QubitPattern", "X", "Z", "to_program"]

#: Schema name of the JSON form of a qubit pattern.
SCHEMA = "qassian.qubit-pattern/1"

Domain = frozenset[int]


def _node(value: object) -> int:
    return _checks.integer("node", value, 0)


def _plane(value: object) -> str:
    if value not in PLANES:
        raise InputError(f"plane must be one of {list(PLANES)}, got {value!r}")
    return str(value)


def _domain(name: str, nodes: Iterable[int]) -> Domain:
    if isinstance(nodes, (str, bytes)) or not isinstance(nodes, Iterable):
        raise InputError(f"{name} must be a collection of nodes, got {nodes!r}")
    return frozenset(_checks.integer(name, n, 0) for n in nodes)


#: An angle: a number in radians, or an expression of free parameters.
Angle = float | Free


def _angle(value: object) -> Angle:
    return value if isinstance(value, Free) else _checks.finite("angle", value)


@dataclass(frozen=True)
class N:
    """Prepare ``node`` in the ``+1`` eigenstate of the plane observable (default ``|+⟩``)."""

    node: int
    plane: str = "XY"
    angle: Angle = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "node", _node(self.node))
        object.__setattr__(self, "plane", _plane(self.plane))
        object.__setattr__(self, "angle", _angle(self.angle))


@dataclass(frozen=True)
class E:
    """Controlled-Z on nodes ``i`` and ``j``."""

    i: int
    j: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "i", _node(self.i))
        object.__setattr__(self, "j", _node(self.j))
        if self.i == self.j:
            raise InputError(f"E needs two different nodes, got {self.i} twice")


@dataclass(frozen=True)
class M:
    """Apply ``X^s Z^t`` (parities of the domains' outcomes) to ``node``, then measure ``cos α A + sin α B``."""

    node: int
    plane: str = "XY"
    angle: Angle = 0.0
    s_domain: Domain = frozenset()
    t_domain: Domain = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "node", _node(self.node))
        object.__setattr__(self, "plane", _plane(self.plane))
        object.__setattr__(self, "angle", _angle(self.angle))
        object.__setattr__(self, "s_domain", _domain("s_domain", self.s_domain))
        object.__setattr__(self, "t_domain", _domain("t_domain", self.t_domain))


@dataclass(frozen=True)
class X:
    """``X`` on ``node`` raised to the parity of the outcomes of ``domain``."""

    node: int
    domain: Domain = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "node", _node(self.node))
        object.__setattr__(self, "domain", _domain("domain", self.domain))


@dataclass(frozen=True)
class Z:
    """``Z`` on ``node`` raised to the parity of the outcomes of ``domain``."""

    node: int
    domain: Domain = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "node", _node(self.node))
        object.__setattr__(self, "domain", _domain("domain", self.domain))


@dataclass(frozen=True)
class C:
    """The Clifford ``CLIFFORDS[index]`` on ``node`` (graphix's order: 0 is ``I``, 6 is ``H``)."""

    node: int
    index: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "node", _node(self.node))
        index = _checks.integer("index", self.index, 0)
        if index >= len(clifford.CLIFFORDS):
            raise InputError(f"index must be a Clifford index in [0, {len(clifford.CLIFFORDS)}), got {index}")
        object.__setattr__(self, "index", index)


Command = N | E | M | X | Z | C
_COMMANDS = {"N": N, "E": E, "M": M, "X": X, "Z": Z, "C": C}


def _domains(c: Command) -> tuple[Domain, ...]:
    """The domains of ``c``: the outcomes it depends on."""
    if isinstance(c, M):
        return (c.s_domain, c.t_domain)
    if isinstance(c, (X, Z)):
        return (c.domain,)
    return ()


def _free_angle(c: Command) -> Free | None:
    """The angle of ``c`` when it holds a free parameter."""
    return c.angle if isinstance(c, (N, M)) and isinstance(c.angle, Free) else None


def _bound(c: Command, values: Mapping[str, Any]) -> Command:
    """``c`` with the free parameters of its angle replaced."""
    if isinstance(c, (N, M)) and isinstance(c.angle, Free):
        return replace(c, angle=c.angle.bind(values))
    return c


@dataclass(frozen=True)
class QubitPattern:
    """Qubit commands in time order on numbered nodes; ``inputs`` start in a state given when the pattern runs.

    Parameters
    ----------
    commands
        ``N``, ``E``, ``M``, ``X``, ``Z`` and ``C`` commands, first command first.
    inputs
        Input nodes (not prepared by ``N``).

    Raises
    ------
    InputError
        The pattern cannot run: a node prepared twice or used before its preparation, an operation on
        a measured node, or a domain that names a node not measured earlier.
    """

    commands: tuple[Command, ...]
    inputs: tuple[int, ...] = ()
    measured: tuple[int, ...] = field(init=False, repr=False)
    outputs: tuple[int, ...] = field(init=False, repr=False)

    def __init__(self, commands: Iterable[Command], inputs: Sequence[int] = ()):
        object.__setattr__(self, "commands", tuple(commands))
        object.__setattr__(self, "inputs", tuple(_node(n) for n in inputs))
        self._validate()

    def _validate(self) -> None:
        def unknown_source(c: Command, measured: Sequence[int]) -> str | None:
            for domain in _domains(c):
                if missing := sorted(domain - set(measured)):
                    return f"depends on node(s) {missing}, which no earlier measurement gives"
            return None

        measured, outputs = check_commands(self.commands, self.inputs, _COMMANDS, unknown_source)
        object.__setattr__(self, "measured", measured)
        object.__setattr__(self, "outputs", outputs)

    # ------------------------------------------------------------------------- views
    @property
    def nodes(self) -> tuple[int, ...]:
        """Every node, sorted."""
        return tuple(sorted(set(self.inputs) | {c.node for c in self.commands if isinstance(c, N)}))

    @property
    def measurements(self) -> dict[int, tuple[str, Angle]]:
        """``{node: (plane, angle)}`` of the measured nodes, in time order (angles in radians)."""
        return {c.node: (c.plane, c.angle) for c in self.commands if isinstance(c, M)}

    @property
    def parameters(self) -> frozenset[str]:
        """Names of the free parameters in the angles."""
        return frozenset().union(*(a.names for c in self.commands if (a := _free_angle(c))))

    def bind(self, values: Mapping[str, float] | None = None, **kwargs: float) -> QubitPattern:
        """The pattern with free parameters of its angles replaced by values.

        Parameters
        ----------
        values
            ``{name: value}``, numbers in radians or other expressions of parameters.
        **kwargs
            The same, as keywords.

        Raises
        ------
        InputError
            A name is not a free parameter of the pattern, or a value is not a finite real number.
        """
        given = {**(values or {}), **kwargs}
        if unknown := set(given) - self.parameters:
            raise InputError(f"no free parameter(s) {sorted(unknown)}; free: {sorted(self.parameters)}")
        return QubitPattern([_bound(c, given) for c in self.commands], self.inputs)

    def graph(self) -> Graph:
        """The graph of the ``E`` commands on :attr:`nodes` (row ``k`` is node ``nodes[k]``).

        ``CZ² = I``: an edge entangled an even number of times is absent.
        """
        index = {n: k for k, n in enumerate(self.nodes)}
        edges: set[tuple[int, int]] = set()
        for c in self.commands:
            if isinstance(c, E):
                edges ^= {(min(index[c.i], index[c.j]), max(index[c.i], index[c.j]))}
        return Graph.from_edges(len(index), sorted(edges))

    def open_graph(self) -> OpenGraph:
        """The open graph of the pattern: the graph of its ``E`` commands, its inputs and its outputs."""
        return OpenGraph(self.graph(), self.inputs, self.outputs, self.nodes)

    @property
    def is_standard(self) -> bool:
        """Whether the commands are in the order N, E, M, then corrections (``Z``, ``X``, ``C`` in any order)."""
        order = {N: 0, E: 1, M: 2, X: 3, Z: 3, C: 3}
        ranks = [order[type(c)] for c in self.commands]
        return ranks == sorted(ranks)

    def __str__(self) -> str:
        return " ".join(_text(c) for c in self.commands)

    # ------------------------------------------------------------------------- standard form
    def standardize(self) -> QubitPattern:
        """The same computation in standard form: N, E, M, then ``Z``, ``X`` and ``C`` on the outputs.

        Every node carries its pending corrections ``C X^x Z^z`` (the Paulis act first); later
        commands are moved before them with the rules of the module docstring. Two ``E`` on the same
        pair cancel.

        Raises
        ------
        InputError
            A Clifford that does not keep ``Z`` (up to its sign) comes before an ``E`` on its node: the
            pattern has no standard form.
        """
        preparations: list[N] = []
        edges: list[tuple[int, int]] = []
        measurements: list[M] = []
        x: dict[int, Domain] = {}
        z: dict[int, Domain] = {}
        cliffords: dict[int, int] = {}
        for k, c in enumerate(self.commands):
            if isinstance(c, N):
                preparations.append(c)
            elif isinstance(c, E):
                for a, b in ((c.i, c.j), (c.j, c.i)):
                    flips = _z_flip(cliffords.get(a, 0), k, a)
                    if flips:  # E C_a = C_a Z_b E: Z after C_b, which keeps Z up to a sign
                        cliffords[b] = clifford.MULTIPLY[_Z_INDEX][cliffords.get(b, 0)]
                    z[b] = z.get(b, frozenset()) ^ x.get(a, frozenset())  # E X_a^s = X_a^s Z_b^s E
                pair = (min(c.i, c.j), max(c.i, c.j))
                if pair in edges:
                    edges.remove(pair)
                else:
                    edges.append(pair)
            elif isinstance(c, M):
                measurements.append(
                    absorb(c, cliffords.pop(c.node, 0), x.pop(c.node, frozenset()), z.pop(c.node, frozenset()))
                )
            elif isinstance(c, C):
                cliffords[c.node] = clifford.MULTIPLY[c.index][cliffords.get(c.node, 0)]
            else:
                s, t = (c.domain, frozenset()) if isinstance(c, X) else (frozenset(), c.domain)
                s, t = through(cliffords.get(c.node, 0), s, t)
                x[c.node] = x.get(c.node, frozenset()) ^ s
                z[c.node] = z.get(c.node, frozenset()) ^ t
        corrections: list[Command] = [Z(n, d) for n, d in sorted(z.items()) if d]
        corrections += [X(n, d) for n, d in sorted(x.items()) if d]
        corrections += [C(n, i) for n, i in sorted(cliffords.items()) if i != 0]
        entanglers = [E(i, j) for i, j in edges]
        return QubitPattern([*preparations, *entanglers, *measurements, *corrections], self.inputs)

    # ------------------------------------------------------------------------- signal shifting
    def shift_signals(self) -> tuple[QubitPattern, dict[int, Domain]]:
        """The same computation with the domains that only flip an outcome moved into later domains.

        For each measurement, the domain that flips its outcome (``t`` in ``XY``, ``s`` in ``YZ`` and
        ``XZ``) is removed; the new outcome ``m'_j`` of the node then differs from the old one by the
        parity of that domain, so every later domain that holds ``j`` takes the shifted domain too
        (symmetric difference). In ``XZ`` the ``t`` domain also takes the ``s`` domain (module
        docstring).

        Returns
        -------
        pattern, signals
            The new pattern, and ``{j: domain}``: the old outcome of ``j`` is the new one plus the
            parity of the outcomes of ``domain``.
        """
        signals: dict[int, Domain] = {}

        commands: list[Command] = []
        for c in self.commands:
            if isinstance(c, M):
                s, t = expand(c.s_domain, signals), expand(c.t_domain, signals)
                if c.plane == "XY" and t:
                    signals[c.node], t = t, frozenset()
                elif c.plane == "XZ" and s:
                    signals[c.node], t, s = s, t ^ s, frozenset()
                elif c.plane == "YZ" and s:
                    signals[c.node], s = s, frozenset()
                c = replace(c, s_domain=s, t_domain=t)
            elif isinstance(c, (X, Z)):
                c = replace(c, domain=expand(c.domain, signals))
            commands.append(c)
        return QubitPattern(commands, self.inputs), signals

    # ------------------------------------------------------------------------- space
    def max_space(self) -> int:
        """The largest number of nodes alive at once, which is what a simulation or a device must hold.

        A node is alive from its preparation (an input: from the start) until its measurement.
        """
        return most_alive(self.commands, self.inputs, N, M)

    def minimize_space(self) -> QubitPattern:
        """The same computation reordered to keep few nodes alive (:func:`~qassian.mbqc.patterns.greedy_order`), or
        this pattern when the new order is not better.

        Raises
        ------
        InputError
            The pattern has no standard form (:meth:`standardize`).
        """
        std = self.standardize()
        corrections = [c for c in std.commands if isinstance(c, (X, Z, C))]

        def depends_on(m: M) -> Domain:
            return m.s_domain | m.t_domain

        order = greedy_order(std.commands, std.inputs, (N, E, M), depends_on)
        reordered = QubitPattern([*order, *corrections], self.inputs)
        return reordered if reordered.max_space() < self.max_space() else self

    # ------------------------------------------------------------------------- JSON
    def to_dict(self) -> dict[str, Any]:
        """The pattern as plain data (schema ``qassian.qubit-pattern/1``)."""
        return {"schema": SCHEMA, "inputs": list(self.inputs), "commands": [_encode(c) for c in self.commands]}

    def to_json(self, indent: int | None = 2) -> str:
        """The pattern as JSON text."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QubitPattern:
        """Read a pattern written by :meth:`to_dict`.

        Raises
        ------
        InputError
            The schema is not ``qassian.qubit-pattern/1`` or a command is malformed.
        """
        return read_pattern(data, SCHEMA, _decode, cls)

    @classmethod
    def from_json(cls, text: str) -> QubitPattern:
        """Read a pattern written by :meth:`to_json`."""
        return read_json(text, cls.from_dict)


# ----------------------------------------------------------------------------- rewriting rules
def expand(domain: Domain, signals: Mapping[int, Domain]) -> Domain:
    """``domain`` after the outcome of each ``j`` is replaced by itself plus the parity of ``signals[j]``."""
    for j in domain & signals.keys():
        domain = domain ^ signals[j]
    return domain


_Z_INDEX = clifford.NAMES.index("Z")
#: The Paulis ``(A, B)`` of each plane: the observable is ``cos α A + sin α B``.
PLANE_AXES = {"XY": ("X", "Y"), "YZ": ("Z", "Y"), "XZ": ("Z", "X")}


def _pauli_part(index: int, pauli: str) -> tuple[bool, bool]:
    """Whether ``C† P C`` has an ``X`` part and a ``Z`` part (``Y`` has both), for ``C = CLIFFORDS[index]``."""
    _, image = clifford.PAULI_IMAGE[clifford.INVERSE[index]][pauli]
    return image in ("X", "Y"), image in ("Z", "Y")


def through(index: int, s: Domain, t: Domain) -> tuple[Domain, Domain]:
    """``(s', t')`` with ``X^s Z^t C = C X^{s'} Z^{t'}`` up to a phase: ``C† X^s Z^t C = (C†XC)^s (C†ZC)^t``."""
    xs, zs = _pauli_part(index, "X")
    xt, zt = _pauli_part(index, "Z")
    empty: Domain = frozenset()
    s_new = (s if xs else empty) ^ (t if xt else empty)
    t_new = (s if zs else empty) ^ (t if zt else empty)
    return s_new, t_new


def _z_flip(index: int, k: int, node: int) -> bool:
    """Whether ``C Z C† = −Z``; ``InputError`` when ``C`` does not keep ``Z`` (an ``E`` cannot pass it)."""
    sign, image = clifford.PAULI_IMAGE[index]["Z"]
    if image != "Z":
        raise InputError(
            f"command {k} (E): the Clifford {clifford.NAMES[index]!r} before it on node {node} does not keep Z, "
            "so the pattern has no standard form"
        )
    return sign < 0


def _plane_angle(plane: str, angle: Angle, index: int) -> tuple[str, Angle]:
    """The plane and angle of ``C† O C`` for ``O = cos α A + sin α B``, ``C = CLIFFORDS[index]``.

    ``C† A C = a A'`` and ``C† B C = b B'`` (signs ``a``, ``b``); ``(A', B')`` or ``(B', A')`` is a plane.
    The angle is found from the signs and the order without trigonometry, so it stays exact.
    """
    a_name, b_name = PLANE_AXES[plane]
    inverse = clifford.PAULI_IMAGE[clifford.INVERSE[index]]
    (a, A), (b, B) = inverse[a_name], inverse[b_name]
    for new, (first, second) in PLANE_AXES.items():
        if (first, second) == (A, B):  # cos α' = a cos α, sin α' = b sin α
            return new, _signed(angle, a, b)
        if (first, second) == (B, A):  # cos α' = b sin α = b cos(π/2 − α), sin α' = a cos α = a sin(π/2 − α)
            return new, _signed(math.pi / 2 - angle, b, a)
    raise AssertionError("a Clifford maps a plane to a plane")  # pragma: no cover


def _signed(angle: Angle, cos_sign: int, sin_sign: int) -> Angle:
    """The angle ``α'`` with ``cos α' = cos_sign · cos α`` and ``sin α' = sin_sign · sin α``."""
    if sin_sign > 0:
        return angle if cos_sign > 0 else math.pi - angle
    return -angle if cos_sign > 0 else angle + math.pi


def absorb(m: M, index: int, x: Domain, z: Domain) -> M:
    """``m`` after the pending ``C X^x Z^z`` of its node (the Paulis act first): ``M_O X^s Z^t C X^x Z^z``."""
    if index == 0 and not x and not z:
        return m
    plane, angle = _plane_angle(m.plane, m.angle, index)
    s, t = through(index, m.s_domain, m.t_domain)
    return M(m.node, plane, angle, s ^ x, t ^ z)


# ----------------------------------------------------------------------------- lowering
def _parity(domain: Domain) -> Poly:
    """The sum of the outcomes of ``domain``; a Pauli raised to it acts when the sum is odd."""
    return sum((outcome(j) for j in sorted(domain)), Poly({}))


def to_program(pattern: QubitPattern, inputs: Sequence[Op] = ()) -> Program:
    """The qubit program that runs ``pattern`` after the operations ``inputs`` on its input nodes.

    Each node becomes a qubit named ``n<node>``, in increasing node order, so that the output state
    lists the outputs in increasing order. An input node that no operation of ``inputs`` prepares
    starts in ``|+⟩`` (``qPlus``). Then, one for one: ``N`` → ``qPlus`` or ``qPlanar``; ``E`` → ``qCZ``;
    ``M`` → ``qX`` and ``qZ`` with the parities of its domains as powers (when not empty), then
    ``qMeasure`` labelled ``m<node>``; ``X``, ``Z`` → ``qX``, ``qZ`` with ``power`` the parity of the
    domain; ``C`` → ``qClifford``.

    Parameters
    ----------
    pattern
        A qubit pattern.
    inputs
        Qubit preparations and gates (``ir.op`` of kind ``prepare`` or ``gate``) whose ``modes`` are
        input nodes of the pattern, given by node number; they run first, in order.

    Raises
    ------
    InputError
        An input operation is not a qubit preparation or gate on input nodes.
    """
    nodes = pattern.nodes
    index = {n: k for k, n in enumerate(nodes)}
    ops: list[Op] = []
    given: list[Op] = []
    for o in inputs:
        if (
            not o.name.startswith("q")
            or o.kind not in ("prepare", "gate")
            or any(n not in pattern.inputs for n in o.modes)
        ):
            raise InputError(
                f"inputs must be qubit preparations or gates on input nodes {list(pattern.inputs)}, got {o!r}"
            )
        given.append(op(o.name, [index[n] for n in o.modes], o.component, o.noise_kind, o.label, **o.params))
    prepared = {o.modes[0] for o in given if o.kind == "prepare"}
    ops += [op("qPlus", index[n]) for n in pattern.inputs if index[n] not in prepared]
    ops += given
    for c in pattern.commands:
        if isinstance(c, N):
            plus = c.plane == "XY" and c.angle == 0.0
            ops.append(
                op("qPlus", index[c.node]) if plus else op("qPlanar", index[c.node], plane=c.plane, angle=c.angle)
            )
        elif isinstance(c, E):
            ops.append(op("qCZ", (index[c.i], index[c.j])))
        elif isinstance(c, M):
            k = index[c.node]
            if c.s_domain:
                ops.append(op("qX", k, power=_parity(c.s_domain)))
            if c.t_domain:
                ops.append(op("qZ", k, power=_parity(c.t_domain)))
            ops.append(op("qMeasure", k, plane=c.plane, angle=c.angle, label=f"m{c.node}"))
        elif isinstance(c, C):
            ops.append(op("qClifford", index[c.node], index=c.index))
        elif c.domain:
            ops.append(op("qX" if isinstance(c, X) else "qZ", index[c.node], power=_parity(c.domain)))
    return Program([mode_name(n) for n in nodes], ops)


# ----------------------------------------------------------------------------- text and JSON
def _set(domain: Domain) -> str:
    return "{" + ",".join(str(j) for j in sorted(domain)) + "}"


def _text(c: Command) -> str:
    if isinstance(c, N):
        return f"N{c.node}" + ("" if (c.plane, c.angle) == ("XY", 0.0) else f"({c.plane}, {c.angle:g})")
    if isinstance(c, E):
        return f"E{c.i},{c.j}"
    if isinstance(c, M):
        domains = (f"[s={_set(c.s_domain)}]" if c.s_domain else "") + (f"[t={_set(c.t_domain)}]" if c.t_domain else "")
        return f"M{c.node}({c.plane}, {c.angle:g}){domains}"
    if isinstance(c, C):
        return f"C{c.node}({clifford.NAMES[c.index]})"
    return f"{type(c).__name__}{c.node}{_set(c.domain)}"


def _encode(c: Command) -> dict[str, Any]:
    fields = {k: sorted(v) if isinstance(v, frozenset) else v for k, v in vars(c).items()}
    if angle := _free_angle(c):
        fields["angle"] = angle.to_json()
    return {type(c).__name__: fields}


def _decode(data: object) -> Command:
    name, fields = split_command(data, _COMMANDS)
    angle = fields.get("angle")
    if isinstance(angle, Mapping) and (free := free_from_json(angle)) is not None:
        fields = {**fields, "angle": free}
    command: Command = _COMMANDS[name](**fields)
    return command
