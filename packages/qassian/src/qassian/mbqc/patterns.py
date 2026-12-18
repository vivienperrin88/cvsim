"""Measurement patterns for continuous variables: commands, validation, standard form, JSON (roadmap S15).

A pattern is a list of commands in time order on numbered nodes, with some nodes given as inputs.
The commands and their parameters are those of the CV measurement calculus as written by qlustrix's
documentation (D13), each defined here in qassian's conventions (ħ = 1, ``[q, p] = i``;
CONVENTIONS.md, "Patterns"):

* ``N(node, r, theta)``: prepare ``node`` in vacuum squeezed by ``r`` along the quadrature
  ``x_θ = cos θ q + sin θ p``, i.e. the gate ``S(r, 2θ)``; ``θ = π/2`` (default) squeezes ``p``;
* ``E(i, j, w)``: the controlled-Z ``exp(i w q_i q_j)``;
* ``M(node, alpha, beta, gamma)``: apply ``U = e^{iαq} e^{iβq²} e^{iγq³}`` to ``node``, then measure
  ``p``; the outcome is the measured value of ``p``, named :func:`outcome`\\ ``(node)``;
* ``X(node, s)``: the shift ``e^{−isp}`` (``q → q + s``); ``Z(node, t)``: the shift ``e^{itq}``
  (``p → p + t``).

Parameters of ``M``, ``X`` and ``Z`` may be polynomials of earlier outcomes (decision D18): this is
how corrections depend on measurements. qlustrix writes a correction as a domain ``{j: c}``, the
shift ``−Σ_j c m_j``; here it is the expression itself.

**Standard form** (Danos, Kashefi, Panangaden, "The measurement calculus", arXiv:0704.1263, for
qubits; the CV rules as in qlustrix's documentation, re-derived here): all ``N``, then all ``E``,
then all ``M``, then the corrections left on output nodes. Three rewriting rules suffice, written in
time order (the command on the left happens first):

* ``X_i(s), E_ij(w)  →  E_ij(w), X_i(s), Z_j(w s)``: from ``E p_i E† = p_i − w q_j``;
* ``Z_i(t), E_ij(w)  →  E_ij(w), Z_i(t)``: both are diagonal in ``q``;
* ``X_i(s), M_i^{α,β,γ}  →  M_i^{α + 2βs + 3γs², β + 3γs, γ}`` and ``Z_i(t), M_i^{α,β,γ}  →  M_i^{α + t, β, γ}``:
  from ``X(s)† q X(s) = q + s`` inside ``U``, and ``Z(t)`` adding ``t`` to ``p``.

``N`` commutes with every command on other nodes, and ``M`` with every command on other nodes, so
these rules bring any runnable pattern to standard form without changing what it does.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ..core import _checks
from ..errors import InputError
from ..ir import Poly, Ref, ref
from .graphs import Graph
from .open_graphs import OpenGraph

__all__ = ["SCHEMA", "E", "M", "N", "Pattern", "X", "Z", "outcome"]

#: Schema name of the JSON form of a pattern.
SCHEMA = "qassian.pattern/1"

Value = float | Poly


def outcome(node: int) -> Poly:
    """The outcome of the measurement of ``node``, to use in later parameters (the label ``m<node>``).

    Parameters
    ----------
    node
        A measured node.
    """
    return ref(f"m{_checks.integer('node', node, 0)}")


def _node(value: object) -> int:
    return _checks.integer("node", value, 0)


def _value(name: str, v: object) -> Value:
    if isinstance(v, Poly):
        return v.constant if not v.refs else v
    return _checks.finite(name, v)


@dataclass(frozen=True)
class N:
    """Prepare ``node`` squeezed by ``r`` along ``x_θ`` (the gate ``S(r, 2θ)``; ``θ = π/2`` squeezes ``p``)."""

    node: int
    r: float
    theta: float = math.pi / 2

    def __post_init__(self) -> None:
        object.__setattr__(self, "node", _node(self.node))
        object.__setattr__(self, "r", _checks.finite("r", self.r))
        object.__setattr__(self, "theta", _checks.finite("theta", self.theta))


@dataclass(frozen=True)
class E:
    """Entangle nodes ``i`` and ``j`` with ``exp(i w q_i q_j)``."""

    i: int
    j: int
    w: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "i", _node(self.i))
        object.__setattr__(self, "j", _node(self.j))
        object.__setattr__(self, "w", _checks.finite("w", self.w))
        if self.i == self.j:
            raise InputError(f"E needs two different nodes, got {self.i} twice")


@dataclass(frozen=True)
class M:
    """Apply ``e^{iαq} e^{iβq²} e^{iγq³}`` to ``node``, then measure ``p``.

    The outcome, the measured ``p``, is :func:`outcome` of ``node``.
    """

    node: int
    alpha: Value = 0.0
    beta: Value = 0.0
    gamma: Value = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "node", _node(self.node))
        for name in ("alpha", "beta", "gamma"):
            object.__setattr__(self, name, _value(name, getattr(self, name)))


@dataclass(frozen=True)
class X:
    """Shift ``node`` by ``e^{−isp}``: ``q → q + s``."""

    node: int
    s: Value = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "node", _node(self.node))
        object.__setattr__(self, "s", _value("s", self.s))


@dataclass(frozen=True)
class Z:
    """Shift ``node`` by ``e^{itq}``: ``p → p + t``."""

    node: int
    t: Value = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "node", _node(self.node))
        object.__setattr__(self, "t", _value("t", self.t))


Command = N | E | M | X | Z
_COMMANDS = {"N": N, "E": E, "M": M, "X": X, "Z": Z}


def _parameters(c: Command) -> tuple[Value, ...]:
    """The parameters of ``c`` that may depend on outcomes."""
    if isinstance(c, M):
        return (c.alpha, c.beta, c.gamma)
    if isinstance(c, X):
        return (c.s,)
    if isinstance(c, Z):
        return (c.t,)
    return ()


def _refs(v: Value) -> frozenset[Ref]:
    return v.refs if isinstance(v, Poly) else frozenset()


def _measured_node(r: Ref) -> int | None:
    label = r.label
    return int(label[1:]) if label.startswith("m") and label[1:].isdigit() and not r.quadrature else None


@dataclass(frozen=True)
class Pattern:
    """Commands in time order on numbered nodes; ``inputs`` start in a state given when the pattern runs.

    Parameters
    ----------
    commands
        ``N``, ``E``, ``M``, ``X`` and ``Z`` commands, first command first.
    inputs
        Input nodes (not prepared by ``N``).

    Raises
    ------
    InputError
        The pattern cannot run: a node prepared twice or used before its preparation, an operation on
        a measured node, or a parameter that refers to an outcome not measured earlier.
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
            for r in (r for v in _parameters(c) for r in _refs(v)):
                if _measured_node(r) not in measured:
                    return f"refers to outcome {r}, which no earlier measurement gives"
            return None

        measured, outputs = check_commands(self.commands, self.inputs, _COMMANDS, unknown_source)
        object.__setattr__(self, "measured", measured)
        object.__setattr__(self, "outputs", outputs)

    # ------------------------------------------------------------------------- views
    @property
    def nodes(self) -> tuple[int, ...]:
        """Every node, sorted."""
        return tuple(sorted(set(self.inputs) | {c.node for c in self.commands if isinstance(c, N)}))

    def open_graph(self) -> OpenGraph:
        """The open graph of the pattern: the graph of its ``E`` commands, its inputs and its outputs."""
        return OpenGraph(self.graph(), self.inputs, self.outputs, self.nodes)

    def graph(self) -> Graph:
        """The weighted graph of the ``E`` commands on :attr:`nodes` (row ``k`` is node ``nodes[k]``)."""
        index = {n: k for k, n in enumerate(self.nodes)}
        weights: dict[tuple[int, int], float] = {}
        for c in self.commands:
            if isinstance(c, E):
                key = (min(index[c.i], index[c.j]), max(index[c.i], index[c.j]))
                weights[key] = weights.get(key, 0.0) + c.w
        return Graph.from_edges(len(index), [(a, b, w) for (a, b), w in weights.items()])

    @property
    def is_standard(self) -> bool:
        """Whether the commands are in the order N, E, M, then corrections (on output nodes only)."""
        order = {N: 0, E: 1, M: 2, X: 3, Z: 3}
        ranks = [order[type(c)] for c in self.commands]
        return ranks == sorted(ranks)

    def __str__(self) -> str:
        return " ".join(_text(c) for c in self.commands)

    # ------------------------------------------------------------------------- standard form
    def standardize(self) -> Pattern:
        """The same computation in standard form: N, E, M, then the corrections left on outputs.

        Corrections on a node that is measured later are absorbed into its measurement (``M``'s
        parameters become expressions of earlier outcomes); an ``X`` moved past an ``E`` leaves a ``Z``
        on the other node. See the module docstring for the rules.
        """
        preparations: list[Command] = []
        entanglers: list[Command] = []
        measurements: list[Command] = []
        pending: dict[int, list[X | Z]] = {}
        for c in self.commands:
            if isinstance(c, N):
                preparations.append(c)
            elif isinstance(c, E):
                entanglers.append(c)
                for a, b in ((c.i, c.j), (c.j, c.i)):
                    shifts = [p for p in pending.get(a, []) if isinstance(p, X)]
                    pending.setdefault(b, []).extend(Z(b, c.w * x.s) for x in shifts)
            elif isinstance(c, M):
                m = c
                for p in reversed(pending.pop(c.node, [])):
                    m = _absorb(m, p)
                measurements.append(m)
            else:
                pending.setdefault(c.node, []).append(c)
        corrections = [p for n in sorted(pending) for p in pending[n]]
        return Pattern([*preparations, *entanglers, *measurements, *corrections], self.inputs)

    # ------------------------------------------------------------------------- signal shifting
    def shift_signals(self) -> tuple[Pattern, dict[int, Poly]]:
        """The same computation with the outcome-dependent part of every ``α`` moved into later expressions.

        ``e^{iαq}`` before the measurement of ``p`` only shifts the measured value: ``M_j^{α + t}`` with
        outcome ``m_j`` leaves the same state as ``M_j^{α}`` with outcome ``m_j − t``, whatever ``t``
        is. Each measurement whose ``α`` depends on outcomes is replaced by its constant part, and
        every later use of its old outcome by ``m_j + t``, the new outcome plus the shift (the CV
        analogue of signal shifting in Danos, Kashefi and Panangaden 2007). For a standard-form
        Gaussian pattern (``γ = 0``) every ``β`` is constant, so the result measures with fixed
        settings: the outcomes are needed only by the corrections on the outputs.

        Returns
        -------
        pattern, shifts
            The new pattern and ``{j: m_j + t}``, the old outcome of each shifted node in terms of the
            new outcomes.
        """
        old_to_new: dict[Ref, Poly] = {}
        shifts: dict[int, Poly] = {}
        commands: list[Command] = []
        for c in self.commands:
            c = _substituted(c, old_to_new)
            if isinstance(c, M) and isinstance(c.alpha, Poly):
                t = c.alpha - c.alpha.constant
                c = replace(c, alpha=c.alpha.constant)
                shifts[c.node] = outcome(c.node) + t
                (label,) = outcome(c.node).refs
                old_to_new[label] = shifts[c.node]
            commands.append(c)
        return Pattern(commands, self.inputs), shifts

    # ------------------------------------------------------------------------- space
    def max_space(self) -> int:
        """The largest number of nodes alive at once: the modes a device must hold at the same time.

        A node is alive from its preparation (an input: from the start) until its measurement.
        """
        return most_alive(self.commands, self.inputs, N, M)

    def minimize_space(self) -> Pattern:
        """The same computation reordered to keep few nodes alive (:func:`greedy_order`), or this pattern when the
        new order is not better."""
        std = self.standardize()
        corrections = [c for c in std.commands if isinstance(c, (X, Z))]

        def depends_on(m: M) -> set[int | None]:
            return {_measured_node(r) for v in _parameters(m) for r in _refs(v)}

        reordered = Pattern([*greedy_order(std.commands, std.inputs, (N, E, M), depends_on), *corrections], self.inputs)
        return reordered if reordered.max_space() < self.max_space() else self

    # ------------------------------------------------------------------------- JSON
    def to_dict(self) -> dict[str, Any]:
        """The pattern as plain data (schema ``qassian.pattern/1``)."""
        return {"schema": SCHEMA, "inputs": list(self.inputs), "commands": [_encode(c) for c in self.commands]}

    def to_json(self, indent: int | None = 2) -> str:
        """The pattern as JSON text."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Pattern:
        """Read a pattern written by :meth:`to_dict`.

        Raises
        ------
        InputError
            The schema is not ``qassian.pattern/1`` or a command is malformed.
        """
        return read_pattern(data, SCHEMA, _decode, cls)

    @classmethod
    def from_json(cls, text: str) -> Pattern:
        """Read a pattern written by :meth:`to_json`."""
        return read_json(text, cls.from_dict)


def _absorb(m: M, p: X | Z) -> M:
    """``p`` (a shift that happens just before ``m``, on the same node) folded into the measurement."""
    if isinstance(p, Z):
        return replace(m, alpha=m.alpha + p.t)
    s = p.s
    return replace(m, alpha=m.alpha + 2 * m.beta * s + 3 * m.gamma * s * s, beta=m.beta + 3 * m.gamma * s)


def _substituted(c: Command, values: Mapping[Ref, Poly | float]) -> Command:
    """``c`` with the outcomes in its parameters replaced as ``values`` says."""
    if not values or isinstance(c, (N, E)):
        return c
    new: dict[str, Any] = {name: v.substitute(values) for name, v in vars(c).items() if isinstance(v, Poly)}
    return replace(c, **new) if new else c


def _num(v: Value) -> str:
    return str(v) if isinstance(v, Poly) else f"{v:g}"


def _text(c: Command) -> str:
    if isinstance(c, N):
        theta = "" if c.theta == math.pi / 2 else f", θ={c.theta:g}"
        return f"N{c.node}(r={c.r:g}{theta})"
    if isinstance(c, E):
        return f"E{c.i},{c.j}" + ("" if c.w == 1.0 else f"(w={c.w:g})")
    if isinstance(c, M):
        args = [f"{k}={_num(getattr(c, k))}" for k in ("alpha", "beta", "gamma") if getattr(c, k) != 0.0]
        return f"M{c.node}" + (f"({', '.join(args)})" if args else "")
    if isinstance(c, X):
        return f"X{c.node}({_num(c.s)})"
    return f"Z{c.node}({_num(c.t)})"


def _encode(c: Command) -> dict[str, Any]:
    def enc(v: object) -> object:
        return {"poly": v.to_json()} if isinstance(v, Poly) else v

    fields = {k: enc(v) for k, v in vars(c).items()}
    return {type(c).__name__: fields}


def _decode(data: dict[str, Any]) -> Command:
    name, fields = split_command(data, _COMMANDS)

    def dec(v: object) -> object:
        return Poly.from_json(v["poly"]) if isinstance(v, dict) and "poly" in v else v

    command: Command = _COMMANDS[name](**{k: dec(v) for k, v in fields.items()})
    return command


# ----------------------------------------------------------------------------- reading JSON (also for qubit patterns)
def check_commands(
    commands: Sequence[Any],
    inputs: Sequence[int],
    known: Mapping[str, Any],
    unknown_source: Callable[[Any, Sequence[int]], str | None],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The measured nodes in time order and the sorted outputs of a pattern that can run.

    Shared by the CV and the qubit patterns.

    Parameters
    ----------
    commands, inputs
        The pattern.
    known
        ``{name: class}`` of its commands; ``N`` prepares, ``E`` has nodes ``i`` and ``j``, ``M`` measures.
    unknown_source
        ``unknown_source(command, measured)``: what is wrong with the outcomes ``command`` depends on when
        only the nodes ``measured`` are known, or ``None``.

    Raises
    ------
    InputError
        An input is repeated, a node is prepared twice or used before its preparation or after its
        measurement, or a command depends on an outcome not known yet.
    """
    if len(set(inputs)) != len(inputs):
        raise InputError(f"inputs must be distinct, got {list(inputs)}")
    live = set(inputs)
    prepared = set(inputs)
    measured: list[int] = []
    for k, c in enumerate(commands):
        if type(c) not in known.values():
            *names, last = known
            raise InputError(f"command {k} is not {', '.join(names)} or {last}: {c!r}")
        where = f"command {k} ({type(c).__name__})"
        if isinstance(c, known["N"]):
            if c.node in prepared:
                raise InputError(f"{where}: node {c.node} is an input or already prepared")
            prepared.add(c.node)
            live.add(c.node)
            continue
        for n in (c.i, c.j) if isinstance(c, known["E"]) else (c.node,):
            if n not in live:
                state = "measured" if n in measured else "not prepared"
                raise InputError(f"{where} acts on node {n}, which is {state}")
        if problem := unknown_source(c, measured):
            raise InputError(f"{where} {problem}")
        if isinstance(c, known["M"]):
            live.discard(c.node)
            measured.append(c.node)
    return tuple(measured), tuple(sorted(live))


def most_alive(commands: Iterable[Any], inputs: Sequence[int], prepare: type[Any], measure: type[Any]) -> int:
    """The largest number of nodes alive at once: one more at each ``prepare``, one less at each ``measure``."""
    live = largest = len(inputs)
    for c in commands:
        live += isinstance(c, prepare) - isinstance(c, measure)
        largest = max(largest, live)
    return largest


def greedy_order(
    commands: Sequence[Any],
    inputs: Sequence[int],
    kinds: tuple[type[Any], type[Any], type[Any]],
    depends_on: Callable[[Any], Collection[int | None]],
) -> list[Any]:
    """The preparations, edges and measurements of a standard pattern in an order that keeps few nodes alive.

    The measurements are taken one at a time: among those that depend only on outcomes already known,
    the one that needs the fewest new preparations (itself and its neighbours) comes next, ties broken
    by the order given. Just before it, the nodes it needs are prepared and its edges made. Commands on
    different nodes commute, so the pattern computes the same thing; the remaining preparations and
    edges come last. A heuristic: the result does not always need the fewest nodes (the tests compare
    it with an exhaustive search on small patterns). Shared by the CV and the qubit patterns.

    Parameters
    ----------
    commands, inputs
        The standard pattern.
    kinds
        Its classes of preparation, edge and measurement commands.
    depends_on
        The measured nodes whose outcomes a measurement needs.
    """
    prepare, entangle, measure = kinds
    preparations = {c.node: c for c in commands if isinstance(c, prepare)}
    edges = [c for c in commands if isinstance(c, entangle)]
    waiting = [c for c in commands if isinstance(c, measure)]
    alive = set(inputs)
    known: set[int] = set()
    ordered: list[Any] = []

    def needs(m: Any) -> list[int]:
        around = {m.node} | {e.j if e.i == m.node else e.i for e in edges if m.node in (e.i, e.j)}
        return sorted(around - alive)

    while waiting:
        m = min((m for m in waiting if known.issuperset(depends_on(m))), key=lambda c: len(needs(c)))
        for n in needs(m):
            ordered.append(preparations.pop(n))
            alive.add(n)
        ordered += [e for e in edges if m.node in (e.i, e.j)]
        edges = [e for e in edges if m.node not in (e.i, e.j)]
        ordered.append(m)
        waiting.remove(m)
        known.add(m.node)
    return [*ordered, *preparations.values(), *edges]


def read_pattern[T](data: object, schema: str, decode: Callable[[Any], Any], make: Callable[..., T]) -> T:
    """``make(commands, inputs)`` from pattern data of ``schema``, each command read by ``decode``.

    Raises
    ------
    InputError
        The schema is not ``schema`` or a command is malformed.
    """
    if not isinstance(data, dict) or data.get("schema") != schema:
        raise InputError(f"not a {schema} pattern")
    try:
        return make([decode(c) for c in data["commands"]], data.get("inputs", []))
    except (KeyError, TypeError, ValueError) as exc:
        raise InputError(f"malformed {schema} pattern: {exc}") from exc


def read_json[T](text: str, read: Callable[[Any], T]) -> T:
    """``read`` applied to the data of JSON ``text``; ``InputError`` if it is not JSON."""
    try:
        return read(json.loads(text))
    except json.JSONDecodeError as exc:
        raise InputError(f"not JSON: {exc}") from exc


def split_command(data: object, known: Mapping[str, object]) -> tuple[str, dict[str, Any]]:
    """The name and fields of a command written as ``{name: fields}``, with ``name`` one of ``known``."""
    if not isinstance(data, dict) or len(data) != 1:
        raise InputError(f"a command is a one-key object, got {data!r}")
    ((name, fields),) = data.items()
    if name not in known:
        raise InputError(f"unknown command {name!r}")
    return name, fields
