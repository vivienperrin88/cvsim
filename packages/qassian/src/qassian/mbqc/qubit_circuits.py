"""Logical circuits of qubit gates, to patterns and back (roadmap Q5, decision D20).

A :class:`QubitCircuit` is a *logical* computation: gates on numbered qubits, with no graph and no
measurement. Its gates are the qubit gates of the IR (:data:`GATES`), in the conventions of
CONVENTIONS.md, "Qubits"; the angles of the rotations may hold free parameters. ``T`` is ``RZ(π/4)`` up to
a phase. :meth:`QubitCircuit.to_program` lowers it gate by gate: the reference its pattern is
compared with. :func:`transpile_qubits` makes the pattern, :func:`circuit_of_flow` goes back.

**The gate J.** Measuring a node at angle ``θ`` in the ``XY`` plane moves its state along an edge and applies
``J(θ) = H RZ(−θ)`` (:mod:`~qassian.mbqc.qubit_patterns`). With ``CZ`` it makes every circuit (V. Danos,
E. Kashefi and P. Panangaden, "Parsimonious and robust realizations of unitary maps in the one-way
model", Phys. Rev. A 72, 064301 (2005), arXiv:quant-ph/0411071, whose ``J(α)`` is ``J(−α)`` here). Up to a global
phase, the rightmost factor acting first:

* ``H = J(0)``, ``RZ(α) = J(0) J(−α)``, ``RX(α) = J(−α) J(0)``, because ``H RZ H = RX``;
* ``RY(α) = RZ(π/2) RX(α) RZ(−π/2)``, because ``S X S† = Y``; ``X``, ``Y``, ``Z``, ``S``, ``S†`` are rotations by
  ``±π`` and ``±π/2``, and a Clifford is the product of its word;
* ``CX = H_b CZ H_b`` on ``(a, b)``; ``RZZ(θ) = CX RZ_b(θ) CX``, as ``CX`` writes the parity ``a ⊕ b`` on ``b``;
* ``CCX = H_c CCZ H_c``, and ``CCZ`` is the phase ``e^{iπabc}`` with
  ``4abc = a + b + c − a⊕b − b⊕c − a⊕c + a⊕b⊕c``: seven rotations ``RZ(±π/4)`` on parities that six ``CX`` write
  in turn;
* ``SWAP`` exchanges the two qubits' places and costs nothing.

**Merging.** ``J(a) J(0) J(b) = J(a + b)`` and ``J(0) J(0) = I`` shorten the successive gates of a qubit: two nodes
for any ``RZ`` or ``RX``, four for ``RZ RX RZ``, so for any gate of one qubit written that way. A pair
``J(0) J(θ) = RZ(−θ)`` at the end of a run commutes with ``CZ`` and waits behind it, where it may merge
again. Nothing else is simplified: a long alternation of ``RZ`` and ``RX`` is not brought back to three rotations.

**Back from a flow.** In an open graph with a causal flow ``f``, the edges ``u — f(u)`` form one path per output. Each
path is a qubit: node ``u`` measured at ``θ`` is ``J(θ)`` on it, and every other edge is a ``CZ`` between two paths
(N. de Beaudrap, "Finding flows in the one-way measurement model", Phys. Rev. A 77, 022328 (2008),
arXiv:quant-ph/0611284). Doing the nodes in the order of the flow, with the ``CZ`` gates left at ``u`` just before
its ``J``, is a valid order: a neighbour ``w`` of ``u`` either was measured earlier, and its gates with ``u`` are
done, or is already reached by its path, since its predecessor has the neighbour ``u`` of ``w = f(p)`` in its
future and is measured before ``u``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from ..core._types import ComplexArray
from ..errors import InputError
from ..ir import Op, op
from ..qubit import clifford
from ..qubit.gates import quarter_turns
from ..qubit.program_ops import op_matrix
from ..qubit.states import apply_to_axes
from .circuits import GateSequence
from .qubit_flows import QubitFlow
from .qubit_patterns import Angle, Command, E, M, N, QubitPattern, X

__all__ = ["GATES", "FlowCircuit", "QubitCircuit", "TranspiledQubits", "circuit_of_flow", "transpile_qubits"]

#: The gates a qubit circuit may hold (names of ``ir.op``).
GATES = (
    *("qX", "qY", "qZ", "qH", "qS", "qSDG", "qRX", "qRY", "qRZ", "qClifford"),
    *("qCZ", "qCX", "qSWAP", "qRZZ", "qCCX"),
)


class QubitCircuit(GateSequence):
    """Gates on ``num_qubits`` logical qubits, first gate first.

    Parameters
    ----------
    num_qubits
        Number of qubits, ``>= 1``.
    gates
        Operations made with ``ir.op``, each a gate of :data:`GATES`; angles in radians, possibly with free
        parameters (:class:`~qassian.ir.Parameter`).

    Raises
    ------
    InputError
        A gate is not in :data:`GATES`, acts outside the qubits, has an outcome-dependent parameter, or a free
        parameter that is not an angle.

    Example
    -------
    >>> from qassian import ir
    >>> from qassian.mbqc import QubitCircuit, transpile_qubits
    >>> t = ir.Parameter("t")
    >>> c = QubitCircuit(2, [ir.op("qH", 0), ir.op("qCX", (0, 1)), ir.op("qRZ", 1, theta=t)])
    >>> transpile_qubits(c).pattern.bind(t=0.3).parameters
    frozenset()
    """

    __slots__ = ()
    allowed = GATES
    wire = "qubit"

    def __init__(self, num_qubits: int, gates: Any = ()):
        super().__init__(num_qubits, gates)

    def _check_parameters(self, k: int, g: Op) -> None:
        if g.references:
            raise InputError(f"gate {k} ({g.name}) depends on measurement outcomes; a circuit has none")
        if g.free_parameters and "theta" not in g.params:
            raise InputError(f"gate {k} ({g.name}): only the angle of a rotation can be a free parameter, got {g!r}")

    @property
    def num_qubits(self) -> int:
        """Number of logical qubits."""
        return self._size

    @property
    def parameters(self) -> frozenset[str]:
        """Names of the free parameters."""
        return frozenset().union(*(g.free_parameters for g in self._gates))

    def bind(self, values: Mapping[str, Any] | None = None, **kwargs: Any) -> QubitCircuit:
        """The circuit with free parameters replaced by values.

        Parameters
        ----------
        values
            ``{name: value}``, numbers in radians or other expressions of parameters.
        **kwargs
            The same, as keywords.

        Raises
        ------
        InputError
            A name is not a free parameter of the circuit, or a value is not a finite real number.
        """
        given = {**(values or {}), **kwargs}
        if unknown := set(given) - self.parameters:
            raise InputError(f"no free parameter(s) {sorted(unknown)}; free: {sorted(self.parameters)}")
        return QubitCircuit(self._size, [g.bind(given) for g in self._gates])

    def unitary(self) -> ComplexArray:
        """The ``2^n x 2^n`` matrix of the circuit (qubit 0 the most significant bit); for small ``n``.

        Raises
        ------
        InputError
            A parameter is still free.
        """
        if self.parameters:
            raise InputError(f"bind the free parameters {sorted(self.parameters)} first")
        n = self._size
        tensor = np.eye(2**n, dtype=complex).reshape((2,) * n + (2**n,))
        for g in self._gates:
            k = len(g.modes)
            tensor = apply_to_axes(tensor, op_matrix(g).reshape((2,) * (2 * k)), list(g.modes))
        return tensor.reshape(2**n, 2**n)


class TranspiledQubits(NamedTuple):
    """A transpiled circuit: the pattern, and the output node that holds each logical qubit."""

    pattern: QubitPattern
    outputs: tuple[int, ...]


# ----------------------------------------------------------------------------- to J and CZ
def _as_rotations(g: Op) -> list[Op]:
    """``g`` as ``qH``, ``qRZ``, ``qRX``, ``qCZ`` and ``qSWAP`` in time order, up to a global phase."""
    q = g.modes
    if g.name in ("qH", "qRZ", "qRX", "qCZ", "qSWAP"):
        return [g]
    if g.name in ("qX", "qY", "qZ"):
        if int(g.params["power"]) % 2 == 0:
            return []
        return {
            "qX": [op("qRX", q, theta=math.pi)],
            "qY": [op("qRZ", q, theta=math.pi), op("qRX", q, theta=math.pi)],
            "qZ": [op("qRZ", q, theta=math.pi)],
        }[g.name]
    if g.name in ("qS", "qSDG"):
        return [op("qRZ", q, theta=math.pi / 2 if g.name == "qS" else -math.pi / 2)]
    if g.name == "qRY":
        return [
            op("qRZ", q, theta=-math.pi / 2),
            op("qRX", q, theta=g.params["theta"]),
            op("qRZ", q, theta=math.pi / 2),
        ]
    if g.name == "qClifford":
        letters = [x for x in reversed(clifford.WORDS[g.params["index"]]) if x != "I"]
        return [h for x in letters for h in _as_rotations(op(f"q{x}", q))]
    if g.name == "qCX":
        return [op("qH", q[1]), op("qCZ", q), op("qH", q[1])]
    if g.name == "qRZZ":
        cx = _as_rotations(op("qCX", q))
        return [*cx, op("qRZ", q[1], theta=g.params["theta"]), *cx]
    a, b, c = q  # qCCX: c carries b⊕c, a⊕b⊕c, a⊕c, c in turn, then b carries a⊕b
    eighth = math.pi / 4
    steps: list[Op] = [op("qH", c)]
    for control, theta in ((b, -eighth), (a, eighth), (b, -eighth), (a, eighth)):
        steps += [op("qCX", (control, c)), op("qRZ", c, theta=theta)]
    steps += [op("qH", c), op("qRZ", a, theta=eighth), op("qRZ", b, theta=eighth)]
    steps += [op("qCX", (a, b)), op("qRZ", b, theta=-eighth), op("qCX", (a, b))]
    return [h for s in steps for h in _as_rotations(s)]


def _is_zero(theta: Angle) -> bool:
    """Whether ``J(θ) = J(0)`` up to a phase: ``θ`` is a multiple of ``2π`` (within 1e-12)."""
    quarter = quarter_turns(theta)
    return quarter is not None and quarter % 4 == 0


def _append(steps: list[Angle], theta: Angle) -> None:
    """Add ``J(θ)`` after ``steps`` (angles in time order), merging with the rules of the module docstring."""
    if len(steps) >= 2 and _is_zero(steps[-1]):  # J(θ) J(0) J(a) = J(θ + a)
        steps.pop()
        steps[-1] = steps[-1] + theta
    else:
        steps.append(theta)
    if len(steps) >= 2 and _is_zero(steps[-1]) and _is_zero(steps[-2]):  # J(0) J(0) = I
        del steps[-2:]


# ----------------------------------------------------------------------------- transpilation
def transpile_qubits(circuit: QubitCircuit) -> TranspiledQubits:
    """The pattern of ``circuit``, up to a global phase: inputs ``0 … n−1`` hold the qubits, every node is measured in
    the ``XY`` plane.

    Each measurement is followed at once by its correction ``X`` on the next node of the qubit, so few
    nodes are alive together. The pattern has a causal flow. Its free parameters are those of the circuit
    (fewer when some cancel), so a sweep transpiles once and binds the pattern.

    Parameters
    ----------
    circuit
        A logical circuit of qubit gates.

    Returns
    -------
    TranspiledQubits
        ``pattern`` and ``outputs``, the node of each logical qubit at the end. A pattern lists its output
        state in increasing node order: use ``outputs`` to find each qubit.
    """
    n = circuit.num_qubits
    node = list(range(n))  # the node that holds each qubit now
    pending: list[list[Angle]] = [[] for _ in range(n)]
    commands: list[Command] = []
    next_node = n

    def flush(q: int, keep: int = 0) -> None:
        """Emit the pending gates of ``q`` except the last ``keep``."""
        nonlocal next_node
        steps = pending[q]
        count = len(steps) - keep
        for theta in steps[:count]:
            old, node[q] = node[q], next_node
            commands.extend([N(next_node), E(old, next_node), M(old, "XY", theta), X(next_node, frozenset({old}))])
            next_node += 1
        pending[q] = steps[count:]

    for g in (h for gate in circuit for h in _as_rotations(gate)):
        q = g.modes[0]
        if g.name == "qCZ":
            for k in g.modes:
                ends_in_rz = len(pending[k]) >= 2 and _is_zero(pending[k][-1])
                flush(k, keep=2 if ends_in_rz else 0)
            commands.append(E(node[q], node[g.modes[1]]))
        elif g.name == "qSWAP":
            p = g.modes[1]
            node[q], node[p] = node[p], node[q]
            pending[q], pending[p] = pending[p], pending[q]
        else:
            theta = -g.params["theta"] if g.name != "qH" else 0.0
            for angle in {"qH": (0.0,), "qRZ": (theta, 0.0), "qRX": (0.0, theta)}[g.name]:
                _append(pending[q], angle)
    for q in range(n):
        flush(q)
    return TranspiledQubits(QubitPattern(commands, range(n)), tuple(node))


# ----------------------------------------------------------------------------- back from a flow
class FlowCircuit(NamedTuple):
    """The circuit of a causal flow. Qubit ``k`` starts on node ``starts[k]`` and ends on node ``ends[k]``; a start
    that is not an input of the open graph is a qubit prepared in ``|+⟩``."""

    circuit: QubitCircuit
    starts: tuple[int, ...]
    ends: tuple[int, ...]


def circuit_of_flow(flow: QubitFlow, measurements: Mapping[int, tuple[str, Angle]] | None = None) -> FlowCircuit:
    """The circuit that a pattern with this causal flow runs, up to a global phase.

    Parameters
    ----------
    flow
        A causal flow (``flow.is_causal``).
    measurements
        ``{node: ("XY", angle)}`` as for :meth:`QubitFlow.to_pattern`; angle 0 for the nodes left out.

    Returns
    -------
    FlowCircuit
        The circuit, of gates ``qRZ``, ``qH`` and ``qCZ``, with the nodes where each qubit starts and ends: the
        inputs first, in their order, then the prepared nodes that no path reaches, in increasing order.

    Raises
    ------
    InputError
        The flow is not causal, or ``measurements`` does not fit it.
    """
    if not flow.is_causal:
        raise InputError("only a causal flow gives a circuit here: every node measured in XY, corrected by one node")
    settings = flow.to_pattern(measurements).measurements
    og = flow.open_graph
    successor = {u: next(iter(p)) for u, p in flow.corrections.items()}
    starts = (*og.inputs, *sorted(set(og.prepared) - set(successor.values())))
    qubit = {n: k for k, n in enumerate(starts)}
    edges = {frozenset((og.nodes[a], og.nodes[b])) for a, b, _ in og.graph.edges}
    edges -= {frozenset(pair) for pair in successor.items()}
    gates: list[Op] = []
    for u in flow.order:
        for edge in sorted((e for e in edges if u in e), key=sorted):
            (w,) = edge - {u}
            gates.append(op("qCZ", (qubit[u], qubit[w])))
            edges.remove(edge)
        angle = settings[u][1]
        if not _is_zero(angle):
            gates.append(op("qRZ", qubit[u], theta=-angle))
        gates.append(op("qH", qubit[u]))
        qubit[successor[u]] = qubit[u]
    gates += [op("qCZ", sorted(qubit[n] for n in edge)) for edge in sorted(edges, key=sorted)]
    ends = {qubit[n]: n for n in og.outputs}
    return FlowCircuit(QubitCircuit(len(starts), gates), starts, tuple(ends[k] for k in range(len(starts))))
