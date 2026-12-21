"""Removal of the Pauli measurements of a qubit pattern (roadmap Q4).

A measurement whose angle is a multiple of ``π/2`` measures a Pauli (an angle with a free parameter never counts
as one: the Pauli part is removed once, for every value of the parameters). It maps a graph state to another graph
state, up to single-qubit Cliffords, which is computed here once and for all: the pattern that is left
has only its other measurements, on fewer nodes, and ends in the same state. This is how the
Clifford part of a computation is taken out of a measurement-based one (R. Raussendorf, D. E. Browne
and H. J. Briegel, Phys. Rev. A 68, 022312 (2003); M. Hein, J. Eisert and H. J. Briegel, Phys. Rev. A
69, 062311 (2004)). M. Backens, H. Miller-Bakewell, G. de Felice, L. Lobski and J. van de Wetering,
Quantum 5, 421 (2021), arXiv:2003.01664, Theorem 4.12, prove that a pattern with a generalised flow
loses every Pauli measurement except those on inputs, and keeps a flow.

**Steps**, on the standard form:

1. *Signals.* ``X^s Z^t`` before the measurement of a Pauli ``P`` only flips its outcome: by ``s`` when ``P``
   anticommutes with ``X`` (``Y`` and ``Z``), by ``t`` when it anticommutes with ``Z`` (``X`` and ``Y``). The domains
   are dropped and the flip is added to every later use of the outcome, so no Pauli measurement waits
   for another outcome and all of them can be done first.
2. *Graph.* Each one is done on the graph with the rules of :class:`~qassian.qubit.graph_form.GraphForm`. An
   input, or a node not prepared in ``|+⟩``, may hold anything: the graph is not complemented there and
   such a node is not removed. A node measured as ``X`` whose neighbours are all of this kind stays too.
3. *Cliffords.* The Clifford left on a node joins its measurement (a new plane and angle) or, on an
   output, its corrections. An outcome fixed to 1 is a Pauli known in advance, and joins it as well.

**Which outcome.** Removing a measurement fixes its outcome. Either value gives the output of the
original pattern on the branches with that outcome; when the pattern is deterministic all branches
give the same. Most outcomes of a Pauli measurement on a graph state are random and 0 is taken. Some are
certain, possibly 1 (``−X`` measured on an isolated ``|+⟩``, or the last of several measurements whose product
stabilises the state): then this value is taken. graphix 0.4.1 takes 0 everywhere, which gives a wrong
state when 1 is certain (equivalence.md, "Upstream issues found").

A node measured at another angle stays, also when it has lost all its edges: its outcome is random and
:meth:`PauliRemoval.original_outcomes` reports it (graphix drops it with a warning).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from ..errors import InputError
from ..qubit import clifford
from ..qubit.gates import quarter_turns
from ..qubit.graph_form import GraphForm
from .qubit_patterns import PLANE_AXES, C, Command, Domain, E, M, N, QubitPattern, X, Z, absorb, expand, through

__all__ = ["PauliRemoval", "remove_pauli_measurements"]


@dataclass(frozen=True)
class PauliRemoval:
    """A pattern without the Pauli measurements that could be removed, and how its outcomes relate to the old ones.

    Parameters
    ----------
    pattern
        The pattern that is left, in standard form.
    outcomes
        ``{node: 0 or 1}``: the outcome fixed for each removed node.
    signals
        ``{node: domain}``: the outcome of ``node`` in the original pattern is its outcome here plus the parity
        of the outcomes of ``domain`` here (removed nodes included).
    """

    pattern: QubitPattern
    outcomes: dict[int, int]
    signals: dict[int, Domain]

    def original_outcomes(self, outcomes: Mapping[int, int]) -> dict[int, int]:
        """The outcomes of every measurement of the original pattern, for a run of :attr:`pattern`.

        Parameters
        ----------
        outcomes
            ``{node: 0 or 1}`` for the measured nodes of :attr:`pattern`.

        Raises
        ------
        InputError
            The nodes given are not the measured nodes of :attr:`pattern`.
        """
        if set(outcomes) != set(self.pattern.measured):
            raise InputError(
                f"outcomes must be given for the nodes {sorted(self.pattern.measured)}, got {sorted(outcomes)}"
            )
        here = {**self.outcomes, **outcomes}
        return {
            node: (value + sum(here[j] for j in self.signals.get(node, frozenset()))) % 2
            for node, value in here.items()
        }


def remove_pauli_measurements(pattern: QubitPattern, outcomes: Mapping[int, int] | None = None) -> PauliRemoval:
    """The pattern that is left when the Pauli measurements of ``pattern`` are done in advance.

    On each branch of the new pattern the output state is that of the original pattern for
    :meth:`PauliRemoval.original_outcomes`, up to a global phase. Nodes keep their numbers.

    Parameters
    ----------
    pattern
        A qubit pattern.
    outcomes
        Outcomes to fix for some of the Pauli-measured nodes, ``{node: 0 or 1}``, before their signals
        (:attr:`PauliRemoval.signals`). The others take 0, or the only value they can have.

    Raises
    ------
    InputError
        The pattern has no standard form, or ``outcomes`` names a node that is not removed or a value that has
        probability zero.
    """
    shifted, signals = _without_pauli_domains(pattern.standardize())
    form = _graph_form(shifted)
    removed = _measure_on_graph(form, _paulis(shifted), dict(outcomes or {}))
    return PauliRemoval(_pattern_left(shifted, form, removed), removed, signals)


def _pauli(m: M) -> tuple[int, str] | None:
    """``(0, P)`` when ``m`` measures ``P``, ``(1, P)`` when it measures ``−P``, ``None`` when it is not a Pauli."""
    quarter = quarter_turns(m.angle)
    return None if quarter is None else (quarter % 4 // 2, PLANE_AXES[m.plane][quarter % 2])


def _paulis(standard: QubitPattern) -> dict[int, tuple[int, str]]:
    """``{node: (sign, P)}`` of the Pauli measurements (:func:`_pauli`)."""
    found = {c.node: _pauli(c) for c in standard.commands if isinstance(c, M)}
    return {node: pauli for node, pauli in found.items() if pauli is not None}


def _without_pauli_domains(standard: QubitPattern) -> tuple[QubitPattern, dict[int, Domain]]:
    """Step 1: the pattern whose Pauli measurements have no domain, and the signal of each."""
    signals: dict[int, Domain] = {}
    commands: list[Command] = []
    for c in standard.commands:
        if isinstance(c, M):
            s, t = expand(c.s_domain, signals), expand(c.t_domain, signals)
            pauli = _pauli(c)
            if pauli is not None:
                _, axis = pauli
                flip = (s if axis != "X" else frozenset()) ^ (t if axis != "Z" else frozenset())
                if flip:
                    signals[c.node] = flip
                s = t = frozenset()
            c = M(c.node, c.plane, c.angle, s, t)
        elif isinstance(c, (X, Z)):
            c = replace(c, domain=expand(c.domain, signals))
        commands.append(c)
    return QubitPattern(commands, standard.inputs), signals


def _graph_form(standard: QubitPattern) -> GraphForm:
    """The graph of a standard pattern, for step 2; its inputs and the nodes not prepared in ``|+⟩`` are free."""
    around: dict[int, set[int]] = {n: set() for n in standard.nodes}
    free = set(standard.inputs)
    for c in standard.commands:
        if isinstance(c, E):
            around[c.i].add(c.j)
            around[c.j].add(c.i)
        elif isinstance(c, N) and (c.plane, c.angle) != ("XY", 0.0):
            free.add(c.node)
    return GraphForm({n: frozenset(a) for n, a in around.items()}, dict.fromkeys(around, 0), free)


def _measure_on_graph(
    form: GraphForm, paulis: Mapping[int, tuple[int, str]], chosen: Mapping[int, int]
) -> dict[int, int]:
    """Step 2: measure on ``form`` every Pauli that can be, and return ``{node: outcome}``.

    The nodes of ``chosen`` come first, so that their outcomes are not already decided by a default of
    another node. A node that no rule can remove is tried again after the others: its neighbours may
    have changed.
    """
    for node, outcome in chosen.items():
        if outcome not in (0, 1):
            raise InputError(f"node {node}: outcome must be 0 or 1, got {outcome!r}")
    waiting = sorted((n for n in paulis if n not in form.free), key=lambda n: n not in chosen)
    removed: dict[int, int] = {}
    progress = True
    while progress:
        progress = False
        for node in list(waiting):
            minus, axis = paulis[node]
            certain = form.certain_outcome(node, axis)
            outcome = chosen.get(node, 0 if certain is None else certain ^ minus)
            if certain is not None and outcome != certain ^ minus:
                raise InputError(f"node {node}: outcome {outcome!r} has probability 0")
            if form.measure(node, axis, outcome ^ minus):
                removed[node] = outcome
                waiting.remove(node)
                progress = True
    if left := sorted(chosen.keys() - removed.keys()):
        raise InputError(f"outcomes are given for node(s) {left}, which are not removed (not a Pauli, or an input)")
    return removed


#: The Clifford ``X^s Z^t`` (up to a phase) for ``(s, t)``.
_PAULI_INDEX = {
    powers: clifford.NAMES.index(name) for powers, name in (((0, 0), "I"), ((1, 0), "X"), ((0, 1), "Z"), ((1, 1), "Y"))
}


def _pattern_left(shifted: QubitPattern, form: GraphForm, removed: Mapping[int, int]) -> QubitPattern:
    """Step 3: the pattern on the nodes of ``form``, the Cliffords of the graph and the fixed outcomes absorbed."""
    empty: Domain = frozenset()

    def split(domain: Domain) -> tuple[int, Domain]:
        """The parity of the fixed outcomes of ``domain``, and the rest of it."""
        return sum(removed[j] for j in domain & removed.keys()) % 2, domain - removed.keys()

    def settle(node: int, s: Domain, t: Domain) -> tuple[int, Domain, Domain]:
        """``X^s Z^t`` after the Clifford of ``node``: the Clifford with the part known now, and what is left."""
        (s_known, s), (t_known, t) = split(s), split(t)
        return clifford.MULTIPLY[_PAULI_INDEX[s_known, t_known]][form.cliffords[node]], s, t

    commands: list[Command] = [c for c in shifted.commands if isinstance(c, N) and c.node not in removed]
    commands += [E(a, b) for a in sorted(form.adjacency) for b in sorted(form.adjacency[a]) if a < b]
    x, z, last = {}, {}, {}
    for c in shifted.commands:
        if isinstance(c, M) and c.node not in removed:
            index, s, t = settle(c.node, c.s_domain, c.t_domain)
            commands.append(absorb(M(c.node, c.plane, c.angle, s, t), index, empty, empty))
        elif isinstance(c, X):
            x[c.node] = c.domain
        elif isinstance(c, Z):
            z[c.node] = c.domain
        elif isinstance(c, C):
            last[c.node] = c.index
    for node in shifted.outputs:  # C X^s Z^t W = (C W) X^s' Z^t', with W the Clifford that the graph left
        index, s, t = settle(node, x.get(node, empty), z.get(node, empty))
        s, t = through(index, s, t)
        commands += [Z(node, t), X(node, s), C(node, clifford.MULTIPLY[last.get(node, 0)][index])]
    return QubitPattern(commands, shifted.inputs).standardize()  # sorts the corrections and drops the empty ones
