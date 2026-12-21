"""OpenQASM 3 text of a qubit circuit (roadmap Q5).

The language is that of A. Cross et al., "OpenQASM 3: A broader and deeper quantum assembly language",
ACM Trans. Quantum Comput. 3, 12 (2022), arXiv:2104.14722, with the gates of its standard library
``stdgates.inc``. Their matrices are those of :mod:`qassian.qubit.gates` (``rz(θ) = exp(−iθZ/2)``, ``cx``
with the control first), angles are in radians in both, and qubit ``k`` is ``q[k]``:

* ``RZZ``, which the library lacks, is declared in the text as ``cx``, ``rz``, ``cx``, when it is used;
* a Clifford is written as the gates of its word (up to a global phase: ``CLIFFORDS`` has the phase of the
  word, so here there is none to add), an even power of a Pauli as ``id``;
* each free parameter is an ``input float[64]``, and an expression is written with every digit of its
  coefficients, so the text holds exactly the circuit's numbers.

Only the export is provided. The text holds the gates and no preparation: OpenQASM leaves the initial
state of a qubit undefined, and most readers take ``|0⟩``.
"""

from __future__ import annotations

from ..errors import InputError
from ..ir import Affine, Op
from ..qubit import clifford
from .qubit_circuits import QubitCircuit

__all__ = ["to_qasm3"]

_NAMES = {
    "qH": "h", "qS": "s", "qSDG": "sdg", "qRX": "rx", "qRY": "ry", "qRZ": "rz", "qX": "x", "qY": "y", "qZ": "z",
    "qCZ": "cz", "qCX": "cx", "qSWAP": "swap", "qRZZ": "rzz", "qCCX": "ccx",
}  # fmt: skip

_RZZ = """gate rzz(theta) a, b {
  cx a, b;
  rz(theta) b;
  cx a, b;
}"""

#: Names a parameter cannot have: the register, the gates (built in, ``stdgates.inc``, ``rzz``), constants and keywords.
_RESERVED = frozenset({
    "q", "U", "gphase", "rzz", "p", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "cx", "cy",
    "cz", "cp", "crx", "cry", "crz", "ch", "swap", "ccx", "cswap", "cu", "CX", "phase", "cphase", "id", "u1", "u2",
    "u3", "pi", "tau", "euler", "OPENQASM", "include", "defcalgrammar", "def", "cal", "defcal", "gate", "extern",
    "box", "let", "break", "continue", "if", "else", "end", "return", "for", "while", "in", "switch", "case",
    "default", "nop", "pragma", "input", "output", "const", "readonly", "mutable", "qreg", "qubit", "creg", "bool",
    "bit", "int", "uint", "float", "angle", "complex", "array", "void", "duration", "stretch", "ctrl", "negctrl",
    "inv", "pow", "dim", "durationof", "delay", "reset", "measure", "barrier", "true", "false", "im", "sizeof",
    "arccos", "arcsin", "arctan", "ceiling", "cos", "exp", "floor", "log", "mod", "popcount", "rotl", "rotr", "sin",
    "sqrt", "tan",
})  # fmt: skip


def to_qasm3(circuit: QubitCircuit) -> str:
    """The circuit as an OpenQASM 3 program on the register ``q``.

    Parameters
    ----------
    circuit
        A circuit of qubit gates; its free parameters become inputs, in alphabetical order.

    Raises
    ------
    InputError
        A free parameter has a name that OpenQASM or the exported text already uses (``t`` is a gate, ``q`` the
        register): rename it with ``circuit.bind({"t": ir.Parameter("theta")})``.
    """
    if taken := sorted(circuit.parameters & _RESERVED):
        raise InputError(f"parameter name(s) {taken} are already used in OpenQASM 3; rename them with bind")
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";']
    if any(g.name == "qRZZ" for g in circuit):
        lines.append(_RZZ)
    lines += [f"input float[64] {name};" for name in sorted(circuit.parameters)]
    lines.append(f"qubit[{circuit.num_qubits}] q;")
    lines += [line for g in circuit for line in _statements(g)]
    return "\n".join(lines) + "\n"


def _statements(g: Op) -> list[str]:
    """The statements of one gate, in time order."""
    qubits = ", ".join(f"q[{k}]" for k in g.modes)
    if g.name == "qClifford":  # the word is a matrix product: its last letter acts first
        word = reversed(clifford.WORDS[g.params["index"]])
        return [f"{_NAMES.get(f'q{letter}', 'id')} {qubits};" for letter in word]
    if "power" in g.params and int(g.params["power"]) % 2 == 0:
        return [f"id {qubits};"]
    name = _NAMES[g.name]
    if "theta" in g.params:
        return [f"{name}({_angle(g.params['theta'])}) {qubits};"]
    return [f"{name} {qubits};"]


def _angle(theta: object) -> str:
    """An angle with every digit: ``0.1``, ``w`` or ``-0.5*w + 1.2``."""
    if not isinstance(theta, Affine):
        return str(theta)
    terms = [f"{c!r}*{name}" for name, c in theta.terms]
    return " + ".join([*terms, repr(theta.constant)] if theta.constant else terms)
