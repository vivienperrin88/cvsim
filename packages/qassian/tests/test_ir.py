"""qassian.ir: operations, programs, binding, JSON round trips, validation; expressions of outcomes.

Expressions (polynomials of labelled outcomes, decisions D10 and D18) are checked against values
computed by hand from their definition; programs with feed-forward against the validation rules
of the module docstring of ``qassian.ir.program``; schema ``/1`` against a program written in that
form by hand.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from qassian.errors import InputError, ShapeError
from qassian.ir import SCHEMA, SPECS, Affine, Mode, Op, Parameter, Poly, Program, Ref, free_from_json, op, ref

SETTINGS = settings(max_examples=60, deadline=None)

# one valid value per parameter of every registered operation
_VALUES = {
    "alpha": 0.3 - 0.1j,
    "r": 0.4,
    "phi": 0.7,
    "nbar": 0.2,
    "n": 2,
    "theta": 0.5,
    "t": -0.3,
    "s": -0.3,
    "g": 0.6,
    "kappa": 0.1,
    "eta": 0.8,
    "gain": 1.5,
    "sigma2": 0.05,
    "sigma": 0.02,
    "efficiency": 0.9,
    "electronic": 0.01,
    "outcome": None,
    "plane": "YZ",
    "angle": 0.4,
    "index": 7,
    "p": 0.1,
    "gamma": 0.2,
}


def sample_op(name: str, first_mode: int, rng: np.random.Generator) -> Op:
    spec = SPECS[name]
    params = {k: _VALUES[k] for k in spec.checks if k in _VALUES}
    if name == "Interferometer":
        q, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
        params["U"] = q
    if name == "Symplectic":
        params["S"] = np.eye(4)
    if name == "HomodyneLO":
        params["lo"] = np.array([0.6, 0.8j])
    if name == "qKraus":
        params["kraus"] = [np.eye(4)]
    n = spec.num_modes or 2
    return Op(name, params, tuple(range(first_mode, first_mode + n)))


@st.composite
def polynomials(draw, labels=("a", "b")):
    """Random polynomials of the outcomes ``labels`` (degree up to 3, a few terms)."""
    m = [ref(label) for label in labels]
    poly = Poly({(): draw(st.floats(-2, 2))})
    for _ in range(draw(st.integers(0, 3))):
        term = draw(st.floats(-2, 2))
        for _ in range(draw(st.integers(1, 3))):
            term = term * m[draw(st.integers(0, len(m) - 1))]
        poly = poly + term
    return poly


@st.composite
def programs(draw):
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    register = draw(st.sampled_from(["mode", "qubit"]))
    usable = sorted(n for n, spec in SPECS.items() if spec.kind != "measure" and spec.register == register)
    names = draw(st.lists(st.sampled_from(usable), max_size=8))
    ops = [sample_op(n, 0, rng) for n in names]
    if register == "qubit":
        ops.append(op("qMeasure", 2, plane="XZ", angle=draw(st.floats(-3, 3)), outcome=1, label="m"))
        ops.append(op("qRX", 0, theta=draw(polynomials(["m"]))))
        return Program(3, ops)
    if draw(st.booleans()):
        ops.append(op("Homodyne", 2, phi=draw(st.floats(-3, 3)), outcome=draw(st.floats(-2, 2)), label="m"))
        if draw(st.booleans()):
            ops.append(op("X", 0, s=draw(polynomials(["m"]))))
    if draw(st.booleans()):
        ops.append(op("S", 1, r=Parameter("r_free")))
    return Program(3, ops, name=draw(st.sampled_from(["", "test"])))


# ------------------------------------------------------------------------------- ops
class TestOps:
    def test_defaults_and_order(self):
        """An Op fills default parameters in the order of its specification and prints as name(params)
        on modes."""
        o = op("S", 0, r=0.5)
        assert dict(o.params) == {"r": 0.5, "phi": 0.0} and o.kind == "gate" and o.modes == (0,)
        assert repr(o) == "S(r=0.5, phi=0.0) on [0]"

    def test_every_spec_accepts_its_sample(self):
        """Every operation of the registry can be built from a valid sample of its parameters and reports the registered
        kind."""
        rng = np.random.default_rng(0)
        for name in SPECS:
            o = sample_op(name, 0, rng)
            assert o.kind == SPECS[name].kind

    @pytest.mark.parametrize(
        ("call", "exc", "match"),
        [
            (lambda: op("Squeeze", 0, r=0.1), InputError, "unknown operation"),
            (lambda: op("S", 0, rr=0.1), InputError, "unknown parameter"),
            (lambda: op("BS", (0, 1)), InputError, "missing"),
            (lambda: op("Loss", 0, eta=1.5), InputError, "eta"),
            (lambda: op("Homodyne", 0, efficiency=0.0), InputError, "efficiency"),
            (lambda: op("R", 0, theta=math.nan), InputError, "theta"),
            (lambda: op("R", 0, theta=True), InputError, "real number"),
            (lambda: op("Fock", 0, n=-1), InputError, "integer"),
            (lambda: op("BS", 0, theta=0.1), ShapeError, "2 mode"),
            (lambda: op("BS", (1, 1), theta=0.1), InputError, "distinct"),
            (lambda: op("Interferometer", (0, 1), U=np.eye(3)), ShapeError, "3 mode"),
            (lambda: op("Symplectic", (0,), S=np.eye(3)), ShapeError, "2m"),
            (lambda: op("Symplectic", (0,), S=np.eye(2) * 1j), InputError, "real"),
            (lambda: Parameter("1x"), InputError, "identifier"),
            (lambda: Parameter("a-b"), InputError, "identifier"),
            (lambda: op("Interferometer", (0, 1), U=Parameter("u")), InputError, "cannot be a free"),
            (lambda: op("HomodyneLO", (0, 1), lo=[1.0, 1.0]), InputError, "unit norm, got 1.41421"),
            (lambda: op("HomodyneLO", (0, 1), lo=np.eye(2)), InputError, "vector"),
            (lambda: op("HomodyneLO", (0, 1), lo=[np.nan, 1.0]), InputError, "non-finite"),
            (lambda: op("HomodyneLO", (0, 1, 2), lo=[1.0, 0.0]), ShapeError, "2 mode"),
            (lambda: op("R", True, theta=0.1), InputError, "integers"),
            (lambda: op("R", 0.0, theta=0.1), InputError, "integers"),
        ],
    )
    def test_validation(self, call, exc, match):
        """Unknown names and parameters, missing or out-of-range values, wrong types, wrong or repeated modes and wrong
        matrix sizes raise the stated error with a message naming the cause."""
        with pytest.raises(exc, match=match):
            call()

    def test_arrays_are_frozen_copies(self):
        """An array parameter is copied at construction and cannot be modified afterwards."""
        U = np.eye(2, dtype=complex)
        o = op("Interferometer", (0, 1), U=U)
        U[0, 0] = 5
        assert o.params["U"][0, 0] == 1
        with pytest.raises(ValueError):
            o.params["U"][0, 0] = 2

    def test_bind_validates(self):
        """Binding a free parameter gives the value, and a bound value out of range raises InputError naming the
        parameter."""
        o = op("Loss", 0, eta=Parameter("t"))
        assert o.free_parameters == {"t"}
        assert o.bind({"t": 0.5}).params["eta"] == 0.5
        with pytest.raises(InputError, match="eta"):
            o.bind({"t": 2.0})


# ------------------------------------------------------------------------------- programs
class TestProgram:
    def test_composition_is_immutable_and_ordered(self):
        """program >> op returns a new program and leaves the original unchanged; ops, lists and programs are appended
        in time order."""
        p = Program(2)
        q = p >> op("S", 0, r=0.3)
        r = q >> Program(2, [op("BS", (0, 1), theta=0.4)])
        assert len(p) == 0 and len(q) == 1 and [o.name for o in r] == ["S", "BS"]
        assert (q >> [op("R", 1, theta=0.1), op("F", 0)]).ops[-1].name == "F"

    def test_modes(self):
        """Modes can be named and described; an unknown name, a repeated name and zero modes raise InputError."""
        p = Program(["signal", Mode("idler", "the other arm")])
        assert p.mode_index("idler") == 1 and p.modes[1].description == "the other arm"
        with pytest.raises(InputError):
            p.mode_index("pump")
        with pytest.raises(InputError):
            Program(["a", "a"])
        with pytest.raises(InputError):
            Program(0)

    def test_measured_modes_and_reuse(self):
        """A measured mode can be used again only after a preparation; acting on a measured mode or on a mode outside
        the register raises InputError."""
        p = Program(2) >> op("Homodyne", 0) >> op("Vacuum", 0) >> op("S", 0, r=0.1) >> op("Heterodyne", 1)
        assert p.measured_modes == (1,)
        with pytest.raises(InputError, match="measured mode"):
            p >> op("BS", (0, 1), theta=0.1)
        with pytest.raises(InputError, match="has 2"):
            p >> op("R", 2, theta=0.1)

    def test_gaussianity(self):
        """A program of Gaussian operations is Gaussian; one with a Kerr gate is not."""
        assert (Program(1) >> op("S", 0, r=0.1)).is_gaussian
        assert not (Program(1) >> op("Kerr", 0, kappa=0.1)).is_gaussian

    def test_bind(self):
        """Free parameters are listed, a name used twice is bound in both places, the original stays unbound, and an
        unknown name raises InputError."""
        p = Program(2) >> op("S", 0, r=Parameter("r")) >> op("BS", (0, 1), theta=Parameter("t"), phi=Parameter("r"))
        assert p.parameters == {"r", "t"} and not p.is_bound
        b = p.bind({"r": 0.2}, t=0.4)
        assert b.is_bound and b.ops[1].params["phi"] == 0.2 and p.parameters == {"r", "t"}
        with pytest.raises(InputError, match="no free parameter"):
            p.bind(x=1.0)

    @SETTINGS
    @given(p=programs())
    def test_json_round_trip(self, p):
        """A random program written to JSON, compact or indented, and read back is equal to the original, free
        parameters included; the schema name is written."""
        text = p.to_json()
        assert json.loads(text)["schema"] == SCHEMA
        q = Program.from_json(text)
        assert q == p and q.parameters == p.parameters
        assert Program.from_json(p.to_json(indent=None)) == p

    def test_json_rejects(self):
        """An unknown schema, an unknown operation, text that is not JSON and an undecodable value raise InputError
        naming the problem."""
        good = (Program(1) >> op("R", 0, theta=0.1)).to_dict()
        with pytest.raises(InputError, match="schema"):
            Program.from_dict({**good, "schema": "other/9"})
        bad = json.loads(json.dumps(good))
        bad["ops"][0]["name"] = "Teleport"
        with pytest.raises(InputError, match="unknown name"):
            Program.from_dict(bad)
        with pytest.raises(InputError, match="JSON"):
            Program.from_json("{not json")
        bad = json.loads(json.dumps(good))
        bad["ops"][0]["params"]["theta"] = {"weird": 1}
        with pytest.raises(InputError, match="decode"):
            Program.from_dict(bad)

    def test_json_rejects_malformed_structure(self):
        """A program that is not an object, or whose modes or operations are missing, of the wrong type or incomplete,
        raises InputError naming the place instead of a KeyError or TypeError."""
        good = (Program(1) >> op("R", 0, theta=0.1)).to_dict()
        cases = [
            ([1], "JSON object"),
            ({"schema": SCHEMA}, "'modes'"),
            ({**good, "modes": ["a"]}, "'modes'"),
            ({**good, "modes": [{"description": "no name"}]}, "mode 0: missing 'name'"),
            ({**good, "ops": [{"name": "R", "params": {"theta": 0.1}}]}, "operation 0: missing 'modes'"),
            ({**good, "ops": [{"name": "R", "modes": [0], "params": [0.1]}]}, "'params' has the wrong type"),
            ({**good, "ops": [{"name": 3, "modes": [0]}]}, "'name' has the wrong type"),
            ({**good, "name": 5}, "'name' has the wrong type"),
        ]
        for data, message in cases:
            with pytest.raises(InputError, match=message):
                Program.from_dict(data)

    def test_schema_1_is_still_read(self):
        """A program written by hand in schema qassian.ir/1 (no labels, no expressions) is read, and written back as
        /2."""
        text = (
            '{"schema": "qassian.ir/1", "name": "old", "modes": [{"name": "a", "description": ""}],'
            ' "ops": [{"name": "S", "modes": [0], "params": {"r": 0.3, "phi": 0.0}},'
            ' {"name": "Homodyne", "modes": [0], "params": {"phi": 0.5, "efficiency": 1.0, "electronic": 0.0,'
            ' "outcome": 0.2}}]}'
        )
        p = Program.from_json(text)
        assert p == Program(["a"], [op("S", 0, r=0.3), op("Homodyne", 0, phi=0.5, outcome=0.2)], name="old")
        assert p.to_dict()["schema"] == SCHEMA == "qassian.ir/2"

    def test_provenance_survives_json(self):
        """The component label of an operation, used by the noise ledger, is kept through JSON."""
        p = Program(1) >> op("Loss", 0, eta=0.9, component="detector", noise_kind="loss")
        assert Program.from_json(p.to_json()).ops[0].component == "detector"

    def test_not_an_op(self):
        """A program built from something that is not an Op raises InputError."""
        with pytest.raises(InputError, match="not an Op"):
            Program(1, ["S"])  # type: ignore[list-item]

    def test_repr(self):
        """The printed form shows the name, the number of modes and operations, and the free parameters."""
        assert repr(Program(2, name="x") >> op("S", 0, r=Parameter("a"))) == "Program 'x'(modes=2, ops=1, free=['a'])"


class TestOpValidationAndEquality:
    """Audit S00-S11: every validation branch of the registry and every way two ops can differ."""

    @pytest.mark.parametrize("name", ["1a", "a-b", ""])
    def test_parameter_name_must_be_an_identifier(self, name):
        """A free parameter is bound by keyword, so its name must be usable as one."""
        with pytest.raises(InputError, match="identifier"):
            Parameter(name)
        assert repr(Parameter("theta_1")) == "Parameter('theta_1')"

    @pytest.mark.parametrize(
        ("call", "match"),
        [
            (lambda: op("D", 0, alpha="a"), "must be a number, got str"),
            (lambda: op("Interferometer", (0, 1), U=np.ones((2, 3))), r"square matrix, got shape \(2, 3\)"),
            (lambda: op("Interferometer", (0, 1), U=np.array([[1.0, np.nan], [0.0, 1.0]])), "non-finite"),
        ],
    )
    def test_parameter_checks_say_what_was_received(self, call, match):
        """Wrong type, wrong shape and non-finite entries each raise InputError naming the value."""
        with pytest.raises(InputError, match=match):
            call()

    def test_numpy_scalars_are_stored_as_python_numbers(self):
        """NumPy scalars are frozen to the built-in types, so JSON and equality do not depend on dtype."""
        n = op("Fock", 0, n=np.int64(2)).params["n"]
        theta = op("R", 0, theta=np.float32(0.5)).params["theta"]
        assert type(n) is int and n == 2
        assert type(theta) is float and theta == 0.5

    def test_ops_differ_by_modes_scalars_or_arrays(self):
        """Equality compares name, modes, provenance and every parameter (arrays element-wise)."""
        r = op("R", 0, theta=0.1)
        assert r == op("R", 0, theta=0.1)
        assert r != op("R", 1, theta=0.1)
        assert r != op("R", 0, theta=0.2)
        assert r != op("R", 0, theta=0.1, component="shaper")
        assert r.__eq__("R") is NotImplemented
        u1, u2 = np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]])
        assert op("Interferometer", (0, 1), U=u1) == op("Interferometer", (0, 1), U=u1.copy())
        assert op("Interferometer", (0, 1), U=u1) != op("Interferometer", (0, 1), U=u2)


class TestProgramValidationAndEquality:
    """Audit S00-S11: the remaining construction errors and comparisons of a program."""

    def test_empty_register_is_refused(self):
        """A program needs at least one mode, given as a count or as names."""
        with pytest.raises(InputError, match="at least one mode"):
            Program([])

    def test_composition_needs_equal_registers(self):
        """``a >> b`` joins programs on the same register; the message gives both sizes."""
        with pytest.raises(InputError, match="1 and 2 modes"):
            Program(1) >> Program(2)

    def test_name_and_comparison(self):
        """The label is kept and takes part in equality; other types are not equal."""
        p = Program(1, name="probe")
        assert p.name == "probe"
        assert p == Program(1, name="probe") and p != Program(1)
        assert p.__eq__(3) is NotImplemented


# ------------------------------------------------------------------------------- expressions of outcomes
class TestExpressions:
    def test_arithmetic_against_hand_values(self):
        """Sums, products, powers, negation and division of references evaluate to the values computed by hand
        at a = 0.7, b = −1.3, h.x = 0.4."""
        a, b, hx = ref("a"), ref("b"), ref("h", "x")
        values = {Ref("a"): 0.7, Ref("b"): -1.3, Ref("h", "x"): 0.4}
        cases = [
            (2 * a + 1, 2.4),
            ((2 * a + 1) ** 2, 2.4**2),
            ((a - b) * (a + b), 0.7**2 - 1.3**2),
            (1 - a / 2 + 3 * a * b * hx, 1 - 0.35 + 3 * 0.7 * -1.3 * 0.4),
            (-(a**3) + 0.5, -(0.7**3) + 0.5),
            (a**0, 1.0),
        ]
        for poly, expected in cases:
            assert poly.evaluate(values) == pytest.approx(expected, rel=1e-14)

    def test_structure(self):
        """Like terms are collected and zero terms dropped; degree, affinity, references and the constant term are
        read from the terms; printing lists the terms in order; equal polynomials hash alike and a polynomial is
        never equal to a number."""
        a, b = ref("a"), ref("b")
        p = (a + b) ** 2 - a * a - b * b  # = 2ab
        assert p == 2 * a * b and p.degree == 2 and not p.is_affine
        assert p.refs == {Ref("a"), Ref("b")}
        assert (a - a + 3).refs == frozenset() and (a - a + 3).constant == 3.0 and (a - a + 3).degree == 0
        assert (0.5 - 2 * a).is_affine and str(0.5 - 2 * a) == "0.5 - 2*a"
        assert str(ref("h", "p") ** 2) == "h.p^2" and str(a - a) == "0"
        assert str(1 - a) == "1 - a" and repr(1 - a) == "Poly(1 - a)"
        assert (1 - a).terms == (((), 1.0), (((Ref("a"), 1),), -1.0))
        assert hash(a + b) == hash(b + a) and (a == 1.0) is False

    @SETTINGS
    @given(poly=polynomials(), b=st.floats(-2, 2), c=st.floats(-2, 2))
    def test_substitute_is_composition(self, poly, b, c):
        """Replacing ``a`` by ``1 + 2c`` and ``b`` by the number ``b``: the result evaluated at ``c`` equals the
        original evaluated at ``a = 1 + 2c``; an outcome without a replacement is kept."""
        sub = poly.substitute({Ref("a"): 1 + 2 * ref("c"), Ref("b"): b})
        assert sub.refs <= {Ref("c")}
        expected = poly.evaluate({Ref("a"): 1 + 2 * c, Ref("b"): b})
        assert sub.evaluate({Ref("c"): c}) == pytest.approx(expected, rel=1e-12, abs=1e-12)
        assert poly.substitute({}) == poly and (ref("a") * ref("d")).substitute({Ref("a"): 2.0}) == 2 * ref("d")

    @SETTINGS
    @given(poly=polynomials(), a=st.floats(-2, 2), b=st.floats(-2, 2))
    def test_json_round_trip(self, poly, a, b):
        """A random polynomial written to JSON and read back is equal to the original and has the same value."""
        back = Poly.from_json(json.loads(json.dumps(poly.to_json())))
        assert back == poly
        values = {Ref("a"): a, Ref("b"): b}
        assert back.evaluate(values) == poly.evaluate(values)

    @pytest.mark.parametrize(
        ("call", "match"),
        [
            (lambda: ref("a") + 1j, "real number"),
            (lambda: ref("a") * True, "real number"),
            (lambda: ref("a") + math.nan, "finite"),
            (lambda: ref("a") ** -1, "non-negative integer"),
            (lambda: ref("a") ** 0.5, "non-negative integer"),
            (lambda: ref("a") / 0, "zero"),
            (lambda: ref("1a"), "identifier"),
            (lambda: ref("h", "q"), "quadrature"),
            (lambda: ref("a").evaluate({}), "no value"),
            (lambda: Poly.from_json([[1.0, [["a", "", "two"]]]]), "decode"),
            (lambda: Poly({((Ref("a"), 0),): 1.0}), "positive power"),
        ],
    )
    def test_invalid(self, call, match):
        """Complex, boolean and non-finite numbers, negative or fractional powers, division by zero, bad labels and
        quadratures, missing values and undecodable JSON raise InputError naming the problem."""
        with pytest.raises(InputError, match=match):
            call()


class TestFreeExpressions:
    """Expressions of free parameters (Q5): a constant plus a linear combination, checked against the same arithmetic on
    the numbers bound to the parameters."""

    @SETTINGS
    @given(
        a=st.floats(-3, 3), b=st.floats(-3, 3), c=st.floats(-3, 3), d=st.floats(0.1, 3), t=st.floats(-3, 3),
        u=st.floats(-3, 3),
    )  # fmt: skip
    def test_arithmetic_is_that_of_the_bound_numbers(self, a, b, c, d, t, u):
        """Sums, differences, products and quotients by numbers, then binding, equal the same operations on floats
        (round-off of a few operations on numbers below 100: 1e-12)."""

        def expression(x, y):
            return c - (a * x - y / d) * b + (x - 2.0) - (-y)

        free = expression(Parameter("x"), Parameter("y"))
        value = free.bind({"x": t, "y": u}) if isinstance(free, (Affine, Parameter)) else free
        assert value == pytest.approx(expression(t, u), rel=0, abs=1e-12)

    def test_simplest_form(self):
        """Parameters that cancel leave a number, a lone parameter is itself, equal expressions are equal whatever the
        order, and a NumPy number on the left works as on the right."""
        x, y = Parameter("x"), Parameter("y")
        assert x - x == 0.0 and isinstance(x - x, float)
        assert (x + y) - y == x and x * -1 * -1 == x and (2 * x + 1) / 2 - 0.5 == x
        assert 1 + x - 2 * y == -2 * y + x + 1 and hash(x + y) == hash(y + x)
        assert np.float64(2.0) * x == x * 2 and np.float64(2.0) - x == 2 - x
        assert (x - 2 * y).names == {"x", "y"}

    def test_partial_binding_and_renaming(self):
        """Binding some parameters leaves the others free, and a parameter can be replaced by an expression."""
        x, y = Parameter("x"), Parameter("y")
        assert (2 * x + y + 1).bind({"x": 0.5}) == y + 2
        assert (2 * x + y).bind({"y": -2 * x}) == 0.0
        o = op("qRZ", 0, theta=-x / 2 + y)
        assert o.free_parameters == {"x", "y"} and o.bind({"x": 2.0}).params["theta"] == y - 1
        assert o.bind({"x": 2.0, "y": 1.5}).params["theta"] == 0.5

    def test_text(self):
        """An expression is written with its terms sorted by name, then its constant, in the number format asked."""
        x, y = Parameter("x"), Parameter("y")
        assert str(1.5 - x / 2 + y) == "-0.5*x + y + 1.5" and repr(y - x) == "Affine(-x + y)"
        assert f"{x / 3 - 0.12345:.2g}" == "0.33*x - 0.12" and f"{x:.3g}" == str(x) == "x"

    def test_json_round_trip(self):
        """A program whose angles are expressions is the same after JSON, and its expressions are data."""
        x, y = Parameter("x"), Parameter("y")
        p = Program(1) >> op("qRZ", 0, theta=0.5 * x - y + 0.25) >> op("qRX", 0, theta=x)
        assert Program.from_json(p.to_json()) == p and p.parameters == {"x", "y"}
        assert p.to_dict()["ops"][0]["params"]["theta"] == {
            "affine": {"terms": {"x": 0.5, "y": -1.0}, "constant": 0.25}
        }
        assert free_from_json({"re": 1.0}) is None

    @pytest.mark.parametrize(
        "call, match",
        [
            (lambda: Parameter("x") / 0, "division of an expression by zero"),
            (lambda: Parameter("x") + "y", "a number combined with a parameter must be a real number"),
            (lambda: Parameter("x") * Parameter("y"), "a number combined with a parameter"),
            (lambda: Parameter("x") - np.inf, "finite"),
            (lambda: Parameter("x") + ref("m"), "a number combined with a parameter"),
            (lambda: ref("m") * Parameter("x"), "a number in an expression"),
            (lambda: (Parameter("x") + 1).bind({"x": 1j}), "x must be a real number"),
            (lambda: free_from_json({"affine": {"terms": {"x": 1.0}}}), "needs 'terms' and 'constant'"),
            (lambda: free_from_json({"affine": {"terms": {"1x": 1.0}, "constant": 0}}), "identifier"),
            (lambda: free_from_json({"affine": {"terms": {"x": "a"}, "constant": 0}}), "a coefficient"),
            (lambda: op("X", 0, s=Parameter("x") + 1).bind({"x": np.inf}), "x must be a finite real number"),
        ],
    )  # fmt: skip
    def test_invalid(self, call, match):
        """Division by zero, a product of parameters, a mix with outcomes, a value that is not a real number and
        malformed JSON raise InputError saying what was received."""
        with pytest.raises(InputError, match=match):
            call()


class TestFeedforwardPrograms:
    def test_references_and_properties(self):
        """References to earlier labelled outcomes are accepted; the program lists its labels, says it has
        feed-forward, and whether all of it is affine and acts through X and Z."""
        base = Program(3) >> op("Homodyne", 0, label="m", outcome=0.1) >> op("Heterodyne", 1, label="h", outcome=0.2j)
        affine = base >> op("X", 2, s=0.5 * ref("m") + ref("h", "x")) >> op("Z", 2, t=-ref("h", "p"))
        assert affine.labels == ("m", "h") and affine.has_feedforward and affine.feedforward_is_affine
        assert not (affine >> op("R", 2, theta=ref("m"))).feedforward_is_affine  # a rotation, not a shift
        assert not (affine >> op("X", 2, s=ref("m") ** 2)).feedforward_is_affine  # quadratic
        assert not base.has_feedforward and base.feedforward_is_affine
        adaptive = base >> op("Homodyne", 2, phi=0.3 * ref("m"), label="last")
        assert adaptive.labels == ("m", "h", "last")

    def test_constant_expressions_are_numbers(self):
        """An expression whose terms cancel is stored as its value, so the operation has no reference."""
        o = op("R", 0, theta=ref("m") - ref("m") + 0.3)
        assert o.params["theta"] == 0.3 and not o.references

    def test_resolution_is_validated(self):
        """Resolving an expression to a value that is not finite raises InputError naming the parameter, or saying
        that the expression overflows."""
        o = op("X", 0, s=ref("m") ** 3)
        assert o.resolve({Ref("m"): 2.0}).params["s"] == 8.0
        with pytest.raises(InputError, match="'s'"):
            op("X", 0, s=ref("m") + ref("n")).resolve({Ref("m"): 1e308, Ref("n"): 1e308})  # the sum is inf
        with pytest.raises(InputError, match="overflows"):
            o.resolve({Ref("m"): 1e200})  # the power raises OverflowError

    @pytest.mark.parametrize(
        ("build", "match"),
        [
            (lambda: Program(2) >> op("X", 1, s=ref("m")) >> op("Homodyne", 0, label="m"), "no earlier measurement"),
            (lambda: Program(2) >> op("X", 1, s=ref("nobody")), "no earlier measurement"),
            (lambda: Program(2) >> op("Homodyne", 0, label="m") >> op("Homodyne", 1, label="m"), "already used"),
            (lambda: Program(2) >> op("Heterodyne", 0, label="h") >> op("X", 1, s=ref("h")), "ref\\(label, 'x'\\)"),
            (lambda: Program(2) >> op("Homodyne", 0, label="m") >> op("X", 1, s=ref("m", "x")), "without a quadrature"),
            (lambda: op("Homodyne", 0, phi=ref("m"), label="m"), None),  # allowed alone; refused in a program below
            (lambda: Program(1) >> op("Homodyne", 0, phi=ref("m"), label="m"), "no earlier measurement"),
            (lambda: op("D", 0, alpha=ref("m")), "cannot depend on measurement outcomes"),
            (lambda: op("Loss", 0, eta=ref("m")), "cannot depend"),
            (lambda: op("Squeezed", 0, r=ref("m")), "cannot depend"),
            (lambda: op("Homodyne", 0, efficiency=ref("m")), "those of Homodyne that may: \\['phi'\\]"),
            (lambda: op("R", 0, theta=0.1, label="m"), "only a measurement has a label"),
            (lambda: op("Homodyne", 0, label="not ok"), "identifier"),
        ],
    )
    def test_invalid(self, build, match):
        """References to later or unknown outcomes, repeated labels, a heterodyne outcome without its quadrature or
        another one with a quadrature, expressions in parameters that cannot be controlled, and labels on
        operations that are not measurements raise InputError naming the problem."""
        if match is None:
            build()
            return
        with pytest.raises(InputError, match=match):
            build()

    def test_json_keeps_labels_and_expressions(self):
        """Labels and expressions are written as schema /2 and read back equal."""
        p = (
            Program(2)
            >> op("S2", (0, 1), r=0.4)
            >> op("Homodyne", 0, label="m", outcome=0.3)
            >> op("X", 1, s=1.5 * ref("m") - 0.2)
            >> op("Homodyne", 1, phi=ref("m") ** 2, label="final")
        )
        data = json.loads(p.to_json())
        assert data["schema"] == "qassian.ir/2" and data["ops"][1]["label"] == "m"
        assert "poly" in data["ops"][2]["params"]["s"]
        assert Program.from_dict(data) == p
