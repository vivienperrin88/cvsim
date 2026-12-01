"""qassian.experiments (S18): seeded samplers and parameter sweeps.

Independent references:

* **Statistics at 5σ**: the samplers' draws (10 000 per check) against the moments of the uniform
  distributions they sample (mean ``(a + b)/2``, variance ``(b − a)²/12``) and the requested
  probability of a two-mode gate; the standard error of a mean of ``N`` draws is ``σ/√N``.
* **NumPy's documented seeding**: generator ``k`` of a sweep is ``default_rng(SeedSequence(seed).spawn(N)[k])``,
  rebuilt here by hand; a sweep's rows are reproduced from the seed alone, in any order.
* **Exact round trips**: JSON keeps every float bit for bit; the data frame has the same values.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qassian.core import conventions as cv
from qassian.errors import InputError
from qassian.experiments import Sweep, measurement_settings, random_circuit, squeezings, sweep
from qassian.mbqc import Circuit

N = 10_000


# ----------------------------------------------------------------------------- samplers
def test_measurement_settings_are_uniform_in_their_intervals():
    """α in (−0.3, 0.7) and β in (−0.5, 0.5): every draw inside, means and variances of 10 000 nodes at 5σ."""
    s = measurement_settings(np.random.default_rng(1), range(N), alpha=(-0.3, 0.7), beta=(-0.5, 0.5))
    a = np.array([v[0] for v in s.values()])
    b = np.array([v[1] for v in s.values()])
    assert a.min() >= -0.3 and a.max() <= 0.7 and b.min() >= -0.5 and b.max() <= 0.5
    for x, (lo, hi) in ((a, (-0.3, 0.7)), (b, (-0.5, 0.5))):
        sigma = (hi - lo) / math.sqrt(12)
        assert abs(x.mean() - (lo + hi) / 2) < 5 * sigma / math.sqrt(N)
        # the variance of a uniform sample has standard error σ² √(4/(5N)) (fourth moment 9σ⁴/5)
        assert abs(x.var() - sigma**2) < 5 * sigma**2 * math.sqrt(4 / (5 * N))
    assert measurement_settings(np.random.default_rng(1), [3], alpha=(0.2, 0.2), beta=(0.0, 0.0)) == {3: (0.2, 0.0)}


def test_squeezings_are_uniform_in_decibels():
    """Squeezings uniform in (5, 15) dB: converted back to dB they lie in the interval with mean 10 dB at 5σ."""
    r = squeezings(np.random.default_rng(2), range(N), db=(5.0, 15.0))
    db = cv.db_from_r(np.array(list(r.values())))
    assert db.min() >= 5.0 - 1e-12 and db.max() <= 15.0 + 1e-12
    assert abs(db.mean() - 10.0) < 5 * (10 / math.sqrt(12)) / math.sqrt(N)


def test_random_circuit():
    """1000 gates on three modes with probability 0.3 of a two-mode gate: a valid circuit of the gate set, the fraction
    of two-mode gates at 5σ of 0.3; one mode gives only single-mode gates; the same seed gives the same circuit."""
    c = random_circuit(np.random.default_rng(3), 3, 1000, two_mode=0.3)
    assert isinstance(c, Circuit) and len(c) == 1000
    fraction = sum(len(g.modes) == 2 for g in c) / 1000
    assert abs(fraction - 0.3) < 5 * math.sqrt(0.3 * 0.7 / 1000)
    assert all(len(g.modes) == 1 for g in random_circuit(np.random.default_rng(3), 1, 50))
    assert random_circuit(np.random.default_rng(4), 2, 20) == random_circuit(np.random.default_rng(4), 2, 20)
    assert {g.name for g in c} == {"R", "S", "P", "F", "D", "CZ", "CX", "BS"}


def test_sampler_errors():
    """Reversed or non-finite intervals, negative decibels and bad counts raise InputError naming the problem."""
    rng = np.random.default_rng(0)
    cases = [
        (lambda: measurement_settings(rng, [0], alpha=(1.0, 0.0)), "alpha"),
        (lambda: measurement_settings(rng, [0], beta=(0.0, math.inf)), "beta"),
        (lambda: squeezings(rng, [0], db=(-1.0, 3.0)), ">= 0"),
        (lambda: random_circuit(rng, 0, 3), "num_modes"),
        (lambda: random_circuit(rng, 2, -1), "num_gates"),
        (lambda: random_circuit(rng, 2, 3, two_mode=1.5), "probability"),
    ]
    for call, match in cases:
        with pytest.raises(InputError, match=match):
            call()


# ----------------------------------------------------------------------------- sweeps
def trial(rng: np.random.Generator, r: float, n: int) -> dict:
    """A trial with randomness and deterministic results."""
    return {"x": float(rng.normal()), "product": r * n, "label": f"n{n}"}


def test_sweep_rows_and_grid_order():
    """Two values of ``r`` and three of ``n``, two repeats: 12 rows, ``n`` varying fastest after the repeats, trial
    indices in order, deterministic results computed from the parameters."""
    s = sweep(trial, {"r": [1.0, 2.0], "n": [1, 2, 3]}, seed=5, repeats=2)
    assert len(s) == 12 and s.columns == ("r", "n", "trial", "repeat", "x", "product", "label")
    first = [(row["r"], row["n"], row["repeat"]) for row in s.rows[:4]]
    assert first == [(1.0, 1, 0), (1.0, 1, 1), (1.0, 2, 0), (1.0, 2, 1)]
    assert list(s.column("trial")) == list(range(12))
    assert np.array_equal(s.column("product"), s.column("r") * s.column("n"))


def test_sweep_generators_are_numpys_spawned_streams():
    """Trial ``k`` received ``default_rng(SeedSequence(5).spawn(12)[k])``: rebuilt by hand, by ``generator(k)``; the
    same seed gives the same rows, a longer grid the same first rows, and another seed other rows."""
    s = sweep(trial, {"r": [1.0, 2.0], "n": [1, 2, 3]}, seed=5, repeats=2)
    children = np.random.SeedSequence(5).spawn(12)
    for k in range(12):
        assert s.rows[k]["x"] == np.random.default_rng(children[k]).normal() == s.generator(k).normal()
    assert sweep(trial, {"r": [1.0, 2.0], "n": [1, 2, 3]}, seed=5, repeats=2) == s
    # child k has spawn key (k,): its stream depends on the seed and k, not on the number of trials
    longer = sweep(trial, {"r": [1.0, 2.0, 3.0], "n": [1, 2, 3]}, seed=5, repeats=2)
    assert longer.column("x")[:12].tolist() == s.column("x").tolist()
    other = sweep(trial, {"r": [1.0, 2.0], "n": [1, 2, 3]}, seed=6, repeats=2)
    assert other.column("x").tolist() != s.column("x").tolist()


def test_sweep_draws_are_independent_standard_normals():
    """2000 trials of one standard normal each: mean and variance at 5σ, and the correlation of consecutive trials at
    5σ of zero (standard error ``1/√N``)."""
    s = sweep(lambda rng, k: {"x": float(rng.normal())}, {"k": [0]}, seed=11, repeats=2000)
    x = s.column("x")
    assert abs(x.mean()) < 5 / math.sqrt(len(x)) and abs(x.var() - 1) < 5 * math.sqrt(2 / len(x))
    assert abs(np.corrcoef(x[:-1], x[1:])[0, 1]) < 5 / math.sqrt(len(x))


def test_sweep_json_and_pandas():
    """JSON gives back the same sweep, floats bit for bit; ``where`` selects rows; the data frame has the same columns
    and values."""
    s = sweep(trial, {"r": [0.1, 1 / 3], "n": [1, 2]}, seed=1)
    back = Sweep.from_json(s.to_json())
    assert back == s and back.column("x").tolist() == s.column("x").tolist()
    assert len(s.where(n=2)) == 2 and set(s.where(n=2).column("r")) == {0.1, 1 / 3}
    frame = s.to_pandas()
    assert list(frame.columns) == list(s.columns) and frame["x"].tolist() == s.column("x").tolist()


def test_sweep_errors():
    """Bad seeds and repeats, an empty grid entry, a reserved name, a result named like a parameter, a non-finite or
    non-plain result, a missing column, a trial out of range and a foreign JSON document raise InputError."""
    ok = {"r": [1.0]}
    cases = [
        (lambda: sweep(trial, ok, seed=-1), "seed"),
        (lambda: sweep(trial, ok, seed=0, repeats=0), "repeats"),
        (lambda: sweep(trial, {"r": []}, seed=0), "at least one value"),
        (lambda: sweep(trial, {"trial": [1]}, seed=0), "cannot be named"),
        (lambda: sweep(lambda rng, r: {"r": 1.0}, ok, seed=0), "cannot be named"),
        (lambda: sweep(lambda rng, r: {"y": math.nan}, ok, seed=0), "finite"),
        (lambda: sweep(lambda rng, r: {"y": [1, 2]}, ok, seed=0), "number, a string or a boolean"),
        (lambda: sweep(lambda rng, r: {"y": 1.0}, ok, seed=0).column("z"), "no column"),
        (lambda: sweep(lambda rng, r: {"y": 1.0}, ok, seed=0).generator(1), "trial"),
        (lambda: Sweep.from_json('{"schema": "other"}'), "qassian.sweep/1"),
        (lambda: Sweep.from_json("not json"), "not JSON"),
    ]
    for call, match in cases:
        with pytest.raises(InputError, match=match):
            call()
    assert sweep(lambda rng, r: {"ok": True, "n": np.int64(3)}, ok, seed=0).rows[0]["ok"] is True
