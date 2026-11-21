"""Contract: S14 graph states against MrMustard 0.7.3 and The Walrus.

Neither library has Gaussian graphs, graph rules or witnesses (those are checked in
``tests/test_graphs.py`` against the Fock oracle and closed forms). Both build the *states*:

* MrMustard prepares ``SqueezedVacuum(r, φ = π)`` on each node (squeezed in ``p``, same angle
  convention as qassian) and applies ``CZgate(s)`` along each edge (``exp(i s q_a q_b)``, ħ-free); its
  covariance, divided by ħ = 2, must equal :func:`canonical_graph_state`'s.
* The Walrus provides ``symplectic.squeezing`` and ``symplectic.interferometer`` (same matrices as
  qassian, ``tests/contract/test_contract_thewalrus_gaussian.py``); squeezers then the cluster
  interferometer applied to the vacuum ``ħ/2 I`` must give :func:`interferometer_graph_state`'s
  covariance times ħ = 2.

Tolerance: products of a few matrices of norm up to ``e^{2r}``: 1e-11 relative to the largest
covariance entry (the same as the other contract tests of states).
"""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest
from harness import HBAR_REF, assert_same, from_ref, mrmustard
from hypothesis import given, settings
from hypothesis import strategies as st

from qassian.mbqc import graph_states, graphs

FAST = settings(max_examples=15, deadline=None)
GRAPHS = [graphs.line(3), graphs.ring(4), graphs.star(4), graphs.grid(2, 3), graphs.complete(4, 0.6)]


@pytest.mark.mrmustard
@FAST
@given(index=st.integers(0, len(GRAPHS) - 1), r=st.floats(0.1, 1.2), scale=st.floats(-1.5, 1.5))
def test_canonical_cluster_state_against_mrmustard(index, r, scale):
    """p-squeezed vacua and a CZgate per edge, run by MrMustard, give the covariance of canonical_graph_state for the
    same graph with all weights multiplied by a random scale."""
    A = scale * GRAPHS[index].adjacency
    n = A.shape[0]
    initial = [["SqueezedVacuum", {"r": r, "phi": math.pi}] for _ in range(n)]
    gates = [["CZgate", {"s": A[j, k]}, [j, k]] for j in range(n) for k in range(j + 1, n) if A[j, k] != 0]
    result = mrmustard()("run_circuit", initial=initial, ops=gates)
    mean, cov = from_ref(result["means"], result["cov"])
    ours = graph_states.canonical_graph_state(A, r)
    tol = 1e-11 * max(1.0, float(np.abs(ours.cov).max()))
    assert_same(cov, ours.cov, tol, "cov")
    assert_same(mean, ours.mean, tol, "mean")


@pytest.mark.thewalrus
@pytest.mark.parametrize("index", range(len(GRAPHS)))
def test_interferometer_cluster_state_against_the_walrus(index):
    """Squeezers then the cluster interferometer, built with thewalrus.symplectic and applied to its vacuum, give the
    covariance of interferometer_graph_state times hbar = 2."""
    pytest.importorskip("thewalrus")
    tws = importlib.import_module("thewalrus.symplectic")
    A, r = GRAPHS[index], 0.8
    n = A.num_nodes
    L = graph_states.cluster_interferometer(A)
    S = tws.interferometer(L) @ tws.squeezing(np.full(n, r), np.full(n, math.pi))
    cov_ref = S @ (HBAR_REF / 2 * np.eye(2 * n)) @ S.T
    ours = graph_states.interferometer_graph_state(A, r)
    assert_same(HBAR_REF * ours.cov, cov_ref, 1e-11 * float(np.abs(cov_ref).max()), "cov")
