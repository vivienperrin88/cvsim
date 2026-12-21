# Equivalence report: qassian against qttlind, The Walrus, MrMustard, qlustrix and graphix

Updated every session (CONTRIBUTING.md, "Reference baselines"); state after S17.

qassian is compared with five independent implementations:

* **qttlind** (same repository, marker `qttlind`): the second Gaussian engine of decision D2,
  same conventions, number for number.
* **The Walrus 0.22** (marker `thewalrus`, extra `compare`, ħ = 2): the reference for Gaussian
  quantum optics; also the basis of Strawberry Fields.
* **MrMustard 0.7.3** (marker `mrmustard`, own environment built by
  `tools/setup_reference_envs.sh`, ħ = 2): reached through `tests/reference/mrmustard_bridge.py`,
  because it pins NumPy < 2.
* **qlustrix** (main commit `11fac38`, marker `qlustrix`, own environment with MrMustard 1.0.0a1,
  ħ = 1): CV measurement patterns. It is GPL-3.0, so it runs only as a separate process through
  `tests/reference/qlustrix_bridge.py`, which uses its public API; none of its source is read into
  qassian (decision D13; `tests/test_guards.py` checks that nothing else imports it).
* **graphix 0.4.1** (marker `graphix`, extra `compare`, Apache-2.0): qubit open graphs and flows
  (S16: causal flow and g-flow on unweighted graphs); the qubit engine (Q1–Q7) compares with more of it.

When two of them disagree, the Fock oracle (`qassian.reference`) or a closed form decides. A
confirmed upstream error is kept as an `xfail(strict=True)` test naming it, so that a fix upstream
is noticed. Tolerances: `EXACT` = 1e-14 (closed-form matrices); `ROUNDOFF` = 1e-12 relative to the
largest covariance entry; densities and figures of merit 1e-8 to 1e-11 relative, as stated in
each test. Inputs are hand-picked cases plus Hypothesis-generated states on 1–4 modes, pure and
mixed, squeezed up to `r = 1` per mode.

## Convention map

| Quantity | qassian (ħ = 1) | The Walrus, MrMustard (ħ = 2) |
| --- | --- | --- |
| Moments | `d`, `V`; vacuum `V = I/2` | `√2 d`, `2V`; vacuum `V = I` |
| Ordering, `Ω` | xxpp, `[[0, I], [−I, 0]]` | same |
| `R(θ)`, `S(r, φ)`, `BS(θ, φ)`, `P(s)`, `CZ`, `CX`, interferometer | as in CONVENTIONS.md | identical matrices |
| Two-mode squeezing `S2(r, φ)` | `exp(z̄ab − z a†b†)` | `S2(r, φ + π)` in qassian's convention |
| Displacement | `α`, `d = √2 (Re α, Im α)` | MrMustard `Dgate(x, y)`, `Coherent(x, y)`: `α = x + iy` |
| Additive noise | `Y` | MrMustard `noise_Y(n)`: `Y = n ħ/2` (so `n = 2Y` in qassian units) |
| Log-negativity | bits | The Walrus: nats; MrMustard: bits |
| Fidelity | squared Uhlmann | same in both |
| Homodyne outcome | `x_φ` (ħ = 1) | MrMustard `Homodyne(result)`: `√ħ x_φ` |
| Heterodyne | `α`, density per `d²α` | MrMustard reports `⟨α|ρ|α⟩` = π × density |
| Homodyne in MrMustard | projective | projection on a displaced squeezed state, `r = 10`: conditioning exact to `O(e^{−20})`; the reported number is that overlap, `p(q) √(4π) e^{−r}` |

## What is compared

| Area | qassian | qttlind | The Walrus | MrMustard |
| --- | --- | --- | --- | --- |
| Gate matrices | `core.conventions`, `gaussian.symplectic` | ✔ R, S, BS, S2, interferometer, F | ✔ R, S, BS, S2, interferometer, `expand` | ✔ R, S, BS, S2, P, CZ, CX, interferometer, D |
| Decompositions (Williamson, Bloch–Messiah, Takagi, ν) | `core.linalg` | ✔ ν | ✔ up to ordering and gauge | — (none of its own) |
| States | `GaussianState` constructors, `reduce`, `product` | ✔ | ✔ vacuum, displacement, reduction | ✔ Vacuum, Coherent, SqueezedVacuum, TMSV, Thermal, DisplacedSqueezed |
| Purity, entropy | `purity`, `entropy` | ✔ | ✔ | ✔ purity; entropy single-mode (see issues) |
| Fidelity, mixed states | `fidelity` | pure partner only | ✔ | ✔ |
| Photon numbers | `mean_photons`, `photon_covariance` | ✔ means | ✔ means and covariance | ✔ means; covariance (see issues) |
| Vacuum probability, Wigner | `vacuum_probability`, `wigner` | ✔ | ✔ vacuum element | — |
| Log-negativity | `log_negativity` | ✔ | ✔ | ✔ (see issues) |
| Gates on states | `gaussian.ops` | ✔ | via matrices | via matrices |
| Channels | `GaussianChannel` | ✔ loss, amplifier, noise, CP check | ✔ loss, lossy linear optics, photon number after loss | ✔ loss, amplifier, noise, CPTP application, composition |
| Measurements | `gaussian.measure` | ✔ homodyne, heterodyne (ideal) | — | ✔ homodyne, heterodyne, general-dyne |
| Source output states (S11) | `hardware.sources` in the pixel basis | ✔ rebuilt with its gates | ✔ rebuilt with its gates; waveguide as slices | ✔ rebuilt as a lab circuit; waveguide as slices |

Test files: `test_contract_{conventions,states,ops,channels,measure}.py` (qttlind),
`test_contract_thewalrus.py` and `test_contract_thewalrus_gaussian.py` (The Walrus),
`test_contract_mrmustard.py` (MrMustard), `test_contract_graphs.py` (both, S14),
`test_contract_patterns.py` (qlustrix, S15), `test_contract_flows.py` (qlustrix and graphix, S16), `test_contract_circuits.py` (MrMustard, S17).

## Upstream issues found

Each is reproduced by a test; qassian's value is confirmed by the Fock oracle or by The Walrus.

| Library | Issue | Effect | Test |
| --- | --- | --- | --- |
| MrMustard 0.7.3 | `symplectic_eigenvals` takes `|eig(iΩV)|[::2]`, assuming LAPACK returns ± pairs adjacent; it does not | wrong ν (e.g. (0.838, 0.838) for (0.740, 0.838)) for many multimode states, hence wrong `von_neumann_entropy` and sometimes `log_negativity` (0 instead of 0.463 bits; The Walrus agrees with qassian) | `test_mrmustard_multimode_symplectic_eigenvalues`, `…_entropy`, `…_log_negativity_seed_32` (xfail) |
| MrMustard 0.7.3 | `number_cov`: the off-diagonal displacement term is half of `d_J V_JK d_K` | wrong `Cov(n_j, n_k)` for displaced, correlated modes (0.0939 vs 0.0865 in the Fock oracle) | `test_mrmustard_photon_covariance_on_displaced_correlated_modes` (xfail) |
| MrMustard 0.7.3 | `compose_channels_XYd` computes `X₂ Y₁ X₂` instead of `X₂ Y₁ X₂ᵀ` | wrong (even non-symmetric) `Y` when the second channel is not symmetric, e.g. a rotation | `test_mrmustard_composition_with_a_rotation` (xfail) |
| MrMustard 0.7.3 | `von_neumann_entropy` regularises `xlogy(ν−, ν− + 1e-9)` | bias of about 1e-9 nats per mode | tolerance in `test_single_mode_entropy_and_photon_variance` |
| MrMustard 0.7.3 | `Measurement.__lshift__` never returns its result and then fails building its error message | `detector << state` raises `AttributeError`; `detector.primal(state)` works | read in the source and reproduced by hand; the bridge uses `primal` |
| MrMustard 0.7.3 | `ThresholdDetector` with dark clicks builds `P(no click | n) = (1 − η)ⁿ − p_dark` instead of `(1 − η)ⁿ (1 − p_dark)` | right for `n = 0`, wrong for `n ≥ 1`: click probabilities off by up to 0.02 for `p_dark = 0.05`; its numbers are reproduced exactly by that kernel on qassian's photon statistics | `test_mrmustard_threshold_dark_counts` (xfail), `test_mrmustard_threshold_dark_formula_reproduced` |
| MrMustard 0.7.3 | `PNRDetector` always convolves with the dark-count prior, implemented only in the TensorFlow math backend | `PNRDetector` fails on the default NumPy backend even with `dark_counts = 0` | the bridge runs a second process on the TensorFlow backend |
| qlustrix `11fac38` | `MRMustardBackend` ignores `α` of `M(node, α, β, γ)` | the measured quadrature is `p` instead of `p + α`: the outcomes for `α = 3` have mean 0.07 ± 0.18 where 3.07 is expected, and a wire with `α = 0.7` reaches fidelity 0.78 with the right output | `test_measurement_alpha` (xfail) |
| qlustrix `11fac38` | `MRMustardBackend` applies `β` of `M` as `p → p + 4βq`; `e^{iβq²}`, as its documentation and its own CV-MX rule write it, gives `p → p + 2βq` (MrMustard 1.0's `Pgate(s)` is `p → p + sq`, checked) | a wire with `β = 0.3` reaches fidelity 0.96 with the right output, and fidelity 1 with qassian's output for `2β` | `test_measurement_beta` (xfail), `test_measurement_beta_is_applied_twice_by_qlustrix` |
| qlustrix `11fac38` | `find_cvflow` corrects onto nodes that are both inputs and outputs; an input has no stabiliser (Booth and Markham, Def. 5 leaves inputs out of the correction matrix) | on a triangle with inputs 0, 1 and outputs 1, 2 the output mean still moves by 0.72 with the outcome at `r = 4` and `r = 5`; with qassian's correction (node 2 only) it moves by 7e-4 and 1e-4 (ratio `e²`) | `test_qlustrix_flow_is_deterministic_when_an_input_is_an_output` (xfail), `test_qlustrix_corrects_onto_an_input_that_is_also_an_output` |
| qlustrix `11fac38` | `flow_to_pattern` keeps one term of a `Z` correction that eq. (39) of Booth and Markham sums over the correction nodes | on Fig. 2 of the paper, `Z_7(m₀/3)` (the `A₇₅c₅` term) instead of `Z_7(m₀/9)`; the output then moves by 7 with the outcomes at `r = 5`, qassian's by 1e-3 | `test_qlustrix_flow_pattern_is_deterministic_on_figure_2` (xfail), `test_qlustrix_keeps_one_term_of_a_summed_z_correction` |
| qlustrix `11fac38` | `find_cvflow` (both methods) can label a correction with an input measured in an earlier layer, with the value that belongs to another node | on a 6-node graph the correction of node 4 is `{0: 1/A₄₅}` where qassian finds `{5: 1/A₄₅}`; the flow equation gives `(A c)₄ = −0.82` instead of 1 | `test_qlustrix_flow_satisfies_the_flow_equations_when_an_input_is_measured_first` (xfail), `test_qlustrix_labels_a_correction_with_an_input` |
| graphix 0.4.1 | `OpenGraph.to_gflow`, `to_pauliflow` document a maximally delayed flow; some nodes are in an earlier layer than the correction function requires (the number of layers is the least) | on the line 3-0-1 and the pair 2-4 with outputs 3 and 4, node 2 is measured in the first round instead of the last; 214 of 12 000 random open graphs | `test_graphix_layers_are_maximally_delayed` (xfail) |
| graphix 0.4.1 | `Pattern.to_gflow` builds the g-flow from the `X` corrections and never compares the `Z` corrections (`to_pauliflow` does) | a g-flow is returned for a pattern whose `Z` corrections are missing, which is not deterministic; with one random correction removed, 91 of 150 random patterns | `test_graphix_refuses_a_g_flow_when_z_corrections_are_missing` (xfail) |
| graphix 0.4.1 | `GraphState.s` on a node flagged hollow and loop with a positive sign puts `S` on the neighbours instead of `S†`; `measure_y` and the `vops` argument call it | wrong state, also against graphix's own state vector; on the pair 0-1 with `H S` on node 0, `S` on node 0 gives another state | `test_graphix_phase_gate_on_a_hollow_node_with_a_loop` (xfail) |
| graphix 0.4.1 | `GraphState` refuses an identity among its `vops`, also those that `extract_vops` returned | `RuntimeError` when a state is rebuilt from its own description | `test_graphix_reads_its_own_cliffords` (xfail) |
| graphix 0.4.1 | `GraphState.measure_z` ignores `choice` on an isolated node in `\|±⟩`, where both outcomes have probability ½ | the choice 1 on `\|+⟩` returns 0 | `test_graphix_choice_on_an_isolated_node` (xfail) |
| graphix 0.4.1 | `remove_pauli_measurements` takes the outcome 0 also where 1 is certain; `Pattern.simulate` calls it by default | `−X` on an isolated `\|+⟩` followed by `Z(1, {0})` gives `\|+⟩` instead of `\|−⟩` | `test_graphix_removal_keeps_a_certain_outcome` (xfail) |
| Booth and Markham 2023 (paper) | Prop. 25 says the cube without a vertex has a g-flow; it has none (Def. 9 and Prop. 10: brute force over GF(2), and graphix 0.4.1); the proof corrects the third outer node onto one output whose neighbourhood holds an earlier node | the paper's example of "a g-flow but no CV flow" is an example of neither | `test_the_papers_examples_of_g_flow_and_cv_flow`; other errata of the paper in CONVENTIONS.md |
| The Walrus 0.22 | `reduced_gaussian` returns the state unchanged when every mode is listed | `reduced_gaussian(…, [1, 0])` does not reorder; qassian's `reduce([1, 0])` does | `test_reduced_gaussian_ignores_the_order_of_a_full_mode_list` |
| The Walrus 0.22, Strawberry Fields 0.23 | decomposition ordering and gauge left to LAPACK | see CONVENTIONS.md, "Comparison with other libraries" | `test_contract_thewalrus.py` |

## S08: the intermediate representation

`qassian.ir` is data only and has no counterpart to compare numbers with. Its design follows
MrMustard's left-to-right `>>` composition (`a >> b`: `a` first) but keeps programs immutable;
the semantics of every operation are compared with The Walrus and MrMustard when programs are
executed by the backends (S09).

## S09: backends

| Comparison | Test | Agreement |
| --- | --- | --- |
| `GaussianBackend("qttlind")` vs `GaussianBackend("qassian")`, random 3-mode programs with every Gaussian operation and post-selected imperfect measurements | `test_contract_backends.py` (`qttlind`) | 1e-11 relative |
| `GaussianBackend` vs the same circuits in MrMustard's lab gates (`Dgate`, `Rgate`, `Sgate`, `Pgate`, `BSgate`, `S2gate` with `φ + π`, `CZgate`, `CXgate`, `Interferometer`, `Ggate`, `Attenuator`, `Amplifier`, `AdditiveNoise` with `noise = 2σ²`) | `test_contract_backends.py` (`mrmustard`) | 1e-11 relative |
| `FockBackend` vs MrMustard's Gaussian-to-Fock conversion and vs `thewalrus.quantum.density_matrix` (exact matrix elements) | `test_contract_backends.py` | truncation error: 6.8e-7, 8.2e-8, 1.0e-8, 1.2e-9 at cutoffs 24, 28, 32, 36 |
| `FockBackend` vs MrMustard's own Fock simulation, with exact phase noise | `test_contract_backends.py` (`mrmustard`) | 1e-9 |
| The Walrus vs MrMustard Fock conversion | `test_contract_backends.py` | 1e-13 |
| Three engines (qassian Gaussian, qttlind Gaussian, Fock) on the same programs | `tests/test_backends.py` | round-off; Fock moments 1e-8 at cutoff 24 |

The Walrus' `density_matrix` tensor is ordered `(n₁, m₁, n₂, m₂, …)`; qassian's density matrices
are `(n₁ n₂ …) × (m₁ m₂ …)` (mode 0 most significant).

## S10: photon counting

| Comparison | Test | Agreement |
| --- | --- | --- |
| `core.hafnian`: hafnian (power trace and subset recursion), loop hafnian, torontonian vs `qttlind.gaussian.hafnian`; plus `perm`, `tor`, `hafnian(method="recursive")`, `hafnian(loop=True)` of The Walrus | `test_contract_photon.py` | `1e-13 · (n−1)!! max|A|^{n/2}` (the bound on any hafnian), `1e-12 · 2^m` for torontonians |
| `pattern_probability`, `click_probability` vs qttlind; `pnr_distribution` vs `thewalrus.quantum.probabilities`; clicks vs `thewalrus.threshold_detection_prob` (displaced, mixed, 1–3 modes) | `test_contract_photon.py` | 1e-12 |
| `fock_density_matrix` vs `qttlind.gaussian.fock` and `thewalrus.quantum.density_matrix` | `test_contract_photon.py` | 1e-12 |
| `herald` vs slices of The Walrus' density matrix | `test_contract_photon.py` | 1e-12 |
| `pnr_distribution` (efficiency, Poisson dark counts) and `herald` vs MrMustard's `PNRDetector`; `click_distribution` vs `ThresholdDetector` (no dark clicks) | `test_contract_photon.py` (`mrmustard`) | 1e-9 (MrMustard truncates at its internal cutoff 28) |
| PNR and threshold measurements of the Fock backend vs `photon.herald` / `click_distribution` | `tests/test_photon.py` | 1e-10 at cutoff 32 |
| Brute force: permanent and hafnian by enumeration, loop hafnian by matchings, torontonian vs inclusion–exclusion, closed forms (thermal, coherent, squeezed, two-mode squeezed heralding, Poisson detector model) | `tests/test_photon.py` | round-off |

Detector models are those of MrMustard: efficiency is a loss channel before an ideal detector
(binomial thinning of the count); PNR dark counts are Poissonian and add to the count; a
threshold detector clicks with probability `p_dark` with no light, independently of the photons.

## S11: sources

None of the three libraries models a source: no JSA or Schmidt decomposition, no OPO cavity
(threshold, escape efficiency, squeezing spectrum), no distributed loss, no excess-noise model
(read from the sources of The Walrus 0.22, MrMustard 0.7.3 and qttlind, October 2026; qttlind's
`circuits.hardware` only clips squeezing at a maximum in dB). They do implement the state a source
emits, so the contract is that state in the frequency-pixel basis (`SourceOutput.in_pixel_basis`),
rebuilt gate by gate from the source's own `r_k`, `η` and supermode unitary `U`:

| Comparison | Test | Agreement |
| --- | --- | --- |
| SPOPO output at an analysis frequency: `S(r_k(Ω))`, loss `η`, interferometer `S(U)` on 8 pixels (4 supermodes, 4 in vacuum) — qttlind `gaussian.ops`, The Walrus `symplectic` (+ `photon_number_mean` per pixel), MrMustard `SqueezedVacuum`, `Attenuator`, `Interferometer` | `test_contract_sources.py` | 1e-12 relative (qttlind, The Walrus), 1e-11 (MrMustard) |
| Phase-sensitive excess antisqueezing `diag(0, ε_k)` added to the covariance in The Walrus (MrMustard's `AdditiveNoise` is phase-insensitive only) | `test_contract_sources.py` (`thewalrus`) | 1e-12 relative |
| Waveguide with distributed loss vs a Strang product of `N` slices `loss · S(r/N) · loss` in The Walrus and in MrMustard: the splitting error is below 1e-3 at `N = 40` and falls by 4.0 (±5 %) from `N = 20` to `N = 40` | `test_contract_sources.py` | `O(1/N²)` as expected |

What neither library offers is checked against closed forms and the independent oracle
`qassian.reference.sources` (NumPy/SciPy only, no qassian import), in `tests/test_jsa.py` and
`tests/test_sources.py`:

| Feature | Check | Agreement |
| --- | --- | --- |
| Schmidt decomposition of a Gaussian JSA | Mehler's formula: `s_n = √(1 − μ²)|μ|ⁿ`, `K = (A² + B²)/(2AB)`, Hermite–Gauss modes of width `√(AB/2)` | 1e-12 (coefficients, K), 1e-9 (sampled mode shapes) |
| CW limit (pump narrower than the grid step) | anti-diagonal JSA: degenerate sideband pairs on `±Ω`, `s ∝ |φ(Ω, −Ω)|` | 1e-14 |
| Supermodes → pixel state | Takagi route vs the oracle's pixel-Hamiltonian squeezer `expm(ΩH)`, itself measured in the Fock oracle on two modes | 1e-11; Fock 1e-9 |
| SPOPO spectra and state, every supermode | oracle: Langevin equations and input–output theory (transfer functions, vacuum inputs at both ports); limits `σ → 1`, `Ω → ∞`, η = 1 (pure) | 1e-13 |
| Waveguide closed form | oracle: pixel-basis Lyapunov equation solved by Van Loan's exponential; Strang slices of S06 channels (`O(1/N²)`) | 1e-11 relative |
| Gain fluctuations | Monte Carlo of the mixture; `⟨e^{±2r}⟩` closed form; waveguide average by direct quadrature over `r` | 5e-3 (MC), 1e-14, 1e-10 |
| Excess antisqueezing and calibration | requested dB reproduced; `calibrate` inverts the pure-loss model and recovers the excess of the model | 1e-12 |
| Physical default crystal (2 nm pump at 397.5 nm, τ = 400 fs, β_s = 300 fs², β_p = 400 fs²) | Schmidt number converged under grid refinement (K ≈ 21.7) | 1e-5 relative |

No upstream issue was found in S11.

## S12: feed-forward

None of the references runs a program whose parameters depend on outcomes: MrMustard 0.7.3, The
Walrus and qttlind condition a state on a given outcome but have no classical control. The
comparison is therefore made at fixed outcomes, and the rest is checked against closed forms and the
Fock backend (an independent engine: density matrices, gates from their generators, projections on
quadrature eigenstates).

| Comparison | Test | Agreement |
| --- | --- | --- |
| Teleportation of a coherent state: MrMustard conditions the state on the two homodyne outcomes, the correction is applied to its result by hand; qassian runs the program with its expressions (unit gain and gain `tanh r`) | `test_contract_feedforward.py` | `O(e^{−2r})` of MrMustard's homodyne squeezing (`r = 10`) |
| The same programs on qttlind's engine (backend switch, decision D2) | `test_feedforward.py` | 1e-12 |

| Feature | Check | Agreement |
| --- | --- | --- |
| Gain `tanh r` teleportation | closed form `\|tanh(r) α⟩` for any outcome, post-selected or sampled; Fock backend at cutoff 12 | 1e-12; Fock 1e-8 (measured 1.1e-9) |
| Unit-gain teleportation | ideal limit, error falling by `e²` per unit of `r`; averaged over 1000 sampled runs, input plus `e^{−2r}` per quadrature | within 5 %; 5σ |
| One-edge CZ wire | ideal limit `S(ln w) F`, error `∝ e^{−2r}`; Fock backend | within 5 %; 1e-8 |
| Adaptive homodyne angle (quadratic in an earlier outcome), heterodyne quadratures, photon counts | the same measurement chained by hand with the value computed from the definition; displaced single photon `⟨n⟩ = 1 + s²/2` | 1e-12; Fock 5e-9 (measured 7.7e-10) |
| Expressions and schema `/2` | arithmetic against values computed by hand; JSON round trips of random polynomials and programs; a `/1` program written by hand | exact |

## S13: execution model

The registry, the outcome policy and shots organise runs; they have no counterpart to compare
numbers with, and are checked against their definitions and against exact statistics. The homodyne
with a shaped local oscillator has no counterpart in the references either, and is built from their
parts for the comparison.

| Comparison | Test | Agreement |
| --- | --- | --- |
| `HomodyneLO`: MrMustard's interferometer `U†`, homodyne of the first mode and trace of the other, against qassian's operation | `test_contract_execution.py` | `O(e^{−2r})` of MrMustard's homodyne squeezing |
| `HomodyneLO` on qttlind's engine (it runs the same interferometer and homodyne) | `test_execution.py` | 1e-12 |

| Feature | Check | Agreement |
| --- | --- | --- |
| `HomodyneLO` | `general_dyne` with the row of `x_{b,φ}` derived by hand, with and without detector imperfections; `measure.homodyne_lo`; a plain homodyne for a basis vector; the Fock backend (Clements mesh and projection) | 1e-12; Fock 1e-6 at cutoff 16 (measured 4.7e-7) |
| Shots | sample mean and variance against exact moments at 5σ: homodyne of a squeezed vacuum (both backends), heterodyne of a coherent state, unit-gain teleportation with feed-forward, `HomodyneLO` | 5σ, sizes and seeds fixed |
| Outcome policy | the same programs with the outcomes written in them; the zero branch against the closed form of homodyne conditioning on `S2(r)` | exact; 1e-14 |
| Registry and capabilities | priority order, choice, refusals naming the missing capability, a test backend registered and chosen | exact |

## S14: graphs and graph states

Neither reference library has Gaussian graphs, graph rules, nullifier covariances or witnesses; both
build the states, which are compared. Everything else is checked against the Fock oracle, qassian's
own homodyne conditioning (a different algorithm from the graph rules) and the closed forms of
Menicucci, Flammia and van Loock (2011).

| Comparison | Test | Agreement |
| --- | --- | --- |
| Canonical cluster states: MrMustard `SqueezedVacuum(r, π)` on each node and `CZgate(s)` on each edge, five graph families with random weights and squeezing | `test_contract_graphs.py` | 1e-11 relative |
| Squeezers and the cluster interferometer built with `thewalrus.symplectic` (`squeezing`, `interferometer`) | `test_contract_graphs.py` | 1e-11 relative |

| Feature | Check | Agreement |
| --- | --- | --- |
| Gaussian graph `Z` of a state and back | round trip on random pure states; vacuum and squeezed states; the Fock oracle: `(p − Zq)ψ = 0`, not `p − Z*q`, and the moments | 1e-12; Fock 1e-8 at cutoff 40 (measured 9e-11) |
| Nullifiers | variances `e^{−2r}/2` of the canonical state; `cov(p − Re Z q) = Im Z/2` on random states | 1e-12 |
| Squeezers and one interferometer | the closed form `(A + iε)(I − iεA)⁻¹`, independence of `O`, Bloch–Messiah spectrum; the canonical state rebuilt from its own Bloch–Messiah factors | 1e-12; 1e-11 |
| Graph rules | the Möbius law against `S V Sᵀ`; local rules of the paper in closed form; homodynes against `measure.homodyne` at four angles and two outcomes; the one-edge wire; shortening a line | 1e-12 relative to `e^{2r}` |
| Witnesses | the van Loock–Furusawa bound after conversion of units; tightness on the vacuum; 500 random product states never below it; every violation confirmed by a positive log-negativity | 1e-14; exact |
| The paper's results | H-graph states and their Fourier transform, two-mode squeezed state and its closest cluster, GHZ to star, entanglement of one node, Appendix C | 1e-12 |

## V1: drawings

Drawings have no numerical counterpart to compare with. They are checked by structure against the
program or graph they draw, and against fixed reference files (`tests/test_viz.py`):

| Feature | Check | Agreement |
| --- | --- | --- |
| Circuit view | each operation of a program using every registered operation drawn once with its label, in program order per mode, covering its modes, without overlap; feed-forward lines from measurement to target; wires ended by measurements; every shape inside the canvas; both styles | exact |
| Graph view | one node per node, one line per edge, weights and self-loops as in the matrix; given positions kept; layouts' closed forms; spectral fallback | exact; 1e-12 |
| Pattern view (S15) | node numbers, one square per input, one ring per output, one line per measurement in time order; `layered` layout's closed forms; other drawings unchanged | exact |
| Renderers | SVG parses as XML with one element per shape; TikZ compiles with pdfLaTeX; matplotlib creates one artist per shape; SVG, TikZ and text equal their reference files byte for byte | exact |

The conventions are mapped to graphix's graph drawings and to Perceval's physical and symbolic skins
in the guide page "Drawings of programs and graphs"; no output is compared with theirs.

## S15: patterns

qlustrix is the reference for CV measurement patterns; The Walrus and MrMustard 0.7.3 have none.
qlustrix's conventions were measured, not read: its documentation calls the squeezing parameter a
"squeezing ratio" and its implementation departs from it on `α` and `β`. The map is in
CONVENTIONS.md, "Patterns". Each comparison runs a pattern on qlustrix with a random Gaussian input
and seeded outcomes; qassian runs its lowering with qlustrix's outcomes fixed, and qlustrix computes
the fidelity of its output with qassian's. Both outputs are pure, so any difference in a sign, a
weight or a correction shows; the wrong-sign control gives 0.77.

| Comparison | Test | Agreement |
| --- | --- | --- |
| `N(r, θ)` at four angles, as `S(r, 2θ)` | `test_preparation` | `1 − F < 1e-14` (tolerance 1e-10) |
| `E(w)`, three weights including a negative one | `test_edge` | same |
| The wire at `r = 0.5, 1, 1.5`, measurement of `p`, correction domains | `test_wire` | same |
| A chain of three wires; the CZ gadget with its `X` and `Z` corrections | `test_chain`, `test_cz_gadget` | same |
| A pattern and its standard form (a `Z` correction on an output) | `test_z_correction_and_standard_form` | same |
| `α` and `β` of `M` | xfails above | upstream issues |

What qlustrix does not offer, or not through its public API, is checked otherwise
(`tests/test_patterns.py`):

| Feature | Check | Agreement |
| --- | --- | --- |
| The wire at finite `r` | exact closed form, derived by hand (Gaussian conditioning of a linear model), any `α`, `β` | 1e-12 relative to `e^{2r}` |
| The ideal wire on a non-Gaussian input | the projection as a Fourier integral on a grid against the Fock oracle's `D(w) F Z(α) P(2β)` | 1e-10 (measured 3e-14) |
| Ideal limits of the wire, chain and CZ gadget | moments against `wire_map`, `chain_map`, `cz_map`, error ratio `e²` per unit of `r`; fidelity ratio `e⁴` for a fixed outcome, `e²` averaged | 2 % |
| Standard form | same state for the same outcomes on three random patterns; the cubic rule as a polynomial identity | 1e-11 |
| Lowering | each command's operations; the outcome statistics of `M` at 5σ | exact; 5σ |
| JSON, validation, open graphs | round trips; every invalid pattern refused with its reason | exact |

## S16: CV flow

qlustrix has the same search by layers, with the same two choices of correction, a check of a given
order and the pattern of a flow; graphix has causal flow and g-flow for qubits on unweighted graphs.
qlustrix's flow is `(exists, g_map, layers)` with `g_map[j][k]` qassian's `c_k` and layer 0 the
outputs (measured on a line and on the hexagon before the tests were written); graphix's is a
correction function and `partial_order_layers`, layer 0 the outputs. Random open graphs have 3 to 8
nodes, edge probability ½, weights in `±[0.5, 2]` (qlustrix) or 1 (graphix), seeded.

| Comparison | Test | Agreement |
| --- | --- | --- |
| Existence, layers and minimum-norm corrections, 30 random weighted open graphs (inputs measured) | `test_search_and_l2_corrections_match_qlustrix` | identical layers; corrections to 1e-9 (largest difference 7e-16); qlustrix's flows pass qassian's check |
| L1 flows, 30 random graphs | `test_l1_corrections_match_qlustrix` | identical layers; least `Σ|c_k|` to 1e-9 (the solutions need not be equal) |
| Check of a random order, 20 graphs | `test_check_of_an_order_matches_qlustrix` | same verdict |
| Pattern of a flow (hexagon, 2 x 3 grid): qlustrix's commands mapped back, and its run on a random input | `test_flow_patterns_match_qlustrix` | same state for the same outcomes (1e-10); `1 − F < 1e-10` |
| Causal flow, 40 random unweighted graphs | `test_causal_flow_matches_graphix` | same existence and layers; graphix's correction function passes qassian's check |
| The paper's Props. 25 and 26 | `test_the_papers_examples_of_g_flow_and_cv_flow` | graphix and a GF(2) brute force: the hexagon has no g-flow (as the paper says), the cube none either (against it) |
| Three qlustrix issues | xfails above | upstream issues |

A search over 3000 random unweighted open graphs (3 to 7 nodes) found the same causal flows in
qassian and graphix every time, one graph with a CV flow and no g-flow, and none with a g-flow and no
CV flow. Whether a g-flow implies a CV flow on unweighted graphs was left open; Q3 answers no, with a graph of
seven nodes (see "Q3: qubit flows").

What neither library offers, or not through its public API, is checked otherwise
(`tests/test_flows.py`, `tests/test_patterns.py`):

| Feature | Check | Agreement |
| --- | --- | --- |
| Search by layers | brute force over all orders of the measured nodes (`numpy.linalg.lstsq`), 40 random graphs | same existence |
| The paper's numbers | Fig. 2: the six correction vectors, checked by hand first; Prop. 26: `±½` on the outputs | 1e-12 |
| Flow to pattern | the S15 wire, chain and CZ gadget written by hand | same commands (1e-12) |
| Determinism | the output for three sets of outcomes on Fig. 2 and the hexagon: the spread falls by `e²` per unit of `r`; without corrections it does not fall | 2 % |
| Signal shifting | same state for the shifted outcomes; Gaussian standard forms become non-adaptive | 1e-11 |
| Space minimisation | live-node formula and exhaustive search over measurement orders; same state for the same outcomes | exact; 1e-11 |
| Flow drawings | structure (one arrow per correction, ends at the rims), reference files | exact |

## S17: circuits and the map of a pattern

MrMustard runs the logical circuit; nothing in the reference libraries runs a measurement-based
computation, transpiles a circuit, gives the averaged map of a program with feed-forward or
pre-contracts a pattern.

| Comparison | Test | Agreement |
| --- | --- | --- |
| 12 random circuits of the gate set on a squeezed and a coherent input: `gaussian_map` against MrMustard's run of `to_program` (ħ converted) | `test_circuit_map_matches_mrmustard` | 1e-11 relative |
| 4 random circuits transpiled at `r = 2`: the pattern's averaged output minus its booked noise `Y` against MrMustard's ideal output | `test_transpiled_pattern_is_mrmustards_circuit_plus_its_noise` | 1e-11 relative to `e^{2r}` |

What neither library offers is checked otherwise (`tests/test_circuits.py`, `test_maps.py`,
`test_precontraction.py`):

| Feature | Check | Agreement |
| --- | --- | --- |
| Gates of a circuit | dense Fock backend (exponentials of the Hamiltonians, cutoff 30) | 1e-8 |
| Weighted and unit-weight single-mode steps, reductions of CX and BS | multiplied back against `core.conventions` | 1e-12 |
| Transpiled circuit | exact map: `X`, `d` equal to the circuit's at `r = 2, 3, 4`, noise ratio `e²` per unit of `r`; one sampled run at `r = 10` | 1e-11; 1 %; 1e-3 |
| Map of a program | deferred-measurement program (controlled shifts) on the Gaussian backend for the wire, a chain, the CZ gadget, a flow pattern and an uncorrected wire at `r = 0.5, 2`; with loss and a noisy detector; the Fock oracle on the wire; the wire's closed form | 1e-11 relative to `e^{2r}`; 1e-7; 1e-11 |
| Ledger of a pattern | shares sum to `Y`; the ledger's state equals the map's output | 1e-11 |
| Choice of correction | L1 and L2 corrections of a sequential order with a real choice: the same map | 1e-12 |
| One shot against the average | the slope of the mean in the outcome against the closed form `c/s`; spread ratio `e` per unit of `r`; 4000 sampled shots | 1e-10; 5e-3; 5σ |
| Pre-contraction | same output as the original pattern for the same outcomes (chain, ladder, `r = 0.6, 2`); `Z'` and the mean against the backend's homodyne conditioning of the resource | 1e-11 relative to `e^{2r}`; 1e-10 |

## S18: samplers, sweeps and the pattern step by step

Nothing is compared with a reference library. qlustrix has samplers of measurement settings and a
sweep object around its own backend, but its random streams and file formats are its own, so its
numbers cannot be matched draw for draw, and nothing in The Walrus, MrMustard or graphix follows a
pattern measurement by measurement. Each part is checked otherwise (`tests/test_experiments.py`,
`test_stepping.py`, `test_viz.py`):

| Feature | Check | Agreement |
| --- | --- | --- |
| Samplers of settings, squeezings and circuits | moments of the uniform distributions and the two-mode fraction over 10 000 draws | 5σ |
| Generators of a sweep | NumPy's `SeedSequence(seed).spawn(N)[k]` rebuilt by hand; same seed, same rows | exact |
| Independence of the rows | mean, variance and lag-1 correlation of 2000 standard normals | 5σ |
| JSON and data frame | round trip | bit for bit |
| Gaussian graph after each measurement | the backend's state after the first `k` measurements (fixed outcomes, two sets), its Gaussian graph: a chain, the CZ gadget, a flow pattern, squeezed inputs | 1e-11 relative |
| Step view | frames, rings and captions against the steps; XHTML parsed | exact |

## Q1: qubits

graphix 0.4.1 is the reference (marker `graphix`, `tests/contract/test_contract_qubit.py`); the
convention map (angles in units of `π`, planes, qubit order, Clifford order, `measure` as the inverse
image) is in the module docstring and in CONVENTIONS.md, "Qubits".

| Comparison | Test | Agreement |
| --- | --- | --- |
| The 24 Clifford matrices (up to phase), the multiplication and inverse tables, the Pauli images | `test_cliffords_and_their_tables_match_graphix` | exact (tables), 1e-12 |
| Plane states in `XY`, `YZ`, `XZ` at 13 angles, phase included | `test_plane_states_match_graphix` | 1e-12 |
| 30 random gates on 4 qubits from `|+⟩` (Cliffords, rotations, CZ, CX, SWAP): state-vector backend against `Statevector.evolve` | `test_state_vectors_match_graphix` | 1e-11, up to a global phase |
| Depolarising, dephasing, amplitude damping on a random 2-qubit mixed state | `test_channels_match_graphix` | 1e-12 |

What graphix is not compared on is checked otherwise (`tests/test_qubit.py`, `test_qubit_backends.py`):

| Feature | Check | Agreement |
| --- | --- | --- |
| Gates, plane observables and bases | the dense oracle (`reference.qubit_dense`: `expm` of Paulis, projectors, `eigh`); eigen-relations; Bloch vectors | 1e-12 |
| Clifford group | all 24³ products associative, identity, inverses, `XY = iZ` kept | exact |
| Channels | action on the Bloch vector (closed forms) | 1e-12 |
| States | projections, insertions, Kraus maps and expectations against the oracle | 1e-12 |
| Backends | 12 random 4-qubit programs (gates, measurements in the three planes with feed-forward, channels, re-preparations) against the oracle; one-bit teleportation; Born rule over 4000 shots | 1e-11; 5σ |

## Q2: qubit patterns

graphix 0.4.1 is the reference (marker `graphix`, `tests/contract/test_contract_qubit_patterns.py`); the
map of the commands (angles in units of `π`, `PlanarState` for `N`, outputs given in increasing order,
`{node: bit}` branch selectors) is in the module docstring and in CONVENTIONS.md, "Qubit patterns". The
random patterns (`tests/qubit_pattern_cases.py`) have two inputs, up to six live nodes, all three
planes, domains drawn from the earlier measurements and Cliffords.

| Comparison | Test | Agreement |
| --- | --- | --- |
| Standard form of 12 random patterns (Cliffords that keep `Z`): preparations, edges, measurement planes, domains and observables, output corrections | `test_standard_form_matches_graphix` | exact (domains), 1e-12 (observables), after leaving out graphix's empty corrections and identity Cliffords |
| Signal shifting of 12 random patterns (any Clifford): signals and every command | `test_signal_shifting_matches_graphix` | exact |
| A Clifford that does not keep `Z` before an `E` | `test_a_clifford_that_does_not_keep_z_before_an_entangler_is_refused_by_both` | both refuse |
| Output states of 8 random patterns on 4 fixed branches each: state-vector backend on the lowered program against graphix's simulator (no optimisation) | `test_output_states_match_graphix_on_fixed_branches` | 1e-10, up to a global phase |

What graphix is not compared on is checked otherwise (`tests/test_qubit_patterns.py`):

| Feature | Check | Agreement |
| --- | --- | --- |
| Lowering and execution | a dense pattern oracle written from the definitions of the commands (`reference.qubit_dense`, Cliffords from graphix's words with the oracle's gates), every branch of 6 random patterns; the wire against `H R_Z(−θ)` on both backends with every outcome policy; Born rule over 400 shots | 1e-12; 5σ |
| Standard form | every branch of 30 random patterns (any Clifford after the last `E` of its node) has the probability and state of the original | 1e-12 |
| Signal shifting | every branch of 20 random patterns equals the original's branch with relabelled outcomes | 1e-12 |
| Clifford rules | `C†OC` for the 24 Cliffords, three planes and four angles; `X^s Z^t C = C X^{s'} Z^{t'}`; the 8 Cliffords that pass a `CZ` (matrices) | 1e-14, 1e-12 |
| Determinism | chains of 1 to 4 wires (and their standard and shifted forms) on every branch against `J(θ_n) … J(θ_1)` | 1e-12 |

## Q3: qubit flows

graphix 0.4.1 is the reference (marker `graphix`, `tests/contract/test_contract_qubit_flows.py`). Its flows come
from the algorithm of Mitosek and Backens (arXiv:2410.23439), qassian's from a search by layers with one
elimination each. Labels, correction functions and layer numbers have the same meaning in both; a correction
set is not unique, so each library checks the other's. Random open graphs have 3 to 9 nodes, edge probability
½, seeded.

| Comparison | Test | Agreement |
| --- | --- | --- |
| g-flows in `XY`, in the three planes, and Pauli flows with the six labels, 60 random graphs each | `test_flows_match_graphix` | same existence and number of layers; each library accepts the other's correction sets; no node in an earlier layer than graphix's |
| Causal flows, 40 random graphs | `test_causal_flows_match_graphix` | identical layers |
| `X` and `Z` corrections of one flow, 60 random cases | `test_corrections_of_a_flow_match_graphix` | identical |
| g-flow read back from a pattern, 40 cases | `test_g_flows_of_patterns_match_graphix` | identical correction sets |
| Pauli flow read back, 40 patterns, intact and with one correction removed | `test_pauli_flows_of_patterns_match_graphix` | same existence |
| Output states of both libraries' patterns, 10 random graphs on two branches | `test_patterns_of_graphix_flows_run_the_same_computation` | 1e-10, up to a global phase |
| Two graphix issues | xfails above | upstream issues |

Checked otherwise (`tests/test_gf2.py`, `tests/test_qubit_flows.py`):

| Feature | Check | Agreement |
| --- | --- | --- |
| Linear algebra over GF(2) | enumeration of every vector, 30 random matrices up to 6 x 7 | exact |
| Search | brute force over every order and every correction set, 60 random open graphs, planes and axes | same existence |
| Depth | enumeration: no node of layer `k` can be corrected from the layers below `k − 1` | exact |
| Determinism | every branch of 80 random flow patterns on the dense oracle, random input states | probability `2^{−n}` and same state, 1e-10 |
| Way back | the flow read from a pattern, from its signal-shifted form, and from 60 patterns with one correction removed (a flow is read only if the oracle finds the pattern deterministic) | 1e-10 |

**g-flow without CV flow.** The edges 01, 03, 15, 24, 25, 34, 36, 46 with outputs 1, 2, 3 and no input have a g-flow
of two layers and no CV flow (`test_a_g_flow_without_cv_flow`; graphix finds the g-flow too). It came from a
random search over graphs of 6 to 12 nodes. One exhaustive run, not part of the tests, over the 287 493 open graphs
with at most as many inputs as outputs on the connected graphs of 2 to 6 nodes, found 111 792 with a g-flow, all with
a CV flow.

## Q4: stabiliser states and Pauli measurements

graphix 0.4.1 is the reference (marker `graphix`, `tests/contract/test_contract_stabilizer.py` and
`test_contract_pauli_removal.py`). It also stores a graph and Cliffords, as three flags per node, with other rules (Elliott,
Eastin and Caves), so the graphs differ and the states are compared: graphix's graph is read as a qassian state, and the
stabiliser groups must be equal, exactly. Patterns are compared with `optimized=False`, since graphix's `simulate`
removes Pauli measurements by default.

| Comparison | Test | Agreement |
| --- | --- | --- |
| 100 gates on random graph states of 30 qubits, 6 seeds | `test_gates_match_graphix` | same state, exact |
| Pauli measurements of 30 qubits down to 5, with a wanted outcome, 6 seeds | `test_measurements_match_graphix` | same possible outcomes, same state, exact |
| Removal on 36 patterns with a flow, 4 to 18 nodes | `test_removal_leaves_the_same_number_of_nodes_and_the_same_state` | same number of nodes and measurements (but for isolated measured nodes, which graphix drops); same state on the branch of zeros, 1e-10 |
| `max_space`, `minimize_space` on 36 patterns with a flow | `test_space_is_never_larger_than_graphix` | same count; qassian's order never needs more nodes than the best of graphix's heuristics |
| Four graphix issues | xfails above | upstream issues |

Checked otherwise (`tests/test_stabilizer.py`, `tests/test_pauli_removal.py`):

| Feature | Check | Agreement |
| --- | --- | --- |
| Clifford gates, projections, insertions, expectations | state vectors on 1 to 6 qubits | 1e-10; expectations exactly −1, 0 or 1 |
| `CZ` of two qubits | all 1152 forms of a pair, alone and with a third qubit on each side | 1e-10 |
| Larger states | `reference.pauli_tableau` (Aaronson and Gottesman's tableau, no shared code); GHZ state of 200 qubits; teleportation through 299 measurements | exact |
| Backend | state vector with the outcomes sampled, random programs with feed-forward | same probabilities and state, 1e-10 |
| Removal | dense pattern oracle on every branch, 40 random patterns with inputs in random states; every choice of the outcomes | same state, probabilities in the ratio `2^{−k}`, 1e-10 |
| Theorem 4.12 of Backens et al. | 40 patterns with a flow on 9 to 24 nodes | no Pauli measurement left but on inputs, a flow is kept |
| Space | exhaustive search over the orders, 40 flow patterns | never more than one node above the least, equal on at least nine in ten |

## Q5: qubit circuits

graphix 0.4.1 is the reference for circuits and transpilation, qiskit 2.6.3 (with qiskit-qasm3-import 0.6.0) the independent reader of the
OpenQASM text (markers `graphix` and `qiskit`, `tests/contract/test_contract_qubit_circuits.py`). Angles are radians here and units of π in
graphix; qiskit's matrices have the qubits in reverse order.

| Comparison | Test | Agreement |
| --- | --- | --- |
| Random circuits of the common gates | `test_circuits_have_the_same_output` | same state, 1e-10 |
| Our transpiled pattern, run by graphix | `test_our_pattern_in_graphix` | same state, 1e-10 |
| Number of nodes on 30 random circuits and for one CCX | `test_patterns_are_not_longer_than_graphix` | never more than graphix; CCX: 14 ancillas against 30 |
| OpenQASM text read by qiskit | `test_qiskit_reads_the_same_circuit`, `test_qiskit_reads_the_parameters` | same matrix, global phase included, 1e-10; parameters bound in qiskit or here |
| graphix's own OpenQASM text | `test_graphix_writes_the_same_circuit` | same matrix up to a phase, 1e-10 |
| Names refused for parameters | `test_reserved_names_are_refused_by_qiskit_too` | qiskit refuses them too |

Checked otherwise (`tests/test_qubit_circuits.py`):

| Feature | Check | Agreement |
| --- | --- | --- |
| Matrix of every gate and of random circuits | dense oracle `reference.qubit_dense` | 1e-11 |
| Transpilation | every branch of small patterns against the oracle's matrix; every gate and circuits of 40 gates on random branches against the same matrix | 1e-11 |
| Free parameters | pattern bound after the transpilation against the circuit bound before | 1e-11 |
| Circuit of a flow | round trip of transpiled circuits; random graphs with a causal flow against the dense pattern oracle | 1e-11 |

## Only in qassian, and how it is checked

| Feature | Check |
| --- | --- |
| Exact fidelity with pure modes (pure modes projected out before the closed form) | Fock oracle; thermal and Scutaru closed forms; products and entangled pure modes, to 1e-11 |
| Decompositions with a fixed gauge | identities, invariance under ħ rescaling and relabelling |
| `from_hamiltonian`, Clements mesh, state preparation, mode-basis change | Fock oracle, reconstruction, round trips; the mesh is also run with qttlind's gates |
| `from_transfer`, `from_ancilla`, phase diffusion | The Walrus `passive_transformation`; ancilla closed forms; exact dephasing in the Fock oracle |
| `NoiseLedger` | exact sum identity and direct application on Hypothesis chains |
| Detector efficiency and electronic noise, local oscillator in any mode, joint sampling | explicit optical models (loss + noise + ideal homodyne; the eight-port heterodyne), Fock oracle |
| JSA, Schmidt supermodes, SPOPO, waveguide, excess noise, calibration (S11) | closed forms and `qassian.reference.sources`, see "S11: sources" |
| Feed-forward: outcome-dependent parameters (S12) | closed forms, ideal limits and the Fock backend, see "S12: feed-forward" |
| Registry, outcome policy, shots, shaped local oscillator (S13) | definitions, exact statistics at 5σ, `general_dyne`, see "S13: execution model" |
| Gaussian graphs, graph rules, nullifiers, witnesses (S14) | Fock oracle, homodyne conditioning, closed forms of Menicucci et al. 2011, see "S14: graphs and graph states" |
| Drawings of programs and graphs (V1) | structure against the program or graph, reference files, XML and pdfLaTeX, see "V1: drawings" |
| Standard form with cubic measurements, exact finite-squeezing wire, ideal maps and fidelity to them, pattern drawings (S15) | polynomial identity, closed forms, Fock oracle, see "S15: patterns" |
| Transpilation, the exact map of a program with its ledger, pre-contraction (S17) | deferred measurement, Fock oracle, closed forms, see "S17: circuits and the map of a pattern" |
| Seeded samplers and sweeps, the Gaussian graph after each measurement and its view (S18) | moments at 5σ, NumPy's seeding, the backend's conditional states, see "S18: samplers, sweeps and the pattern step by step" |
| Signal shifting, space minimisation, flow drawings (S16) | same states for the same (shifted) outcomes, exhaustive search, structure, see "S16: CV flow" |
| Qubit patterns run as qubit programs, determinism over every branch (Q2) | dense pattern oracle on every branch, closed forms, see "Q2: qubit patterns" |
| Way back from a signal-shifted pattern, determinism of flow patterns, flow drawings (Q3) | dense pattern oracle on every branch, structure and reference files, see "Q3: qubit flows" |
| Removal that follows certain outcomes, chosen outcomes, the branch of the original pattern (Q4) | dense pattern oracle on every branch, see "Q4: stabiliser states and Pauli measurements" |
| Free parameters kept through transpilation and the removal of Pauli measurements, merged rotations, circuit of a causal flow (Q5) | dense oracles, round trips, the closed form of tutorial 18, see "Q5: qubit circuits" |

## Only in the references (for now)

MrMustard's Fock-space and Bargmann representations and The Walrus' approximate hafnians and
GBS samplers come with the non-Gaussian and GBS sessions (S27–S35). The non-Gaussian comb and the Lindblad
engine stay in qttlind (decision D1).

## Running the comparisons

```bash
packages/qassian/tools/setup_reference_envs.sh   # once: the MrMustard and qlustrix environments (graphix: extra `compare`)
cd packages/qassian
uv run pytest tests/contract -m qttlind -v
uv run pytest tests/contract -m "thewalrus or mrmustard or qlustrix or graphix or qiskit" -v -rs
```
