# Roadmap v2

This is the plan of 2026-11-14, approved by the project owner, which turns the simulator into a
software development kit for continuous-variable measurement-based quantum computing: a
programming layer (graphs, patterns, flows), a compiler to a described device, and a digital twin
of the multimode comb platform. It replaces the session list S12–S38 of the first roadmap
(decision D17); each row gives, in brackets, the old number of the work it takes over.

Each session is one branch with its tests, a changelog entry and an update of `PROGRESS.md`. It
opens with a review of the whole repository, verifies every formula it takes from a paper in two
independent ways, compares its features with the reference libraries (The Walrus, MrMustard,
qttlind, and from their sessions Piquasso, qlustrix and graphix: D13), completes the user guide,
a tutorial and the guide book, and is merged when every gate is green and the owner has reviewed
it. **⏸** marks a check-in for inputs the owner must give before the code is written.

## Done: M0–M3 (S00–S11)

| S | Content |
| --- | --- |
| S00 | monorepo (qttlind with history), scaffold, CI, docs, decision records D1–D8 |
| S01 | errors, feature flags, layer map; guard tests (layer rule, LAPACK seam, qttlind confinement, docstrings) |
| S02 | `core.conventions`, the Fock oracle `reference.fock_dense`, contract-test harness |
| S03, S03b | `core.linalg` (Williamson, Takagi, Bloch–Messiah with a fixed gauge, physical projection); comparison with The Walrus |
| S04–S07 | `GaussianState`, symplectic library and Clements, channels `(X, Y)` and the noise ledger, multimode homodyne, heterodyne and general-dyne; contract suites |
| S08–S10 | IR (`Op`, `Program`, JSON); Gaussian backend on two engines and dense Fock backend; hafnians, photon counting, heralding |
| S11 | sources: joint spectral amplitude and Schmidt supermodes, SPOPO, single-pass waveguide, excess antisqueezing |

## Phase A — consolidate (no new physics)

| Step | Content | Status |
| --- | --- | --- |
| A0 | audit of S00–S11 against the project rules; rename `cvsim` → `qassian` | done |
| A1 | user guide pages and five tutorials for S02–S11; guide book, first edition | done |
| A2 | test strategy page, generated test catalogue, feature-to-test traceability, a docstring on every test | done |
| A3 | design records D9–D17, this roadmap, new subpackages and features registered | done |

## Phase B — a thin end-to-end slice: ideal Gaussian MBQC

| S | Deliverables | Verification | Check-in |
| --- | --- | --- | --- |
| S12 | IR v2 (D10, D18): labelled measurements; polynomial expressions of earlier outcomes in any real gate parameter and in the homodyne angle; quadrature shifts `X(s)`, `Z(t)`; programs check that references point backwards and report whether their feed-forward is affine; schema `qassian.ir/2` with a reader for `/1`; evaluation in the Gaussian and Fock backends | coherent-state teleportation: output independent of the outcomes, against the closed form, the Fock oracle and MrMustard (conditional states for fixed outcomes); the one-edge CZ wire in the ideal limit; adaptive homodyne angle and a quadratic dependence against hand-chained measurements; JSON round trips of both schemas | end |
| S13 | execution model (D12): shots, outcome arrays, outcome policy (sample, post-select, fixed branch); backend registry and capabilities; one backend protocol signature; `HomodyneLO` operation for a shaped local oscillator | sampled statistics within 5σ; refusals name the missing capability; `HomodyneLO` equals `measure.homodyne_lo` | end |
| S14 [S16] | `mbqc` graphs with real and complex weights and generators; finite-squeezing graph states, nullifiers and their variances; van Loock–Furusawa witnesses; graph state as squeezers and an interferometer with its free orthogonal matrix; graph rules on the complex adjacency matrix | ideal limit; nullifier variance `e^{−2r}/2`; squeezers-and-interferometer equals squeezers-and-CZ; oracle on small graphs | end |
| V1 | visualisation (D19): `qassian.viz` with a scene of plain dataclasses; renderers SVG (default, inline in Jupyter), TikZ, text and matplotlib (extra `plot`); circuit view of `ir.Program` (wires, physical and symbolic styles, measurements, channels, feed-forward lines with their expressions); graph view of S14 graphs (weights, complex graph `Z` with self-loops); guide page of visual conventions mapped to graphix and Perceval; drawings in tutorials 01–08 and in the book | scene checked by structure (every operation once, feed-forward lines end at their source, labels inside); SVG and TikZ byte-for-byte reproducible against reference files; valid XML; no run-time dependency added | end |
| S15 | patterns: commands N, E, M(α, β, γ), X, Z and their validation; open graphs; standard form, printing, JSON; ideal lowering in `mbqc` to an `ir.Program` without a target (D20; γ = 0); wire, chained teleportation and CZ gadget; fidelity to the ideal output; patterns in the graph view | ideal limit `r → ∞` with the `e^{−2r}` noise law; Fock oracle; convention map to qlustrix (squeezing, weights, signs) written in CONVENTIONS.md and tested; qlustrix environment and bridge | ⏸ convention map to qlustrix |
| S16 | CV flow (Booth and Markham 2023): correction matrix, rank test, least-squares and L1 corrections; flow search by layers and check of a given order; flow to pattern; rewriting rules and signal shifting; space minimisation; flows and their correction arrows in the graph view | contract against qlustrix (flows, patterns, fidelities) and graphix (causal flow on unweighted graphs); brute force on small graphs | end |
| S17 [S17] | logical `Circuit` in `mbqc` (D20) with the Gaussian gate set; gate-by-gate lowering to a program as the reference; gadget library; transpilation to patterns; exact Gaussian map `(X, Y)` of a pattern with the ledger's attribution step by step; removal of non-adaptive homodyne nodes; circuits in the circuit view | circuit and transpiled pattern agree as `r → ∞`; ledger sums exactly; Fock oracle | end |
| S18 | interactive HTML view of a pattern, stepping through its measurements with the graph rules of S14 (optional); seeded measurement samplers; parameter sweeps; two tutorials (a first CV-MBQC program; gate noise against squeezing) | drawings checked by structure, not pixels; sweeps reproducible | end |

## Phase Q — the qubit engine (D16)

| S | Deliverables | Verification | Check-in |
| --- | --- | --- | --- |
| Q1 | `qubit`: states, one- and two-qubit gates, measurement in the XY, YZ and XZ planes; the 24 single-qubit Cliffords and their tables; state-vector backend; density-matrix backend with Kraus channels | closed forms; dense oracle; contract against graphix | end |
| Q2 | qubit patterns: commands N, E, M (plane, angle, s and t domains), X, Z, C; validation, standard form, signal shifting; execution on both backends with the outcome policies | determinism over all branches on small patterns; graphix | end |
| Q3 | GF(2) linear algebra; causal flow, generalised flow, Pauli flow; corrections to pattern and back, shared with the CV flow code | brute force; graphix | end |
| Q4 | stabiliser simulator with local complementation; removal of Pauli measurements; space minimisation | state-vector comparison; graphix | end |
| Q5 | logical `Circuit` for qubits in `mbqc` (D20) (H, S, X, Y, Z, CNOT, SWAP, rotations, RZZ, CCX), parameters, transpilation to patterns, OpenQASM 3 export | state-vector equality; graphix | end |
| Q6 | pattern noise models (depolarising, dephasing, amplitude damping, measurement confusion); qubit patterns in the graph view of V1; guide page and tutorial | Kraus oracle; graphix where it has the model | end |
| Q7 [S23] | GKP encoding of qubit patterns into CV patterns, in `mbqc` (D20): GKP preparations, unit-weight CZs, binned homodynes; codes and decoders above it out of scope | logical action in the ideal limit | end |

## Phase C — the digital twin of the comb platform

| S | Deliverables | Verification | Check-in |
| --- | --- | --- | --- |
| S19 [S12] | `ModeBasis` (Hermite–Gauss, frequency pixel, supermode, time bin), overlaps, unitary completion; pulse shaper (resolution, pixelation, errors) giving the local-oscillator mode and its mismatch | orthonormality, unitarity, visibility closed form | end |
| S20 | phase matching from material data (KTP Sellmeier, poling period, waveguide confinement); segmented pump phase in frequency pixels | agreement with the present dispersion-expansion model in its range of validity; phase matching centred at the design wavelength | ⏸ waveguide length, poling period, confinement model, pump bandwidth |
| S21 [S13] | homodyne detector model (quantum efficiency, visibility, clearance, common-mode rejection, bandwidth cross-talk, ADC); phase-lock noise spectrum to phase variance; multi-pixel homodyne | closed forms; cross-talk map | end |
| S22 [S14] | `Target` (D11): device and calibration dataclasses, TOML; capabilities; canonical and laboratory presets; budget reports | round trips; budgets sum exactly | ⏸ parameters of the laboratory set-ups |
| S23 | compilation to the platform: graph to squeezers and interferometer by Bloch–Messiah; optimisation of the free orthogonal matrix against the measured squeezing spectrum; local-oscillator masks and job export; insertion of device noise; corrections moved to classical post-processing on targets without fast feed-forward (D20); the canonical target compiles to the ideal lowering; equivalence-check pass | compiled program equals the pattern on an ideal device; noise budget sums exactly | end |
| V2 | platform view (D19): mode basis and supermode shapes, squeezing spectrum, local-oscillator amplitude and phase masks, interferometer as maps of `\|U\|` and `arg U`, noise budget of the target; a compiled job drawn next to its pattern with the mapping of nodes to modes; tutorial | scene checked by structure; budgets drawn equal the budget report; reference files | end |
| S24 [S15] | reproductions: Roslund et al. 2014, Kouadou et al. 2023, the waveguide clusters of Roman-Rodriguez et al. 2024; consistency of the published digital-twin parameters with these references | values within the papers' uncertainties; inconsistencies reported, not reconciled | ⏸ reference values; local copy of the Fainsin thesis |
| S25 [S17] | time multiplexing: pulse-by-pulse modes and delays; streaming Gaussian execution that measures early; feed-forward latency and modulator errors; time-bin schedule in the platform view | equals the non-streaming engine; memory bounded by the delay | end |

## Phase D — networks and routing

| S | Deliverables | Verification | Check-in |
| --- | --- | --- | --- |
| S26 [S18, S19] | local passive unitaries per provider; routing objective and no-go criteria from symplectic spectra; a small CMA-ES checked against the `cma` package (development only); complex-network generators; reproduction of the routing tables of Fainsin et al. (arXiv 2503.20547); routing by choice of measurement basis | small analytic networks; the paper's tables | ⏸ reference values |

## Phase E — non-Gaussian representations

| S | Deliverables | Verification | Check-in |
| --- | --- | --- | --- |
| S27 [S20] | `fock` in layer 2: `FockState` moved down from the backend, cutoff policy, Gaussian-to-Fock recursion | oracle; contract against qttlind and The Walrus | end |
| S28 [S20] | `lcg`: linear combinations of Gaussians, Gaussian operations, homodyne, loss, GKP and cat states, backend | oracle; contract against the bosonic backend of Strawberry Fields (development only) | end |
| S29 | `polygauss`: Gaussian times polynomial; photon subtraction and addition on Gaussian states; Wigner function, moments, stellar rank; backend | Fock oracle; `photon.herald` | end |
| S30 [S22] | mode-selective subtraction hardware: heralded state and rate | ideal limit; Ra et al. 2020 | ⏸ selectivity model |
| TN0 | tensor-network assessment (D15): bond dimensions from symplectic spectra, SVD of small non-Gaussian states, workloads no other backend can run, widths of qubit patterns; go or no-go per use | numbers in a decision record | ⏸ go or no-go |
| S31 [S21] | `mps`, only if TN0 decides for it: canonical forms, gates, truncation with its error reported, backend | against dense states | end |
| S32 [S23] | non-Gaussian MBQC: cubic-phase gadget; non-Gaussian N and photon-counting M commands; GKP layer with binning; logical noise propagation; graphix import and export | analytic cases; graphix | end |

## Phase F — applications

| S | Deliverables | Verification | Check-in |
| --- | --- | --- | --- |
| S33 [S26] | reservoir computing: pump-phase encoding to covariance observables, feedback and multiplexing, finite-sample noise, ridge regression, capacities, the tasks of Paparelle et al. 2026 | capacity bounds; reproduction of the paper's trends | ⏸ reference values |
| S34 [S27] | quantum machine learning with cluster and teleportation layers, gradients | finite differences | end |
| S35+ | noisy Gaussian boson sampling [S25]; Lindblad dynamics and the qttlind adapter [S29–S32]; characterisation [S33–S35] — content as in the first roadmap | as planned there | as planned there |

## Phase G — release

Backend selection by cost estimate; benchmarks (a thousand temporal modes); optional backends
from the literature (superpositions of Gaussian states, quasi-probability Monte Carlo) if needed;
interface freeze; installation page with the extras; version 1.0.0.

## Inputs still needed from the owner

- The waveguide length, poling period, confinement model, pump bandwidth, measurement window and
  fitted squeezing parameters of the laboratory source (S20, S22).
- A local copy of the Fainsin thesis (S24).
- Reference values for each reproduction (S24, S26, S33).
- Confirmation of the arrangement for qlustrix, distributed under GPL-3.0 (D13).
