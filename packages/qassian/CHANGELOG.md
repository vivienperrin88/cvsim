# Changelog

All notable changes are documented here ([Keep a Changelog](https://keepachangelog.com/),
[Semantic Versioning](https://semver.org/)).

## [Unreleased]

### Changed

- Qubit backends: a qubit joins the state when an operation first uses it, and the limits (20 and 10) count the qubits
  held at once instead of those of the whole program.
- `Pattern.minimize_space` returns the pattern itself when the new order does not keep fewer modes alive.
- `tools/run_notebooks.py` starts a kernel a second time when it never answered.
- `op_symplectic`, `op_channel` and `op_alpha` move from `qassian.backends.gaussian` to
  `qassian.gaussian.program_ops` (with `op_state`), so that layer 2 can use them; the backend imports
  them from there.
- **Explicit tolerances.** 238 comparisons in the tests, tools, book listings and guide examples, and
  four in the package (symmetry checks of `cz` and of the hafnians, loss detection of the ledger, a
  doctest), relied on NumPy's hidden `rtol=1e-5` or pytest's default `rel=1e-6`; each now states
  its tolerance, and a guard test prevents the default from coming back. Four tests had been
  passing only thanks to the hidden slack: two now use a larger Fock cutoff (their measured
  truncation error is below the stated tolerance), one compares with a literal written to full
  precision, and one states the measured error of its oracle (1e-7).
- `Backend.supported` is replaced by `Backend.capabilities`; `select_backend` no longer takes an
  `engine` argument; `cutoff` is refused by backends that do not accept it.
- The IR refuses a free `Parameter` in place of a matrix (it crashed with `StopIteration`) and
  boolean or non-integer mode indices; parameter names are Python identifiers.
- The package is renamed from `cvsim` to **`qassian`**: distribution and import name, folder
  `packages/qassian`, `QassianError` / `QassianWarning`, the Gaussian engine name
  (`GaussianBackend(engine="qassian")`), the program schema (`qassian.ir/1`) and the environment
  variables (`QASSIAN_…`). No behaviour change; the old names are not kept as aliases.
- **Audit of S00–S11.** `Backend.check(program)` has the signature of the protocol on both
  backends; `check_runnable(program, supported, backend)` no longer takes a generator and the
  sampling check is the new `require_rng(program, rng)`. `Result.info` (never used) is removed.
  `Waveguide.squeezing_parameters()` is a method, `SPOPO.threshold_power_ratio` a property.
  Property tests are derandomised (Hypothesis profile `qassian`), sampling tests state their
  tolerance at 5σ, and every validation branch has a test. CONVENTIONS.md gains "Sources and
  errata"; `architecture.md` gains "Known deviations".

### Added

- **Q5 — qubit circuits** (`qassian.mbqc.QubitCircuit`, `transpile_qubits`, `circuit_of_flow`, `to_qasm3`, decision D20). A
  logical circuit of qubit gates, its pattern of `J` and CZ with merged rotations, the circuit read back from a causal flow,
  and the OpenQASM 3 text. New gates `qRZZ` and `qCCX` (`gates.rzz`, `gates.CCX`). Free parameters can be combined
  (`2 * t - u / 2 + 0.3`, an `ir.Affine`) and stay free in a `QubitPattern` (`parameters`, `bind`), through standard form,
  signal shifting and the removal of Pauli measurements. Feature `qubit_circuits`. Contract tests against graphix 0.4.1 and
  qiskit 2.6.3 (marker `qiskit`, extra `compare`); guide page "qubit circuits", tutorial 18, guide-book chapter (edition 1.18).
- **Q4 — stabiliser states and removal of Pauli measurements** (`qassian.qubit.StabilizerState`,
  `qassian.mbqc.remove_pauli_measurements`, decision D16). `StabilizerState` holds a graph and a Clifford per qubit:
  Clifford gates, Pauli projections, exact expectations, stabilisers, local complementation, conversion to a state
  vector. The backend `"stabilizer"` runs Clifford programs with feed-forward on any number of qubits.
  `remove_pauli_measurements(pattern, outcomes)` does the Pauli measurements of a qubit pattern in advance and
  returns a `PauliRemoval` (the pattern left, the outcomes fixed, `original_outcomes`); an outcome that is certain is kept,
  also when it is 1. `QubitPattern.max_space` and `minimize_space`. Features `stabilizer` and `pauli_removal`;
  `qubit_mbqc` now names Q6. Contract tests against graphix 0.4.1 (four upstream issues); guide pages "stabiliser
  states" and "removing Pauli measurements", tutorial 17, guide-book chapter (edition 1.17).
- **Q3 — qubit flows** (`qassian.mbqc.qubit_flows`, `qassian.core.gf2`, decision D16). `find_qubit_flow(og, labels)`
  finds a generalised flow (planes) or a Pauli flow (planes and axes) with the fewest layers, with one elimination
  over GF(2) per layer, and `qubit_causal_flow(og)` a causal flow. `QubitFlow` holds the correction sets, checks every
  condition when built, computes the layers and gives the pattern (`to_pattern`); `flow_of_pattern` reads the
  flow back from a pattern's corrections, also after signal shifting. `pauli_label` turns a multiple of
  `π/2` into its axis. `viz.draw` draws qubit flows. `gf2` has `rank`, `null_space` and `solve`. The layer
  search is shared with CV flows. A graph of seven nodes with a g-flow and no CV flow answers the question left
  open in S16. Feature `qubit_flows`; `qubit_mbqc` now names Q4 and Q6. Contract tests against graphix 0.4.1 (two
  upstream issues); guide page "qubit flows", tutorial 16, guide-book chapter "Qubit flows" (edition 1.16).
- **Q2 — qubit patterns** (`qassian.mbqc.qubit_patterns`, decision D16). The commands `N`, `E`, `M`
  (plane, angle, `s` and `t` domains), `X`, `Z` and `C` with graphix 0.4.1's parameters in radians, and
  `QubitPattern` with validation, `measured`, `outputs` (increasing order), `graph`, `open_graph`,
  `standardize()` (a Clifford before an `E` must keep `Z`), `shift_signals()` and JSON (schema
  `qassian.qubit-pattern/1`). `to_program(pattern, inputs)` lowers a pattern to a qubit program
  (inputs start in `|+⟩`, owner's decision; domains become conditional Paulis before the measurement,
  owner's decision), run by both qubit backends with every outcome policy. Feature `qubit_patterns`;
  `qubit_mbqc` now names Q3, Q4 and Q6. Contract tests against graphix 0.4.1; guide page "qubit
  patterns", tutorial 15, guide-book chapter "Qubit patterns" (edition 1.15).
- **Q1 — qubits** (`qassian.qubit`, qubit operations of the IR, decision D16). `StateVector` and
  `DensityMatrix` (gates on any qubits, Kraus channels, projections, insertion, expectations); gates
  (Paulis, `H`, `S`, `S†`, rotations, `CZ`, `CX`, `SWAP`) and the bases of measurements in the `XY`, `YZ`
  and `XZ` planes; the 24 single-qubit Cliffords in graphix's order with their multiplication, inverse
  and Pauli-image tables; depolarising, dephasing and amplitude-damping channels. IR operations `qZero`,
  `qPlus`, `qPlanar`, `qH` … `qSWAP`, `qClifford`, `qRX`/`qRY`/`qRZ` (angles may depend on outcomes), the
  conditional Paulis `qX`/`qY`/`qZ` (a `power` that may depend on outcomes, owner's decision),
  `qKraus`, the three named channels and `qMeasure(plane, angle)`; a program holds qubit or mode
  operations, not both. Backends `"statevector"` and `"density_matrix"`, chosen by the registry. The
  dense oracle `reference.qubit_dense`. Contract tests against graphix 0.4.1; guide page "qubits",
  tutorial 14, guide-book chapter "Qubits" (edition 1.14).
- **S18 — samplers, sweeps and the pattern step by step** (`qassian.experiments`,
  `qassian.mbqc.stepping`, `qassian.viz.steps`). Seeded samplers `measurement_settings`,
  `squeezings` (uniform in dB) and `random_circuit`; `sweep(trial, grid, seed, repeats)` gives
  trial `k` the generator `default_rng(SeedSequence(seed).spawn(N)[k])` and returns a `Sweep` of
  plain rows (`column`, `where`, `generator(k)` to rerun one row, JSON schema `qassian.sweep/1` read
  back bit for bit, `to_pandas`). `measurement_steps(pattern, inputs)`: the Gaussian graph of the
  unmeasured nodes at the start and after each measurement, by the graph rules; `viz.steps` draws
  them as frames of one self-contained HTML page with buttons and a slider. Guide page
  "experiments", a step-view section in "visualisation", tutorials 12 (a first CV-MBQC program, end
  to end) and 13 (gate noise against squeezing over random circuits, a seeded sweep).
- **S17 — circuits and the map of a pattern** (`qassian.mbqc`, `qassian.gaussian.maps`, decision
  D20). `Circuit` of Gaussian gates (R, S, P, F, D, X, Z, CZ, CX, BS) with `gaussian_map()` and the
  gate-by-gate `to_program()`; `transpile(circuit, r, unit_weights=False)` to a pattern (fused
  single-mode blocks in one to three weighted wire steps, `gadgets.weighted_steps`, or four of weight
  1, `gadgets.shear_steps`, via `gadgets.single_mode`; CZ as an edge; CX and BS reduced exactly to CZ
  and single-mode gates). Weighted steps halve the ancillas of the example gate (16 against 32) and
  lower the squeezing it needs for a fidelity of 0.99 from 30.4 to 26.8 dB. Two findings, tested: with
  as many inputs as outputs, the L1 and L2 corrections of a flow give the same exact map; one shot is
  off by `e^{−r}` while the average is off by `e^{−2r}`. `gaussian.maps.program_map` and `mbqc.pattern_map`: the exact
  Gaussian map, averaged over outcomes, of a program with homodyne measurements and affine
  feed-forward, with its noise shares by step and a `NoiseLedger`. `precontract` and `removable`:
  non-adaptive homodyne nodes measured on the resource first, leaving a Gaussian graph `Z'`.
  `viz.draw(circuit)`. Contract tests against MrMustard; guide page "circuits", tutorial 11,
  guide-book chapter "Circuits and the map of a pattern" (edition 1.12).
- **S16 — CV flow** (`qassian.mbqc.flows`, Booth and Markham, Quantum 7, 1146, 2023).
  `find_cv_flow(og, method)` searches the flow by layers (layer 0 the outputs), with minimum-norm
  (`"l2"`) or least-L1 (`"l1"`) corrections; `check_order` checks a given measurement order;
  `causal_flow` finds a causal flow; `CVFlow` checks every flow equation when built, gives
  `depth`, `order`, `is_causal`, `z_corrections(j)` and `to_pattern(r, measurements)`;
  `correction_matrix(og, past)`. `Pattern.shift_signals()` (fixed measurement settings for
  Gaussian patterns), `Pattern.max_space()` and `Pattern.minimize_space()`; `ir.Poly.substitute`.
  Flows in the graph view (`viz.draw(flow)`: layers in columns, correction arrows;
  `viz.layouts.columns`). Contract tests against qlustrix (flows, their patterns and outputs) and
  graphix 0.4.1 (causal flow, g-flow; marker `graphix`, extra `compare`): three qlustrix issues
  found (strict xfails) and eight errata of the paper (four with a test). Guide page "CV flow",
  tutorial 10, guide-book chapter "CV flow" (edition 1.11).
- **S15 — patterns** (`qassian.mbqc`, decisions D13 and D20). The commands `N(r, θ)`, `E(w)`,
  `M(α, β, γ)`, `X(s)`, `Z(t)` with qlustrix's parameters, defined in qassian's conventions;
  `Pattern` validates in time order and gives its nodes, measured nodes, outputs, graph and
  `OpenGraph`, its standard form (`standardize`, the CV rewriting rules re-derived) and its JSON
  (schema `qassian.pattern/1`); `outcome(j)` refers to a measurement in later parameters.
  `to_program(pattern, inputs)` lowers a pattern to an `ir.Program` without a target (γ = 0).
  `mbqc.gadgets`: the wire, a chain of wires and the CZ gadget, their ideal maps (`wire_map`,
  `chain_map`, `cz_map`) and `fidelity_to_ideal`. Verified by an exact finite-squeezing closed form
  of the wire, the Fock oracle on a non-Gaussian input, the ideal limits (moments as `e^{−2r}`,
  fidelity for one outcome as `e^{−4r}`, averaged as `e^{−2r}`), and contract tests against
  qlustrix, run only as a separate process in its own environment (GPL-3.0; a guard test keeps it
  out of every other file). Two upstream issues of qlustrix are strict xfails: `α` ignored and `β`
  doubled. `viz.draw(pattern)`: inputs boxed, outputs with a double ring, measurements listed;
  `viz.layouts.layered`. The feature `mbqc` is split into `patterns` (implemented) and `cv_flow`
  (S16). Guide page "Measurement patterns", tutorial 09, guide book chapter "Measurement patterns"
  (edition 1.10).
- **V1 — drawings** (`qassian.viz`, decision D19). `viz.draw(program, style="gates" | "optics")`
  draws an `ir.Program` as a circuit: one wire per mode, operations in columns, measurements ending
  their wires, feed-forward as double lines from each measurement to the operations that use its
  outcome; the optics style draws couplers, mirrors and D-shaped detectors. `viz.draw(graph,
  positions=None)` draws an `mbqc.Graph` or a Gaussian graph `Z` with its self-loops; layouts `grid`,
  `circle`, `line` and `spectral`. A `Drawing` renders as SVG (inline in Jupyter), TikZ, text or a
  matplotlib figure (extra `plot`), and saves by file suffix. Tests read drawings by structure and
  compare SVG, TikZ and text with reference files. Feature `visualisation`; guide page; a drawing in
  every tutorial; guide book chapter "Drawings", whose figures are drawn by `qassian.viz`.
- **S14 — graphs and graph states** (`qassian.mbqc`, decision D9). `Graph`, a weighted graph with
  real (CZ weights) or complex weights, and the generators `line`, `ring`, `star`, `complete`, `grid`.
  `graph_states`: canonical cluster states (`p`-squeezers then `CZ(A)`), squeezers and one
  interferometer `exp(i arctan A) O` with the closed-form graph `(A + iε)(I − iεA)⁻¹`, the Gaussian
  graph `Z` of a pure state and back (Menicucci, Flammia and van Loock 2011), nullifiers and their
  covariance, the approximation error `½ tr Im Z`. `graph_rules`: Gaussian gates (Möbius law) and
  homodyne measurements on `Z`. `witnesses`: the separability bound for two quadrature combinations
  (van Loock and Furusawa 2003, in ħ = 1 units), nullifier witnesses for every bipartition, full
  inseparability. Feature `graphs`; guide page, tutorial 08, guide book chapter "Graph states";
  contract tests against MrMustard and The Walrus; three convention differences of the 2011 paper
  recorded in CONVENTIONS.md.
- **Decision D20, abstraction levels.** `docs/design/architecture.md` gains a table of the levels
  of a measurement-based computation and their homes, and D20 settles four placements: the ideal
  lowering of a pattern to a program lives in `mbqc` and needs no target; logical circuits and their
  transpilation live in `mbqc` ("circuit" is logical, "program" physical); GKP encoding is a
  translation from qubit to CV patterns in `mbqc`; moving corrections to classical post-processing
  is a compiler pass. Roadmap rows S15, S17, S23, Q5 and Q7 updated.
- **Decision D19, visualisation.** `docs/design/architecture.md` records a leaf subpackage
  `qassian.viz` (layer 4, imported by no other subpackage): layouts produce a scene of plain
  dataclasses, renderers turn it into SVG, TikZ, text or matplotlib; three views (graph and pattern,
  circuit, platform). The roadmap gains session V1 after S14 and session V2 after S23; S18 keeps an
  optional interactive pattern view. `viz` is registered in the layer map, and `KNOWN_FEATURES`
  lists `visualisation` (V1) and `platform_view` (V2).
- **S13 — execution model** (decision D12). Backends declare `Capabilities` (operations,
  measurements they can sample, feed-forward, maximum modes) and share one protocol (`name`,
  `capabilities`, `check`, `run`). A registry (`register`, `registered`, `available`,
  `unregister`) chooses the first backend, in order of priority, able to run a program — Gaussian,
  then qttlind, then Fock — and refuses with each one's reason. Outcomes chosen at run time
  (`outcomes={label: value}` or `"zero"`, `with_outcomes`); shots (`run(..., shots=N)` returns
  `Shots` with `values`, `densities`, `log_density`, optional `states`). New operation `HomodyneLO`:
  homodyne of the mode `Σ conj(f_j) a_j` of its modes, consuming all of them;
  `symplectic.complete_basis`. Verified against `general_dyne` with the measurement row derived by
  hand, the Fock backend, MrMustard, and exact statistics at 5σ. Tutorial 7, guide book 1.5.
- **S12 — IR v2 with feed-forward** (decisions D10, D18). A measurement op may carry a `label`;
  `ir.ref(label)` and arithmetic build a `Poly`, a polynomial of earlier outcomes with real
  coefficients, accepted by the real parameters of gates and by the homodyne angle (each operation
  lists them in `SPECS[name].controlled`). New quadrature shifts `X(s)` (x → x + s) and `Z(t)`
  (p → p + t) for corrections; `conventions.alpha_from_shift` / `shift_from_alpha`. A program
  checks that references point to earlier measurements of the right kind and reports `labels`,
  `has_feedforward` and `feedforward_is_affine`. Every backend evaluates expressions shot by shot;
  `Outcome.label` and `Result.outcome(label)`. JSON schema `qassian.ir/2` (still reads `/1`);
  malformed JSON raises `InputError`. Verified by coherent-state teleportation (exact
  `|tanh(r) α⟩` with gain `tanh r`, the unit-gain `e^{−2r}` law, Fock backend, MrMustard at fixed
  outcomes) and the one-edge CZ wire. Guide page *feed-forward*, tutorial 6, guide book 1.4.
- **Design records D9–D17 and roadmap v2.** `docs/design/architecture.md` records the plan that
  turns the simulator into an SDK: the pattern language and the compiler as separate layers, classical
  control as data in the IR, device targets, a backend registry, new reference libraries (Piquasso,
  qlustrix, graphix), NumPy and SciPy as the only run-time dependencies, an assessment before any
  tensor-network code, a native qubit engine, and the new session numbering. `docs/design/roadmap.md`
  is rewritten as v2. The subpackages `polygauss`, `qubit`, `mbqc` and `compiler` are registered in
  the layer map, and `KNOWN_FEATURES` lists the features of roadmap v2 (`networks` becomes
  `graphs`; `feedforward`, `execution`, `circuits`, the qubit features, `targets`, `compiler`,
  `time_multiplexing` and `polygauss` are new).
- **Test documentation.** `docs/testing/strategy.md` (kinds of test, references, origin of each
  tolerance, reproducibility, how to add a test) and `docs/testing/catalog.md`, generated from the
  suite by `tools/build_test_catalog.py`: every test with what it verifies, its reference, its
  tolerances and its cases. `tests/traceability.py` relates each feature to its test modules and
  guide page. Every test has a docstring saying what it verifies and against what. The suite fails
  when a feature has no tests, a test module has no feature, a test has no docstring, or the
  catalogue is out of date.
- **User guide and tutorials for S02–S11.** Eight guide pages in `docs/guide` (conventions, states,
  gates, channels and the ledger, measurements, programs and backends, photon counting, sources),
  each with the physics, the representation, examples that assert their values (run by
  `tools/check_doc_examples.py`) and the pitfalls with the comparison to The Walrus and MrMustard.
  Five tutorial notebooks in `notebooks/`, committed with outputs, each ending with a `checks`
  table verified by `tools/run_notebooks.py`: a lossy squeezer and its ledger; homodyne and
  heterodyne with a realistic detector; one program on three backends; heralded single photons;
  from a pump spectrum to squeezed supermodes.
- **Guide book** — `docs/book/qassian-guide.tex` and its PDF: the conception of the SDK, the
  mathematics, the algorithms (pseudocode), the simulation framework, the source models and the
  experimental conditions, for S00–S11. `tools/build_book.py` computes every number quoted in the
  text (asserted against a closed form), draws the data figures, runs the examples of
  `docs/book/listings` and compiles the PDF; `--check` is a gate.
- **S11** — sources (feature `sources`; subpackage `qassian.hardware`, layer 3). `qassian.core.units`:
  SI scale factors and laboratory conversions (wavelength ↔ ω, Δλ ↔ Δω, Hz ↔ rad/s, dB/cm ↔ κ,
  intensity FWHM ↔ amplitude σ). `qassian.hardware.jsa`: `FrequencyGrid` (`centered`, `auto`),
  `Pump` (`gaussian` with chirp, `sampled`), `PhaseMatching` (`sinc`, `gaussian`; GVM and GVD
  parameters, no Sellmeier data), `joint_spectral_amplitude`, `schmidt_decomposition` →
  `Supermodes` (Schmidt coefficients and number, mode functions, truncation, pixel coupling `Z`);
  degenerate type-0/I only, type-II refused. `qassian.hardware.sources`: `SPOPO` (`from_cavity`:
  repetition rate, output coupler, loss; threshold, escape efficiency, linewidth; `spectrum`,
  `output` at an analysis frequency), `Waveguide` (distributed loss solved exactly per supermode,
  output coupling, `effective_transmissivity`), `SourceOutput` (state, `NoiseLedger`,
  `quadrature_db`, `in_pixel_basis`). `qassian.hardware.excess`: `ExcessNoise` (phase-sensitive
  excess antisqueezing, gain fluctuations with exact second moments), `calibrate` (squeezing /
  antisqueezing in dB → r, η, excess). Oracle `qassian.reference.sources` (input–output theory of
  the OPO, pixel-basis squeezer, Van Loan solution of the lossy Lyapunov equation). Contract tests
  of the emitted states against qttlind, The Walrus and MrMustard (waveguide as Strang slices).
- **S10** — photon counting (feature `photon_counting`). `qassian.core.hafnian`: `permanent`
  (Glynn, Gray code), `hafnian` (power trace, or subset recursion), `loop_hafnian`, `torontonian`.
  `qassian.gaussian.photon`: `husimi_parameters`, `pattern_probability`, `fock_density_matrix`
  (loop-hafnian recurrence), `pnr_distribution` (efficiency, Poissonian dark counts),
  `click_probability` / `click_distribution` (efficiency, dark clicks), `herald` (heralded
  non-Gaussian states with realistic detectors). IR measurements `PNR` and `Threshold`, run by the
  Fock backend (sampled or post-selected). Brute-force and closed-form tests; contract tests against
  `qttlind.gaussian.hafnian` / `.fock`, The Walrus (`hafnian`, `perm`, `tor`, `probabilities`,
  `density_matrix`, `threshold_detection_prob`) and MrMustard's `PNRDetector` and
  `ThresholdDetector` (bridge on MrMustard's TensorFlow backend). One MrMustard error pinned as a
  strict xfail: its threshold dark-click kernel.
- **S09** — `qassian.backends` (feature `backends`): `Backend` protocol, `Result` (state, register
  modes, outcomes with densities, noise ledger), `GaussianBackend(engine="qassian" | "qttlind")`
  (the D2 switch; qassian's engine books every channel in a `NoiseLedger`), dense `FockBackend`
  (`FockState`; every IR operation including Fock states, Kerr and exact phase noise; Clements and
  Bloch–Messiah for interferometers and general Gaussian unitaries; Kraus forms of every
  phase-insensitive channel; homodyne sampling; `CutoffWarning`), dispatcher `select_backend` /
  `run`. Same programs agree on the three engines; against MrMustard (lab circuits, its Fock
  conversion and Fock simulation) and The Walrus (`density_matrix`). `NoiseLedger.gate` accepts a
  displacement (`shift`).
- **S08** — `qassian.ir` (feature `ir`): `Op` validated against the registry `SPECS` (preparations
  Vacuum, Coherent, Squeezed, Thermal, Fock; gates D, R, S, P, F, BS, S2, CZ, CX, Interferometer,
  Symplectic, Kerr; channels Loss, Amplifier, AdditiveNoise, PhaseNoise; measurements Homodyne,
  Heterodyne), with noise-ledger provenance; `Parameter` placeholders; immutable `Program`
  (named `Mode` register, `>>` composition in time order, `bind`, measured-mode tracking and
  reuse checks, Gaussianity) and its versioned JSON form (`qassian.ir/1`). Hypothesis round trips.
- **S07** — `qassian.gaussian.measure`: `general_dyne` (any Gaussian measurement `y = L r_A + ξ`),
  `homodyne` (any angle, one or several modes jointly), `heterodyne` (outcome `α`, density per
  `d²α`), `homodyne_lo` (local oscillator in any mode function), `homodyne_density`,
  `sample_homodyne`; detector efficiency and electronic noise (`homodyne_noise`). Tested against the
  Fock oracle (conditional states, Husimi densities), against explicit optical models of the
  detector (loss + noise + ideal homodyne; the eight-port heterodyne), and against
  `qttlind.gaussian.measure`. Features `gaussian`, `channels` and `gaussian_measure` are now listed
  in `qassian.FEATURES`.
- **Reference baselines (S07)** — The Walrus and MrMustard are compared with every Gaussian / CV
  feature from now on. MrMustard 0.7.3 runs in its own environment
  (`tools/setup_reference_envs.sh`, git-ignored `.reference-envs/`) behind a JSON-lines bridge
  (`tests/reference/mrmustard_bridge.py`), marker `mrmustard`; new contract files
  `test_contract_mrmustard.py` (gates, states, purity, mixed fidelity, photon numbers, entropy,
  log-negativity, channels, CPTP application, composition, homodyne and heterodyne conditioning)
  and `test_contract_thewalrus_gaussian.py` (gates, `expand`, states, fidelity, entropy, photon
  moments, vacuum element, reduction, validity, log-negativity, loss). Four MrMustard errors were
  found and pinned as strict xfails (multimode symplectic eigenvalues and hence entropy and
  log-negativity, the photon-number covariance of displaced correlated modes, channel
  composition), plus documented differences (two-mode squeezing phase, units, finite-squeezing
  homodyne, The Walrus' `reduced_gaussian` ordering). `docs/design/equivalence.md` is now the
  four-way report (qttlind, The Walrus, MrMustard, oracle); CI job `reference-baselines` runs
  these comparisons with no skips allowed.
- **S06** — `qassian.gaussian.GaussianChannel` `(X, Y, c)`: complete-positivity check, `then`,
  `tensor`, `embed`, `apply`; `loss`, `amplifier`, `additive_noise`, `from_transfer` (lossy linear
  optics), `from_ancilla` (gate with an ancilla, traced out), `from_symplectic`, `identity`.
  `channels.phase_diffusion` (moment-matched, `ApproximationWarning`). **`NoiseLedger`**: exact
  decomposition of the output covariance into the signal and each component's noise carried
  forward to the output, by component or kind; transmissivities; quadrature budgets in shot-noise
  units; `db_recovered` what-if view (non-additive, labelled). Tested against the Fock oracle (loss
  Kraus map, amplifier as a traced two-mode squeezer, exact dephasing), closed forms, Hypothesis
  chains (ledger sum and direct application agree to 1e-11), qttlind (`loss`, `amplifier`,
  `thermal_noise`, `check_channel`) and The Walrus (`loss`, `passive_transformation`).
- **S05** — `qassian.gaussian.symplectic`: the gate matrices of the conventions (re-exported),
  `from_hamiltonian` (`exp(−itH)` → `expm(tΩH)`), `is_passive`, `unitary_from_passive`,
  `random_interferometer` (Haar), `random_symplectic`; **Clements mesh** `clements(U)` (rectangular,
  `N(N−1)/2` cells of `BS(θ, 0)·R(φ)`, depth `N`, output phases; `gates()` in time order);
  **state preparation** `preparation(state)` (thermal → `I(U₂)` → squeezers → `I(U₁)` →
  displacement); **mode-basis change** `change_basis(state, U)` (supermodes, pulse shapes).
  `qassian.gaussian.ops`: `apply_symplectic`, `displace`, `rotate`, `squeeze`, `beamsplitter`,
  `two_mode_squeeze`, `interferometer`, `cz`, `cx`, `shear`, `fourier`. Tested against the Fock
  oracle (Heisenberg map of `exp(−itĤ)`, gate sequences on density matrices), on Haar-random and
  degenerate unitaries (identity, permutations, phases, DFT), and against `qttlind.gaussian.ops`
  (3 contract tests, including qassian's Clements mesh executed with qttlind's gates).
- **S04** — `qassian.gaussian.GaussianState`: an immutable mean and covariance, validated against
  the uncertainty principle (`PhysicalityError`). Constructors `vacuum`, `coherent`, `thermal`,
  `squeezed` (multimode), `two_mode_squeezed`, `from_symplectic(S, nu, mean)`, `product`,
  `from_hbar`, `from_xpxp`; `reduce`, `tensor`, `to_hbar`, `to_xpxp`, `isclose`; symplectic
  eigenvalues, purity, entropy, mean photons, photon covariance, complex moments; overlap and
  general **mixed-state fidelity** (pure Williamson modes projected out exactly, then Banchi,
  Braunstein, Pirandola 2015 on eigenvalues, no matrix square root: 1e-13–1e-11 relative, also
  with pure modes entangled with mixed ones); log-negativity; multimode Wigner function and single-mode
  grids; vacuum probability. `core.linalg.eigvals` (general eigenvalues). Tested against the
  Fock oracle (density matrices built from generators and Kraus maps), against closed forms
  (thermal and Scutaru fidelities, products) on Hypothesis states, and against
  `qttlind.gaussian.states/measure` (7 contract tests).
- **S03b** — comparison with The Walrus, Strawberry Fields and MrMustard (CONVENTIONS.md,
  "Comparison with other libraries"): result layout, ordering, block order and gauge of Williamson,
  Bloch–Messiah, Takagi and the symplectic eigenvalues, side by side. Optional extra `compare`
  (The Walrus 0.22) and marker `thewalrus`: 10 contract tests compute the matrix relating each
  qassian factor to The Walrus's and require exactly the expected form (ordering, the π/2 block swap
  of Bloch–Messiah, a gauge rotation inside degenerate groups). Two new tests of qassian's gauge:
  invariance under ħ rescaling and covariance under mode relabelling.
- **S03** — `qassian.core.linalg` (feature `linalg`), the only module calling LAPACK: `eigh`,
  `eigvalsh`, `svd` (gesdd → gesvd fallback), `solve`, `inv`, `cholesky`, `logdet_pd`, `sqrtm_psd`,
  `expm`, `qr`, `polar`, `timed()` statistics per kernel; `symplectic_eigenvalues`, `williamson`,
  `bloch_messiah` (supermodes; orthogonal symplectic factors to round-off), `takagi`,
  `degenerate_groups`, `nearest_physical_covariance`. Degenerate groups are reported and their gauge
  is fixed by orthogonal Procrustes against a reference basis (`reference=`), so results are
  reproducible and sweeps continuous. Tested on Hypothesis inputs incl. degenerate, rank-deficient
  and ill-conditioned spectra; contract test of ν against qttlind.
- **S02** — `qassian.core.conventions` (feature `conventions`): Ω, mode indices, xxpp↔xpxp,
  complex basis, ħ / shot-noise / dB conversions, `symplectic_from_bogoliubov`, `is_symplectic`,
  `embed`, the gates D, R, S, BS, S2, interferometer, CZ(A), CX, P, F (= R(π/2)), the homodyne
  vector and the loss channel `(X, Y)`. `qassian.reference.fock_dense`: an independent
  truncated-Fock oracle that measures symplectic matrices from the generators (dense, or with
  `expm_multiply` for three modes) and rejects non-Gaussian gates. Every rule is tested twice
  (conventions vs oracle, Hypothesis) and against qttlind (`tests/contract`, 19 contract tests).
- **S01** — `qassian.errors` (`QassianError`; `InputError`, `ShapeError`, `PhysicalityError`,
  `CalibrationError`, `ConvergenceError`; `QassianWarning`, `ApproximationWarning`, `CutoffWarning`),
  feature flags `FEATURES` / `KNOWN_FEATURES` / `require`, the layer map `qassian._layers`, and
  guard tests that parse every module: layer rule, qttlind confined to `backends` (and qassian
  importable without it), LAPACK seam, no legacy global RNG, docstrings / `__all__` / numpydoc
  *Parameters*. qassian warnings fail the tests unless expected.
- **S00** — package scaffold in the monorepo: `pyproject.toml` (setuptools, Python ≥ 3.12,
  NumPy/SciPy only, optional `qttlind` extra, private classifiers), proprietary licence, test
  configuration (`slow`, `qttlind`, `repro` markers; seeded `rng`), Sphinx documentation skeleton,
  architecture decision records D1–D8, notebook and doc-example runners.

### Fixed

- Drawings show which mode of a CX is the control: `CX(1, 0)` was drawn as `CX(0, 1)`. The dot is now on the control
  and the ring on the target in both styles, marked `●` and `⊕` in text.
- The docstring example of `mbqc.graphs` (S14) was never run: its module is now doctested.
- `core.conventions.cz` reported a complex or non-symmetric matrix as "got shape (2, 2)"; each
  problem now has its own message.
- `core.linalg.nearest_physical_covariance` returned a projected matrix for a physical input whose
  pure mode came out of Williamson as `ν = ½ − 3e-14` (LAPACK round-off; seen with the locked NumPy
  2.5 / SciPy 1.18). Eigenvalues within `atol · max(1, max|V|)` of the floor (new argument, default
  `1e-12`) now count as physical.
  A negative or non-finite `atol` now raises `InputError`.
- S11 review (`fix/S11-review`):
  - `hardware.jsa.Pump.sampled` set `half_width` to the extent of the samples instead of the HWHM
    of `|α|²`, so `FrequencyGrid.auto` gave a narrow sampled pump a grid that did not resolve it,
    silently. The half-maximum crossings are now solved on the linear interpolation; `half_width`
    and the new `center` span every peak above half maximum (the grid's span is shifted by
    `|center|/2`, so an off-centre pump stays on it).
  - `Pump` has a `resolution_width` (the narrowest peak's HWHM, shortened by a turning phase:
    `1/max|dφ/dΩ₊|` over the peaks and their crossings; `min(h, 1/(|c| h))` for a chirp `c`), and
    `FrequencyGrid.auto` sizes its step from the main-lobe scale of the JSA (pump, phase matching
    along both diagonals).
  - `PhaseMatching.half_width_sum` took `min(π/|τ|, √(2π/|b|))`, which overestimates the first
    zero when GVM and the quadratic term are both present; it is now the exact closest zero
    `2π/(|τ| + √(τ² + 2π|b|))`. Its docstring stated the wrong level for the Gaussian shape
    (`exp(−γπ²) ≈ 0.149`, not `1/e`).
  - `hardware.excess.calibrate(efficiency=None)` returned a negative `r` and efficiency for data in
    the `rtol` band of a pure state, divided by zero for very weak squeezing, and lost precision
    for weak squeezing (relative error 5e-5 at `r = 1e-6`). Both branches now form the differences
    from the dB values without cancellation; the band is read as a pure state (`η = 1`,
    `r = ¼ ln(V₊/V₋)`), and a squeezing too weak to fit in double precision raises
    `CalibrationError`. `rtol` is validated.
  - `Supermodes` and `SourceOutput` compare and hash by identity: the generated `__eq__` compared
    arrays and raised, which also broke `==` and `hash` on `SPOPO` and `Waveguide`.
  - `FrequencyGrid.auto` validates `points_per_width` and `max_points`; every scalar validation of
    `core.conventions`, `core.units`, `core.linalg` and `hardware` goes through `core._checks`,
    so non-numeric input (also NumPy booleans and complex numbers) raises `InputError` instead of a
    bare `ValueError` or a silent truncation; sizes accept NumPy integers and 0-d arrays. `Waveguide.output`
    averages both propagation-noise components in one Gauss–Hermite pass (`gain_average` accepts
    an output with a leading axis), and the per-mode loss is built from `conventions.loss_xy`.
