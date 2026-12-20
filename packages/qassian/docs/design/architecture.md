# Architecture and design decisions

This page records **what** qassian computes, **how** the library is organised, and **why**. Decisions
are *architecture decision records* (context → decision → consequences), numbered D1, D2, … and
never rewritten: a changed decision gets a new record that supersedes the old one.

## 1. The problem

Multimode CV experiments, typified by frequency-comb and pulse-by-pulse platforms, produce tens to
thousands of squeezed modes from one source (a synchronously pumped OPO or a single-pass
waveguide), entangle them through a choice of **measurement basis** (pulse shaping of the local
oscillator) rather than through gates, and add non-Gaussianity by **mode-selective** photon
subtraction. What limits them is a long list of small imperfections: escape efficiency, spectral
impurity, local-oscillator mode mismatch, detector efficiency and electronic noise, phase-lock
jitter, cross-talk between pulses, feed-forward latency.

A simulator for this platform must therefore (i) be exact and fast for multimode Gaussian states,
(ii) describe modes by their **spectral/temporal shape**, not just an index, (iii) account for every
imperfection separately, and (iv) reach non-Gaussian and open-system dynamics when needed.

qttlind already covers (iv) with its quantics comb and covers (i) for mode-indexed circuits; its CV
design record states explicitly that it does not cover multimode spectral decompositions or mode
mismatch beyond extra modes and loss (`packages/qttlind/docs/design/cv_design.md`, §5). That gap is
qassian's purpose.

## 2. Requirements

| # | Requirement | Consequence |
| --- | --- | --- |
| R1 | Every number must be checkable. | Independent dense oracle; **two** independent Gaussian engines compared (D2). |
| R2 | Every imperfection must be attributable. | Channels carry provenance; a `NoiseLedger` books their contributions. |
| R3 | Modes are spectral objects. | Mode bases (Hermite–Gauss, pixel, supermode) are first-class; overlaps define mismatch. |
| R4 | Hardware is data. | Setups are serialisable component models (TOML), not code. |
| R5 | Same rigour and tooling as qttlind. | D3. |
| R6 | Non-Gaussian and Lindblad dynamics when needed. | Backend protocol; qttlind as an optional backend (D2). |

## 3. Layers

```
layer 4  viz          drawings of programs, graphs, patterns and compiled jobs; imported by nothing (D19)
         compiler     passes: pattern → pattern → program, for a target (D9, D11)
         protocols    routing · gbs · reservoir · qml · gkp
         experiments  target → program, noise-ledger reports, synthetic data, sweeps
         backends     registry with capabilities (D12) + gaussian · fock · lcg · polygauss
                      · qubit state vector, density matrix, stabiliser · qttlind (optional)
layer 3  hardware     sources · mode bases · pulse shaper · detectors · feed-forward · targets
         characterise estimation, physical projection, MLE, supermode retrieval, witnesses
layer 2  gaussian     states, symplectic library, channels (X, Y), multimode measurements
         mbqc         graphs, open graphs, patterns, flows and rewriting, CV and qubit (D9, D16)
         qubit        state vector, density matrix, Clifford group, stabiliser simulator (D16)
         fock · lcg · polygauss    non-Gaussian representations
         mps          only if session TN0 decides for it (D15)
         lindblad     backend-agnostic LindbladSpec, Gaussian Lyapunov, dense reference
layer 1  core         conventions, units, linalg (the LAPACK seam), validation, RNG policy
         ir           operations and programs; v2 adds classical control (D10)
aside    reference    dense oracles: import NumPy/SciPy only, never qassian
         errors       exception and warning types, imported by everyone
```

Implemented today: `core`, `ir` (v2, with feed-forward and qubit operations), `gaussian`, `qubit`
(state vector, density matrix, stabiliser states, Cliffords, channels, Q1 and Q4), `mbqc` (graphs, CV and qubit patterns, CV and
qubit flows, removal of Pauli measurements, CV and qubit circuits),
`hardware` (sources only), `backends` (Gaussian, dense Fock, state vector, density matrix and stabiliser, with a
registry), `experiments` (samplers and sweeps) and `viz` (drawings and the step view). Every other name is registered in `qassian/_layers.py`, so that the
layer rule applies to it from its first module, and appears in `qassian.KNOWN_FEATURES` with the
session that delivers it.

**Dependency rule.** A module imports from its own layer or lower ones, never higher; `reference`
imports nothing from qassian. From S01 the rule is enforced by a test that parses every import.
Inside layer 2 the representations (`gaussian`, `qubit`) never import the pattern language
(`mbqc`): patterns use representations, not the reverse.

**Abstraction levels.** The layers above are import layers. A measurement-based computation is
also described at several levels of abstraction, from the algorithm down to the device; each level
has one home (D9, D11, D20):

| Level | What it holds | Home (layer) | Sessions |
| --- | --- | --- | --- |
| logical circuit | gates on logical modes (`Circuit`) or qubits (`QubitCircuit`) | `mbqc` (2) | S17, Q5 |
| encoding | GKP qubits in modes: qubit pattern → CV pattern | `mbqc` (2), states from `lcg` (2) | Q7, S28, S32 |
| graph and flow | open graphs, graph states, flows | `mbqc` (2) | S14, S16, Q3 |
| pattern | commands N, E, M, X, Z (and C for qubits); rewriting; removal of Pauli measurements; lowering to a program | `mbqc` (2) | S15, Q2, Q4 |
| compilation | passes for a target, corrections in post-processing | `compiler` (4) | S23, S25 |
| device | `Target` (description and calibration), component models | `hardware` (3) | S11, S19–S22 |
| physical program | `ir.Program`: preparations, gates, channels, measurements, feed-forward | `ir` (1) | S08, S12 |
| execution | backends and their registry | `backends` (4) | S09, S13 |
| drawing | views of every level | `viz` (4) | V1, V2 |

A *circuit* is always the logical object of `mbqc`; a *program* is always the physical `ir.Program`.

## 4. Design decisions

### D1. qassian complements qttlind; it does not duplicate its tensor networks

*Context.* qttlind provides quantics tensor trains, the purified comb, Kraus-map Lindblad
integration and a hybrid Gaussian/comb circuit executor. Re-implementing them would double the
maintenance for no gain.
*Decision.* qassian never re-implements the comb. Non-Gaussian, many-level and Lindblad problems that
exceed qassian's own small backends (dense Fock, LCG, native MPS) are delegated to qttlind through
an adapter in `qassian.backends.qttlind`.
*Consequences.* qttlind is an optional extra (`qassian[qttlind]`); everything else works with NumPy
and SciPy alone. Features qttlind lacks (an `interferometer` or general `(X, Y)` channel
instruction, multimode homodyne) are **worked around in the adapter** — Clements decomposition into
beam splitters and rotations, explicit refusal with a precise error otherwise — and will be listed
in `docs/design/qttlind_interface.md` (written with the adapter session, not yet present) for a
possible qttlind 2.1, decided later.

### D2. An independent Gaussian engine, cross-validated against qttlind's, and switchable

*Context.* Both libraries need an exact Gaussian engine. Re-using `qttlind.gaussian` would save
code; writing a second one, from the same conventions but sharing no code, gives a differential
test of both (the reasoning of qttlind's D19).
*Decision.* `qassian.gaussian` is written independently. A **contract test suite** (marker
`qttlind`) checks that the two engines agree on every gate, channel, measurement and figure of
merit, on hand-checked cases, on random multimode inputs and on Hypothesis-generated ones, to
round-off tolerances. A Gaussian **backend switch** (`backend="qassian"` default, or `"qttlind"`)
runs the same program on either engine.
*Consequences.* A convention drift or a bug in either library fails the contract suite, and the
dense oracle tells which side is wrong. The switch is only exposed for operations both engines
support; the others raise an `InputError` naming the missing operation.

### D3. qttlind's engineering rules apply unchanged

*Decision.* qassian adopts qttlind's decisions D1–D8 as they stand: pure Python on NumPy/SciPy;
plain arrays with documented axis orders and thin classes; methods return new objects; one seam to
LAPACK (`qassian.core.linalg`); conventions as code, tested twice; feature flags
(`qassian.FEATURES`, `qassian.require`); errors that fail early, loudly and specifically;
oracle-driven development. Same tools: uv, `src/` layout, setuptools, pytest with strict markers,
Hypothesis, ruff, mypy, pre-commit, Sphinx (furo, MyST-NB), GitHub Actions.
*Consequences.* A contributor of one package can review the other. qassian adds two **automated**
guards that qttlind enforces by review: the layer rule and the LAPACK seam are tests (S01).
mypy is stricter (`disallow_untyped_defs`), coverage has a floor (90 % of branches).

### D4. Same CV conventions as qttlind

*Decision.* ħ = 1, `x = (a + a†)/√2`, xxpp ordering, `V = ⟨{Δr, Δr}⟩/2`, vacuum `V = I/2`,
Strawberry-Fields gate generators, channels `d → X d`, `V → X V Xᵀ + Y`, homodyne of
`x_φ = cos φ x + sin φ p`.
*Consequences.* The contract tests of D2 are possible at all. The interview course package `cvq`
uses other squeezing and beam-splitter parametrisations; it stays a separate teaching code and is
not absorbed.

### D5. One repository, two packages

*Context.* qttlind is a backend of qassian and is developed by the same person.
*Decision.* A uv workspace: `packages/qttlind` (imported with its full history) and
`packages/qassian`, one `uv.lock`, CI and pre-commit at the root, each package checked from its own
directory with its own configuration.
*Consequences.* A change to qttlind and the qassian code that needs it can land in one branch. The
packages stay independently buildable: the CI wheel job installs each one alone.

### D6. Private by default

*Decision.* qassian is proprietary ("All rights reserved"); its metadata carries
`Private :: Do Not Upload`, which PyPI rejects, so it cannot be published by accident. qttlind
keeps its own MIT licence.

### D7. Noise is booked, not just applied

*Decision.* Every channel applied by qassian carries its provenance (component, imperfection kind);
a `NoiseLedger` records each one's contribution to the added noise and loss of every mode.
*Consequences.* A squeezing or fidelity budget can be decomposed term by term — exactly for
Gaussian channels, to first order otherwise, and labelled as such.

### D8. Development in sessions, with check-ins

*Decision.* The work is split into sessions S00–S38 (`PROGRESS.md`), each one branch with its tests
and changelog entry, merged with `--no-ff` only when every gate is green, and reviewed by the
project owner before the next session starts.

### D9. MBQC is a language; compilation is a separate layer

*Context.* The IR describes a circuit of operations on modes. A measurement-based program is a
graph and a measurement pattern whose meaning (determinism, the order of measurements, the
corrections, rewriting into a standard form) does not depend on any device. The review of
2026-11-14 found no place in the layers for such objects or for a compiler; both would otherwise
have fallen into `protocols`.
*Decision.* `qassian.mbqc` (layer 2) holds graphs, open graphs, patterns, flows and their
rewriting rules, for CV modes and, through `qassian.qubit`, for qubits (D16). It imports `core`,
`ir` and the representations of layer 2 only. `qassian.compiler` (layer 4) holds the passes: each
is a plain function from a pattern to a pattern, or from a pattern to an `ir.Program` for a
target (D11). The subpackage is named `compiler` rather than `compile` so that importing it never
shadows Python's built-in; the name of the user-facing function is decided in its session.
*Consequences.* A pattern can be built, checked and simulated without any hardware model;
hardware enters through compilation only. The last pass of every pipeline checks that the
compiled program equals the pattern on an ideal target.

### D10. Classical control is data in the IR

*Context.* A parameter of the IR cannot depend on an earlier measurement outcome, so feed-forward,
the heart of measurement-based computing, cannot be written as a program. A Python callable in a
parameter would make programs impossible to serialise, compare or check.
*Decision.* IR v2 adds references to earlier outcomes and expressions built from them: affine
combinations of outcomes with real coefficients and an offset, and a closed list of named
non-linear functions (such as the binning of GKP decoding), each added by the session that needs
it. A program checks at construction that every reference points to a measurement that comes
earlier. The JSON schema becomes `qassian.ir/2`; programs written as `qassian.ir/1` are still
read.
*Consequences.* Every backend evaluates the same expressions. A Gaussian program whose
feed-forward is affine stays Gaussian as a whole (an outcome-dependent displacement), which is
what lets the Gaussian map of a pattern be computed exactly, with its noise attributed step by
step.

### D11. A target drives compilation; devices are data

*Context.* The same pattern must run on an ideal machine, on the comb platform and on future set-ups
with other mode bases, other measurements and other delays. Requirement R4 says hardware is data.
*Decision.* A `Target` is a device description (modes and their bases, the operations and
measurements available, the feed-forward latency) and a calibration (losses, noise, squeezing
spectra), stored as TOML. The ideal *canonical* target (squeezed nodes, controlled-Z gates of any
weight, homodyne at any angle, instantaneous feed-forward) and the laboratory targets are files,
not code. This replaces the `Setup` and `compile(setup, protocol)` planned in the first roadmap.
*Consequences.* Compiler passes are tested on the canonical target first. A device constraint is
a property of a target, never a branch inside a pass.

### D12. Backends register with declared capabilities

*Context.* The dispatcher knows three names and chooses between them by rules written in its
code; a backend runs one shot. The LCG, Gaussian-times-polynomial, qubit and qttlind backends must
plug in without changing it, and measurement-based programs need many shots and a choice of what
to do with outcomes.
*Decision.* A registry maps a name to a backend factory, the capabilities it declares (operation
names, measurement kinds, feed-forward, maximum number of modes or cutoff) and an estimate of its
cost. `run` chooses among the registered backends; asking a backend for something it does not
declare raises an `InputError` naming the missing capability. Execution takes a number of shots
and an outcome policy: sample, post-select on given values, or follow a fixed branch.
*Consequences.* A new backend is a new module and one registration. The choice by cost estimate
comes with the release phase; until then the rule is the current one (Gaussian when possible,
otherwise dense Fock).

### D13. More reference baselines: Piquasso, qlustrix and graphix

*Context.* The Walrus, MrMustard and qttlind (D2) cover Gaussian states and Fock conversion. The
new layers need references of their own: a second Gaussian and Fock simulator with general-dyne
and photon-number detection (Piquasso), CV measurement-based patterns and CV flow (qlustrix), and
qubit patterns, flows and circuits (graphix).
*Decision.* Each gets a contract-test marker (`piquasso`, `qlustrix`, `graphix`), a convention
map established and tested before any comparison, and the treatment of D2: a disagreement is
settled by an oracle or a closed form, an upstream error becomes a strict `xfail` and a row of the
equivalence report. They are test-time dependencies only. qlustrix is distributed under GPL-3.0
and qassian is proprietary (D6): qlustrix is run only as a separate process in its own environment,
reached through a bridge like MrMustard's, and none of its source is read into or copied to
qassian, whose code follows the papers (Booth and Markham, Quantum 7, 1146, 2023, for CV flow) and
qlustrix's public documentation. The licence of Piquasso and of graphix is checked when their
marker is added; a copyleft licence gets the same arrangement.
*Consequences.* The rule that no contract test is skipped in the development environment extends
to the new markers. qlustrix needs Python 3.12 with MrMustard 1.0 or later, so it cannot share
the MrMustard 0.7.3 environment and gets one of its own.

### D14. Run-time dependencies stay NumPy and SciPy

*Context.* Graph libraries (networkx), plotting (matplotlib), data frames (pandas) and the reference
libraries would be convenient at run time and would make the package heavy and fragile.
*Decision.* qassian depends on NumPy and SciPy only. Graphs are qassian's own small adjacency-matrix
code. Converters to and from networkx and graphix, drawing and tabular export are optional extras,
imported only when called, with an error that names the extra to install.
*Consequences.* The test that the run-time dependencies are NumPy and SciPy stays valid. Code that
needs an extra is confined to the function that needs it.

### D15. Tensor networks: assess before building

*Context.* D1 lists a native MPS among qassian's own backends. Gaussian resource states and Gaussian
measurement-based computing are exact from covariances in O(M³) operations, where a tensor
network adds nothing. Mode-selective photon subtraction, the platform's non-Gaussian tool, is exact
in a Gaussian-times-polynomial representation (`polygauss`) whose cost grows with the number of
subtracted photons, not with the number of modes. qttlind already provides tensor networks for
Lindblad dynamics. A matrix product state could still help for long one-dimensional
time-multiplexed clusters with many non-Gaussian elements, and for qubit patterns of bounded width.
*Decision.* No native MPS code is written until session TN0 has produced a decision record with
numbers: the bond dimension and truncation error of the target Gaussian states, computed exactly
from the symplectic spectra of their bipartitions; the same for small non-Gaussian states by SVD of
dense Fock states; the list of workloads that no other backend can run; and, for qubit patterns,
their width after space minimisation compared with state-vector limits. TN0 ends with a go or
no-go for each use (CV MPS, qubit tensor network). This qualifies D1 on the native MPS.
*Consequences.* `mps` stays a registered name without code. TN0 is scheduled once its inputs exist
(the `polygauss` backend and the qubit Pauli preprocessing).

### D16. A native qubit MBQC engine next to the CV one

*Context.* The owner wants qubit measurement-based programming with the reach of graphix, in the
same package as the CV layer, and GKP-encoded qubits will connect the two.
*Decision.* `qassian.qubit` (layer 2) holds a state-vector and a density-matrix simulator, the
single-qubit Clifford group and a stabiliser (graph-state) simulator with local complementation.
Qubit patterns, open graphs and flows live in `qassian.mbqc` and share the graph, open-graph and
flow code with CV patterns: the flow search is written once over a field, GF(2) for qubits and
the reals for CV. graphix is the contract reference (D13). The engine is built after the CV slice,
which fixes the shared design first. Tensor-network simulation of patterns waits for D15.
*Consequences.* One pattern language, one set of rewriting rules and one drawing code for both
kinds of program. A change of the shared graph or flow code is tested against both qlustrix and
graphix.

### D17. Roadmap v2 replaces the session list of D8

*Context.* The plan of 2026-11-14 turns the simulator into a software development kit: a
programming layer, a compiler and a digital twin of the comb platform. The session list S12–S38 of
the first roadmap does not contain them.
*Decision.* `docs/design/roadmap.md` (v2) renumbers the sessions after S11 into phases: A
consolidate; B a thin end-to-end CV slice (S12–S18); Q the qubit engine (Q1–Q7); C the digital
twin of the platform (S19–S25); D routing (S26); E non-Gaussian representations and the
tensor-network assessment (S27–S32, TN0); F applications (S33 onwards); G release. Each row gives
the old number of the work it takes over. The rest of D8 stands: one branch per session, every
gate green, review by the owner before the next session. Each session opens with a review of the
whole repository.
*Consequences.* Session numbers quoted in code and documentation refer to roadmap v2.

### D18. Feed-forward expressions are polynomials of outcomes; Gaussianity is a property

*Context.* D10 made classical control data, with affine expressions of outcomes and named
non-linear functions. Affine expressions are enough for Gaussian measurement-based computing but
not beyond: when a correction passes through a measurement that includes a cubic phase, the
measurement parameters become quadratic in the earlier outcome
(`M^{α,β,γ} X(s) = M^{α+2βs+3γs², β+3γs, γ}`, the standardisation rule of qlustrix's
documentation), and deeper non-Gaussian gadgets give higher powers. The owner asked on 2026-11-17
that the pattern language not be restricted to Gaussian MBQC.
*Decision.* This extends D10. An expression is a polynomial of earlier outcomes with real
coefficients. It may stand for any real parameter of a gate, Gaussian or not, and for the angle of
a homodyne measurement; preparations, channels, detector parameters and matrices stay fixed.
Backends evaluate expressions shot by shot, so a backend runs every program whose operations it
supports, whatever its expressions. Whether a program's feed-forward is affine and acts only
through displacements is a *property* of the program, used by the methods that need it (the exact
Gaussian map of a pattern, S17), never a limit of the IR. Named non-linear functions remain the
extension D10 describes.
*Consequences.* Non-Gaussian patterns (cubic-phase gadgets, photon-counting measurements, GKP
corrections) can be written in the IR when their operations arrive, without a new schema. A
homodyne outcome enters expressions as a quadrature value in ħ = 1 units, a heterodyne outcome as
its two quadratures, a photon count or a click as a number; displacements controlled by outcomes
are the quadrature shifts `X(s)` and `Z(t)`, so that gains are those of the papers, without
factors of √2.

### D19. Visualisation is its own leaf subpackage, built on a scene that tests can read

*Context.* Roadmap v2 planned only the drawing of graphs, flows and patterns, as an optional extra
in S18. The owner asked on 2026-11-20 for drawings at every level: measurement patterns in the
conventions MBQC users know (graphix), the optical circuit of an IR program, and the job a
compiled program becomes on the platform. The libraries that draw these do not agree (read
2026-11-20). graphix draws open graphs and flows with matplotlib, nodes in columns by flow order,
corrections as arrows. Perceval draws photonic circuits as text, SVG, LaTeX/TikZ or matplotlib,
with a physical and a symbolic style. Strawberry Fields writes LaTeX circuits without
measurements. MrMustard draws states, not circuits. A drawing checked only by eye is not verified
(rule of S18), and matplotlib is not a run-time dependency (D14).
*Decision.* A new subpackage `qassian.viz` in layer 4, imported by no other subpackage. Every
view works in two steps. A *layout* turns the object into a **scene**: plain dataclasses of
nodes, wires, boxes, arrows and labels with their coordinates, computed with NumPy only and
deterministic (any random layout takes a seeded generator). A *renderer* turns the scene into a
format: **SVG** by default (no dependency; shown inline by Jupyter through `_repr_svg_` and
usable by the Sphinx guide), **TikZ** (for the guide book), **text** (for terminals and logs), and
matplotlib under the existing `plot` extra. Three views:

1. *graph and pattern view*: open graphs and patterns laid out in columns by flow order, measured
   first on the left, in graphix's style (dashed graph edges, correction arrows, measurement
   labels), with what CV adds: edge weights, homodyne angles and, as an option, the complex graph
   `Z` with its imaginary self-loops;
2. *circuit view*: one wire per mode of an `ir.Program`; preparations, gates, channels and
   measurements in a physical and a symbolic style; double lines from each labelled measurement
   to the parameters its expressions control (D10, D18);
3. *platform view*: what compilation produces for a target (D11): the mode basis, the squeezing
   spectrum, the local-oscillator masks, the interferometer as maps of `|U|` and `arg U`, the
   time-bin schedule and the noise budget.

A page `docs/guide/visualisation.md` fixes the visual conventions (shapes, line styles, colours
safe for colour-blind readers, light and dark themes) and maps them to graphix's and Perceval's.
Static drawings come first; an interactive HTML view that steps through a pattern is an optional
later addition (S18).
*Consequences.* Drawings are tested on the scene, by structure: every operation drawn once,
columns consistent with the flow order, every feed-forward line ending at its source
measurement, labels inside the drawing. The SVG and TikZ outputs are byte-for-byte reproducible,
so a few reference files catch unintended changes. The run-time dependencies stay NumPy and
SciPy. Session V1, after S14, delivers the scene, the renderers, the circuit view and the graph
view; S15–S17 extend the graph view to patterns, flows and circuits as they arrive; session V2,
after S23, delivers the platform view. The book draws its circuit and graph figures with the TikZ
renderer once V1 is merged.

### D20. Where circuits, lowering, GKP encoding and post-processed corrections live

*Context.* A check of the architecture against the levels of a measurement-based computation
(2026-11-21: logical circuit, encoding, graph and flow, pattern, physical program, device) found
every level a home but four placements unsettled. (1) S15 lowers a pattern "to a program on the
canonical target", but D11 makes targets data of `hardware` (layer 3), which `mbqc` (layer 2) may
not import. (2) S17 and Q5 add a `Circuit` without a home, and `ir.Program` is already a circuit of
operations, so the word had two meanings. (3) Q7 translates qubit patterns into GKP-encoded CV
patterns without a home. (4) On the comb platform every mode of a pulse is measured at once, so
corrections cannot be applied in real time; nothing said where they become classical
post-processing. qlustrix, the CV reference (D13), runs patterns directly on its backend and has
neither circuits, targets nor encodings.
*Decision.*
1. *Ideal lowering.* `mbqc` turns a pattern into an `ir.Program` without any `Target`: N becomes a
   squeezed preparation, E a CZ of the edge's weight, M a homodyne (later a non-Gaussian
   measurement) whose angle is an expression of earlier outcomes, X and Z the shifts `X(s)` and
   `Z(t)` (D18). Simulating a pattern means running its lowered program on a backend. The
   canonical target of D11 is defined as the target whose compilation gives this same program, and
   a compiler test checks it. Compilation for any target stays in `compiler`.
2. *Circuits are logical.* `Circuit` for CV modes (S17), `QubitCircuit` for qubits (Q5), and their
   transpilation to patterns live in `mbqc`; transpilation needs no device. A circuit can be lowered
   gate by gate to a program as the reference against which its pattern is tested; a program is
   never turned back into a circuit or a pattern. In code and documentation "circuit" means the
   logical object and "program" the physical one.
3. *GKP encoding is a translation between patterns.* `mbqc` maps a qubit pattern to a CV pattern:
   GKP preparations on the nodes, unit-weight CZs, homodyne measurements binned to bits (the binning
   is a named function of the IR, D10). The GKP states themselves come from `lcg` (layer 2). Qubit
   error-correcting codes and their decoders, above the encoding, are outside roadmap v2.
4. *Corrections in post-processing are a compiler pass.* For a target whose feed-forward latency is
   longer than the program allows, the compiler removes corrections that act only through
   displacements, with affine feed-forward (the property of D18), and applies them to the outcomes
   classically; any other correction makes compilation fail with a message naming the latency.
*Consequences.* The import rule is unchanged: `mbqc` imports `core`, `ir` and the representations
of layer 2. The table "Abstraction levels" of section 3 lists the homes. The roadmap rows S15,
S17, S23, Q5 and Q7 say where their objects live. Q7 delivers the translation and checks it in the
ideal limit; its simulation with finite-energy GKP states waits for S28 and S32. Contract tests
against qlustrix compare output states and fidelities, since the two packages reach them by
different routes.

## 5. Known deviations from this page

Recorded by the audit of S00–S11; each is removed by the session named.

| Deviation | Where | Resolved by |
| --- | --- | --- |
| `FockState`, a state representation (layer 2 by section 3), is defined in layer 4 next to the backend that uses it. | `qassian/backends/fock.py` | S27, which creates `qassian.fock` |
