# Development plan and status

Each session is one branch, merged when every gate is green and reviewed by the owner before the
next one starts. The detailed content of every session (deliverables, verification, planned
check-ins) is in [`packages/qassian/docs/design/roadmap.md`](packages/qassian/docs/design/roadmap.md).

| M | session | content | status |
| --- | --- | --- | --- |
| M0 | S00 | monorepo (qttlind with history), qassian scaffold, CI, docs, decision records | **done** |
| M0 | S01 | errors, feature flags, layer-rule and LAPACK-seam guard tests | **done** |
| M0 | S02 | conventions + independent oracle, [tested] rules, contract-test harness vs qttlind | **done** |
| M1 | S03 | `core.linalg`: Williamson, Takagi, Bloch–Messiah, stable logdet, physical projection | **done** |
| M1 | S03b | decompositions compared with The Walrus / Strawberry Fields / MrMustard; contract tests vs The Walrus | **done** |
| M1 | S04 | `GaussianState` | **done** |
| M1 | S05 | symplectic library (incl. Clements) | **done** |
| M1 | S06 | channels `(X, Y)` + `NoiseLedger` | **done** |
| M1 | S07 | multimode homodyne / heterodyne; full Gaussian contract suite vs `qttlind.gaussian`; reference baselines (The Walrus, MrMustard) | **done** |
| M2 | S08 | IR: `Program`, `Op` | **done** |
| M2 | S09 | backend protocol; qassian and qttlind Gaussian backends (switch); dense Fock backend | **done** |
| M2 | S10 | PNR / click detectors; hafnians; heralding | **done** |
| M3 | S11 | sources: JSA → Schmidt supermodes, SPOPO, single-pass waveguide with distributed loss, excess antisqueezing | **done** |
| M3 | S12–S15 | mode bases and pulse shaper, detectors and phase noise, TOML setups, R1/R3 | next |
| M4 | S16–S19 | networks, MBQC and feed-forward, routing, R2/R6/R10 | |
| M5 | S20–S24 | Fock/LCG, MPS, subtraction hardware, cats/GKP, R5/R11 | |
| M6 | S25–S28 | noisy GBS, reservoir computing, QML, R7/R8 | |
| M7 | S29–S32 | `LindbladSpec`, Lyapunov, MPS trajectories, qttlind comb adapter, R12 | |
| M8 | S33–S35 | characterisation, R4/R9 | |
| M9 | S36–S38 | docs and notebooks, benchmarks, v1.0.0 | |
