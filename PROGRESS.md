# Development plan and status

Each session is one branch, merged when every gate is green and reviewed by the owner before the
next one starts. The detailed content of every session (deliverables, verification, planned
check-ins) is in [`packages/qassian/docs/design/roadmap.md`](packages/qassian/docs/design/roadmap.md) (v2,
decision D17).

| phase | session | content | status |
| --- | --- | --- | --- |
| M0 | S00–S02 | monorepo, scaffold, errors, layer guards, conventions, Fock oracle | **done** |
| M1 | S03–S07 | `core.linalg`, `GaussianState`, symplectic library, channels and ledger, measurements | **done** |
| M2 | S08–S10 | IR, Gaussian and Fock backends, photon counting | **done** |
| M3 | S11 | sources: supermodes, SPOPO, waveguide, excess antisqueezing | **done** |
| A | A0–A2 | audit and rename, user guide and tutorials, guide book, test strategy and catalogue | **done** |
| A | A3 | design records D9–D17, roadmap v2, new subpackages and features registered | **done** |
| B | S12 | IR v2 with feed-forward (polynomial expressions of outcomes, D18) | **done** |
| B | S13 | execution model: shots, outcome policies, backend registry, shaped local oscillator | **done** |
| B | S14 | graphs: weighted graph states, nullifiers, witnesses, graph rules | **done** |
| B | V1 | visualisation: scene, SVG/TikZ/text renderers, circuit view, graph view (D19) | **done** |
| B | S15 | patterns: commands, open graphs, standard form, ideal lowering, gadgets, qlustrix baseline, pattern view | **done** |
| B | S16 | CV flow: search, L2 and L1 corrections, causal flow, flow to pattern, signal shifting, space, flow view, qlustrix and graphix baselines | **done** |
| B | S17 | circuits: logical circuits, transpilation, exact map of a pattern with its ledger, pre-contraction, circuit view | **done** |
| B | S18 | interactive pattern view, samplers and sweeps | **done** |
| Q | Q1 | qubits: state vector, density matrix, gates, measurement planes, Cliffords, conditional Paulis, channels, qubit backends, graphix baseline | **done** |
| Q | Q2 | qubit patterns: commands N, E, M, X, Z, C with domains, standard form, signal shifting, lowering to qubit programs, graphix baseline | **done** |
| Q | Q3 | qubit flows: GF(2) algebra, causal flow, g-flow, Pauli flow, flow to pattern and back, flow view, graphix baseline | **done** |
| Q | Q4 | stabiliser states and backend, removal of Pauli measurements, space minimisation, graphix baseline | **done** |
| Q | Q5 | qubit circuits: RZZ and CCX, free parameters in patterns, transpilation, circuit of a causal flow, OpenQASM 3 export, graphix and qiskit baselines | **done** |
| Q | Q6–Q7 | qubit engine: noise, GKP bridge | Q6 next |
| C | S19–S25, V2 | mode bases and shaper, phase matching, detectors, targets, compilation to the platform, platform view (V2, after S23), reproductions, time multiplexing | |
| D | S26 | routing in complex networks | |
| E | S27–S32, TN0 | Fock layer, LCG, Gaussian × polynomial, subtraction hardware, tensor-network assessment, non-Gaussian MBQC | |
| F | S33+ | reservoir computing, QML, GBS, Lindblad and qttlind adapter, characterisation | |
| G | — | backend selection, benchmarks, v1.0.0 | |
