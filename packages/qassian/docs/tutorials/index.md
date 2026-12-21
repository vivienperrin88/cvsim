# Tutorials

Each tutorial is a notebook that tells one story from start to finish, runs in a few seconds to a
minute, sets its seed in the first cell and prints the versions it ran with. Each ends with a
`checks` table comparing every value it relies on with an independent reference (a closed form, a
second engine, brute force, or a statistical bound at five standard errors);
`tools/run_notebooks.py` fails if any check fails. The notebooks are committed with their outputs.

```{toctree}
:maxdepth: 1

notebooks/01_lossy_squeezer_and_noise_ledger
notebooks/02_homodyne_and_heterodyne_with_a_real_detector
notebooks/03_one_program_three_backends
notebooks/04_heralded_single_photons
notebooks/05_from_a_pump_spectrum_to_squeezed_supermodes
notebooks/06_teleportation_with_feed_forward
notebooks/07_a_shaped_local_oscillator_shot_by_shot
notebooks/08_a_cluster_state_from_squeezers_to_certified_resource
notebooks/09_a_first_measurement_based_gate
notebooks/10_which_corrections_cv_flow_on_a_graph
notebooks/11_from_a_circuit_to_a_pattern
notebooks/12_a_first_cv_mbqc_program
notebooks/13_gate_noise_against_squeezing_a_sweep
notebooks/14_any_single_qubit_gate_on_a_cluster_chain
notebooks/15_the_measurement_calculus_a_chain_and_a_cnot
notebooks/16_which_outcomes_can_be_corrected_qubit_flows
notebooks/17_doing_the_clifford_part_first
notebooks/18_one_circuit_many_angles
```

| Tutorial | Features | Guide page |
| --- | --- | --- |
| A lossy squeezer and its noise ledger | states, loss, `NoiseLedger`, what-if decibels | [states](../guide/states.md), [channels](../guide/channels.md) |
| Homodyne and heterodyne with a realistic detector | conditioning, detector model, sampling, shaped local oscillator | [measurements](../guide/measurements.md) |
| One program on three backends | `ir.Program`, Gaussian engines, Fock backend, cutoff | [programs](../guide/programs.md) |
| Heralded single photons | photon statistics, `herald`, detector efficiency and dark counts | [photon counting](../guide/photon_counting.md) |
| From a pump spectrum to squeezed supermodes | JSA, supermodes, SPOPO, waveguide, calibration | [sources](../guide/sources.md) |
| Teleporting a coherent state with feed-forward | labelled outcomes, expressions, `X` and `Z` corrections, gain, detector efficiency, the CZ wire | [feed-forward](../guide/feedforward.md) |
| A shaped local oscillator, shot by shot | `HomodyneLO` on a comb's pixels, shots, mode mismatch as loss, the registry, the zero branch | [programs and backends](../guide/programs.md) |
| A cluster state, from squeezers to a certified resource | grid graphs, canonical and interferometer cluster states, the Gaussian graph Z, nullifiers under loss, witnesses on every cut, graph rules of a measurement | [graphs](../guide/graphs.md) |
| A first measurement-based gate | patterns, the wire and its exact finite-squeezing state, noise and fidelity against squeezing, shots with corrections, a chain in standard form, the CZ gadget, pattern drawings | [patterns](../guide/patterns.md) |
| Which corrections? CV flow on a graph | the paper's example, brute force over orders, causal against CV flow, determinism against squeezing, L1 and L2 corrections, signal shifting, space minimisation, flow drawings | [CV flow](../guide/flows.md), [patterns](../guide/patterns.md) |
| From a circuit to a pattern: the noise of a measurement-based gate | circuits, transpilation, the exact map against sampled shots, squeezing needed for a gate, the noise ledger by ancilla, pre-contraction | [circuits](../guide/circuits.md) |
| A first CV-MBQC program, end to end | a circuit, its pattern and flow, the step-by-step view of the Gaussian graph, shots against the exact map, fidelity, pre-contraction | [circuits](../guide/circuits.md), [visualisation](../guide/visualisation.md) |
| Gate noise against squeezing: a sweep over random gates | random circuits, seeded sweeps over squeezing and wire steps, the $e^{-2r}$ law circuit by circuit, JSON round trip, rerunning one trial | [experiments](../guide/experiments.md), [circuits](../guide/circuits.md) |
| Any single-qubit gate on a cluster chain | qubit programs, measurements in the XY plane with adapted angles, byproducts and corrections, every outcome branch, shots, the Clifford table, depolarising noise on the density-matrix backend | [qubits](../guide/qubits.md) |
| The measurement calculus: a chain and a CNOT as qubit patterns | qubit patterns, corrections at once, standard form, signal shifting recovering tutorial 14's byproducts, the CNOT pattern on every branch and shot by shot, a pattern with no standard form, JSON | [qubit patterns](../guide/qubit_patterns.md) |
| Which outcomes can be corrected? Qubit flows | the effect of uncorrected outcomes, causal flow, generalised flow and Pauli flow from the search, the CNOT in one round, rounds of a chain against its Clifford angles, the flow read back from a pattern, g-flow against CV flow | [qubit flows](../guide/qubit_flows.md), [CV flow](../guide/flows.md) |
| Doing the Clifford part first | local complementation, Pauli measurements as graph operations, removal of the Pauli measurements of a two-qubit computation, the branch it keeps, an outcome that must be 1, nodes alive at once before and after, 301 nodes on the stabiliser backend | [stabiliser states](../guide/stabilizer.md), [Pauli measurements](../guide/pauli_removal.md) |
| One circuit, many angles | a qubit circuit with free angles, its pattern, 26 nodes reduced to 12 before the angles are known, a landscape of 625 points against its formula, the circuit of the flow, OpenQASM | [qubit circuits](../guide/qubit_circuits.md), [Pauli measurements](../guide/pauli_removal.md) |

Reproductions of published experiments arrive with the hardware layer; they will run in quick mode
by default and at full size with `QASSIAN_PAPER_SIZE=1`.
