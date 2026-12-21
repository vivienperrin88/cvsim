# Conventions

These choices are fixed once for the whole code base. They are **identical to qttlind's**
(`packages/qttlind/CONVENTIONS.md`, section *Continuous variables*) so that the two Gaussian
engines can be compared number for number (decision D2). Rules marked **[tested]** are implemented
twice, independently, in `qassian.core.conventions` and in the oracle `qassian.reference`, and
cross-checked by `tests/test_conventions.py`; when qttlind is installed, the contract tests also
compare them with qttlind.

## Numbers

* Scalars are double precision: covariances, means and symplectic matrices are `float64`,
  complex amplitudes and Fock-space objects `complex128`.
* ħ = 1 internally. `core.conventions.convert_hbar` converts to other conventions (Strawberry
  Fields and The Walrus use ħ = 2, vacuum `V = I`); `to_snu` gives shot-noise units (vacuum = 1),
  `db_from_variance` the noise level relative to the vacuum in dB (negative = squeezing),
  `db_from_r(r) = 20 log10(e) r` ≈ 8.686 r dB. **[tested]**

## Continuous variables

* **Quadratures** **[tested]**: `x = (a + a†)/√2`, `p = (a − a†)/(i√2)`, `[x, p] = i`; vacuum
  `V = I/2`.
* **Ordering** **[tested]**: `r = (x_1, …, x_M, p_1, …, p_M)` ("xxpp"); covariance
  `V_ij = ⟨{Δr_i, Δr_j}⟩/2`; `[r_i, r_j] = iΩ_ij`, `Ω = [[0, I], [−I, 0]]`. `to_xpxp` /
  `from_xpxp` reorder to `(x1, p1, x2, p2, …)`. Complex amplitudes: `(a, a†) = W r`,
  `W = [[I, iI], [I, −iI]]/√2`.
* **Fock spaces**: mode 0 is the most significant factor of the Kronecker product.
* **Gates** **[tested]**: a gate `U` with `U† a U = A a + B a†` acts as `μ → S μ`, `V → S V Sᵀ`,
  `S = [[Re(A+B), −Im(A−B)], [Im(A+B), Re(A−B)]]`.

  | gate | generator | `U† a U` | `S` |
  | --- | --- | --- | --- |
  | `D(α)` | `exp(α a† − ᾱ a)` | `a + α` | `μ → μ + √2 (Re α, Im α)` |
  | `X(s)` | `exp(−i s p)` | `a + s/√2` | `x → x + s`: `D(s/√2)` |
  | `Z(t)` | `exp(i t x)` | `a + i t/√2` | `p → p + t`: `D(i t/√2)` |
  | `R(θ)` | `exp(iθ n)` | `e^{iθ} a` | counter-clockwise rotation |
  | `S(r, φ)` | `exp((z̄ a² − z a†²)/2)`, `z = r e^{iφ}` | `cosh r a − e^{iφ} sinh r a†` | `φ = 0`: `diag(e^{−r}, e^{r})`; `x_{φ/2}` squeezed |
  | `BS(θ, φ)` | `exp(θ(e^{iφ} a b† − e^{−iφ} a† b))` | `cos θ a − e^{−iφ} sin θ b` | transmissivity `cos²θ` |
  | `S2(r, φ)` | `exp(z̄ ab − z a† b†)` | `cosh r a − e^{iφ} sinh r b†` | |
  | interferometer | `exp(i a† H a)`, `U = e^{iH}` | `Σ_k U_jk a_k` | `[[Re U, −Im U], [Im U, Re U]]` |
  | `CZ(A)` | `exp(i/2 Σ A_jk x_j x_k)` | `p → p + A x` | `[[I, 0], [A, I]]`; nullifiers `p − A x` |
  | `CX(g)` | `exp(−i g x_a p_b)` | `x_b → x_b + g x_a`, `p_a → p_a − g p_b` | |
  | `P(s)` | `exp(i s x²/2)` | `p → p + s x` | `[[1, 0], [s, 1]]` |
  | `F` | `R(π/2)` | `x → −p`, `p → x` | qttlind's `F` (unitary DFT) is `F†` |

* **Channels** **[tested]**: `μ → X μ`, `V → X V Xᵀ + Y`. Loss of transmissivity `η` into a
  thermal environment of `n̄` photons: `X = √η I`, `Y = (1 − η)(n̄ + ½) I`; the Lindblad equation
  with `L = √κ a` during `t` is this channel with `η = e^{−κt}`.
* **Homodyne** **[tested]**: measures `x_φ = cos φ x + sin φ p`, equivalently `R(−φ)` then `x`.
* **Oracle**: `qassian.reference.fock_dense` *measures* each gate's symplectic matrix in a truncated
  Fock space, `S = C (iΩ)^{-1}` with `C_ik = ⟨0|[U† r_i U, r_k]|0⟩`, and checks that `U† r U` is
  linear on probe states (a Kerr gate is rejected). It imports nothing from qassian.
* **Contract** (`tests/contract`, marker `qttlind`): every rule above agrees with
  `qttlind.gaussian` to a few ulps (closed forms) or 1e-12 (short computations).

## Feed-forward **[tested]**

`qassian.ir.expr`, decisions D10 and D18. A measurement op may carry a `label`; `ref(label)` and
arithmetic build a polynomial of earlier outcomes with real coefficients (`Poly`), accepted by the
parameters an operation declares `controlled`: the real parameters of gates and the angle of a
homodyne measurement. Preparations, channels, detector parameters, `D(α)` and matrices stay fixed.

* **Value of an outcome in an expression**: homodyne, the measured quadrature `x_φ` in ħ = 1 units,
  already divided by `√η` for a detector of efficiency `η`; heterodyne, its two quadratures
  `ref(h, "x") = √2 Re α`, `ref(h, "p") = √2 Im α` (`shift_from_alpha`), a heterodyne outcome
  having no single value; photon counting, the count; threshold detection, the click (0 or 1).
* **Corrections are quadrature shifts**: `X(s)` and `Z(t)` (table above), so that a gain written in a
  paper (`x → x + g m`) is the coefficient of the expression, without a factor of `√2`. `D(α)` cannot
  depend on outcomes.
* **References point backwards**: to a measurement earlier in the program; labels are unique; a
  heterodyne outcome is referred to by one of its quadratures, every other outcome without one.
* **Evaluation**: backends replace each expression by its value just before the operation runs
  (shot by shot), and refuse a value the parameter does not accept, naming the operation.
* **Affine feed-forward** (`Program.feedforward_is_affine`): every expression has degree at most one
  and acts on `X` or `Z`; a Gaussian program with such feed-forward is a Gaussian map as a whole. It
  is a property of the program, not a restriction of the IR.
* **Teleportation** (the reference of the tests): input on mode 0, `S2(r)` on modes (1, 2),
  `BS(π/4)` on (0, 1), homodyne of `x` on mode 1 (`u`) and of `p` on mode 0 (`v`), then
  `X(g√2 u)` and `Z(g√2 v)` on mode 2. With `g = tanh r` a coherent input `|α⟩` leaves exactly
  `|tanh(r) α⟩` for every outcome; with `g = 1` the output, averaged over outcomes, is the input
  plus noise `e^{−2r}` per quadrature, and tends to the input as `r → ∞`.
* **JSON**: schema `qassian.ir/2` writes `"label"` and `{"poly": [[coefficient, [[label, quadrature,
  power], …]], …]}`; `qassian.ir/1` is still read.

## Graphs and graph states **[tested]**

`qassian.mbqc`, roadmap S14, decision D9. Equation numbers are those of Menicucci, Flammia and van
Loock, Phys. Rev. A 83, 042335 (2011) [MFvL], whose conventions are qassian's except where "Sources
and errata" says otherwise.

* **Graph**: a symmetric adjacency matrix. Real weights `A_jk` are CZ strengths
  `exp(i A_jk q_j q_k)`, so the network is `CZ(A) = exp(i/2 qᵀ A q)`; a diagonal entry is a shear.
  Generators number nodes from 0, a grid row by row.
* **Cluster-state nodes are squeezed in `p`**: `S(r, π)`, `Var p = e^{−2r}/2`. The canonical cluster
  state is these squeezers followed by `CZ(A)`.
* **Nullifiers** `δ = p − A q`, as the rows `[−A | I]` acting on `(q, p)`. In the canonical state they
  are uncorrelated with variances `e^{−2r_j}/2`.
* **Gaussian graph** `Z = V + iU` of a pure state: `ψ(q) ∝ exp(i/2 qᵀ Z q)`, `(p − Z q)ψ = 0` (not
  `p − Z* q`; Fock oracle), `U > 0`, `Z = ⟨q qᵀ⟩⁻¹⟨q pᵀ⟩`, covariance [MFvL Eq. 2.19]. The vacuum is
  `iI`; the canonical cluster state is `A + i diag(e^{−2r_j})`; `cov(p − V q) = U/2`, and
  `½ tr U` is the approximation error. The mean is not part of `Z`.
* **Graph rules**: a gate `S = [[A, B], [C, D]]` maps `Z` to `(C + DZ)(A + BZ)⁻¹`; a homodyne of
  `x_φ = cos φ q + sin φ p` (the angle of `measure.homodyne`) is `R(−φ)` on the node, then deletion of
  its row and column. Measuring `q` deletes the node; measuring `p` leaves the Schur complement.
* **Squeezers and one interferometer**: equal `p`-squeezers then `L = exp(i arctan A) O`
  (`= (I + iA)(I + A²)^{−1/2} O`, `O` real orthogonal, given to `ops.interferometer`) give
  `Z = (A + iε)(I − iεA)⁻¹`, `ε = e^{−2r}`, for every `O`.
* **Witnesses**: for combinations `o = a · (q, p)` and parties `P`, a separable state has
  `Var o₁ + Var o₂ >= Σ_P |a_Pᵀ Ω b_P|`; for neighbouring nullifiers across a cut the bound is
  `2 |A_jk|` (vacuum variance `½`; "below 1" in papers whose vacuum variance is `¼`).

## Patterns **[tested]**

`qassian.mbqc`, roadmap S15, decisions D13 and D20. The commands and their parameters are those of
qlustrix's documentation, each defined here in qassian's conventions (ħ = 1, `[q, p] = i`):

* **`N(j, r, θ)`** prepares node `j` squeezed by `r` along `x_θ = cos θ q + sin θ p`: the state
  `S(r, 2θ)|0⟩`, since `S(r, φ)` squeezes `x_{φ/2}`. The default `θ = π/2` squeezes `p` (a cluster
  node, `S(r, π)`).
* **`E(i, j, w)`** is `exp(i w q_i q_j)`: `p_i → p_i + w q_j`, `p_j → p_j + w q_i`. Repeated edges add.
* **`M(j, α, β, γ)`** applies `U = e^{iαq} e^{iβq²} e^{iγq³}` to node `j`, then measures `p`. The
  outcome `m_j` is the measured value of `p` (label `m<j>`, `outcome(j)`). `e^{iβq²}` is `P(2β)`
  (`p → p + 2βq`) and `e^{iαq}` is `Z(α)` (`p → p + α`).
* **`X(j, s)`** is `e^{−isp}` (`q → q + s`); **`Z(j, t)`** is `e^{itq}` (`p → p + t`). Their
  parameters, and those of `M`, may be polynomials of earlier outcomes.
* **Validation, in time order**: a node is prepared once (inputs are not prepared), used only while
  prepared and not yet measured, and an outcome is used only after its measurement. Outputs are the
  nodes left unmeasured, sorted.
* **Standard form** `N…E…M…(X, Z)`: `X_i(s) E_ij(w) → E_ij(w) X_i(s) Z_j(ws)`; `Z` commutes with `E`;
  `X_i(s) M_i^{α,β,γ} → M_i^{α+2βs+3γs², β+3γs, γ}`; `Z_i(t) M_i^{α,β,γ} → M_i^{α+t,β,γ}` (left
  first). Several shifts before one `M` are absorbed latest first.
* **Lowering** (D20): node `j` is mode `n<j>`, in increasing node order; `N` → `Squeezed(r, 2θ)`,
  `E` → `CZ(w)`, `M` → `Z(α)`, `P(2β)`, `Homodyne(π/2)` labelled `m<j>`; `X`, `Z` → the shifts. `γ ≠ 0`
  is refused until S32.
* **Wire** `N1(r) E0,1(w) M0(α, β) X1(−m0/w)` → `D(w) F U(α, β)` as `r → ∞`, with
  `D(w) = diag(1/w, w)` (`S(ln w)` for `w > 0`) and `F = R(π/2)`. **CZ gadget**: corrections
  `X2(−m0/w) Z3(−g m0/w) X3(−m1/w) Z2(−g m1/w)`, map `CZ(g) (D(w) F)^{⊗2}`.
* **Finite squeezing**: the moments differ from the ideal map by `O(e^{−2r})` (the wire's output `p`
  gets `e^{−2r}/2`); for a fixed outcome the output is pure and `1 − F = O(e^{−4r})`; averaged over
  outcomes `1 − F = O(e^{−2r})`.
* **JSON**: schema `qassian.pattern/1`, `{"schema", "inputs", "commands": [{"N": {...}}, …]}`, a
  polynomial as `{"poly": …}` in the form of `ir.Poly.to_json`.
* **qlustrix map** (measured, main commit `11fac38`; `tests/contract/test_contract_patterns.py`):

  | qlustrix | qassian |
  | --- | --- |
  | `N(node, squeezing_ratio=r, squeezing_angle=θ)` | `N(node, r, θ)`; `squeezing_ratio` is the squeezing parameter `r`, not a ratio |
  | `E((i, j), weight=w)` | `E(i, j, w)` |
  | `M(node, alpha, beta, gamma)`, outcome | `M(node, α, β, γ)`, outcome `+p`; its backend ignores `α` and applies `β` twice (upstream issues) |
  | `X(node, x_domain={j: c})`, `Z(node, z_domain={j: c})` | `X(node, −Σ c m_j)`, `Z(node, −Σ c m_j)` |
  | states (MrMustard 1.0) | ħ = 1, vacuum `I/2`, xxpp: no conversion |
* **Signal shifting**: `M_j^{α + t}` with outcome `m_j` is `M_j^{α}` with outcome `m_j − t`, for any
  outcome-dependent `t`; `shift_signals` keeps the constant part of `α` and replaces the old outcome
  by `m_j + t` in later expressions, returning `{j: m_j + t}`. A Gaussian standard form becomes
  non-adaptive. **Space**: `max_space` counts live nodes (inputs from the start, a node from its `N`
  to its `M`); `minimize_space` is a greedy reordering of the standard form, measurements one at a
  time, nodes prepared and edges made just before they are needed.

## Flows **[tested]**

`qassian.mbqc.flows`, roadmap S16 (Booth and Markham, Quantum 7, 1146, 2023, accepted version of
arXiv:2104.00572; equation numbers of that version):

* **Correction matrix** of a past `P` (the node corrected and every node measured before it):
  `A[P, C]` with `C` the nodes neither in `P` nor inputs, rows in the order of `P`, columns sorted.
  Inputs are never corrected onto: they have no stabiliser.
* **Flow equation**: `A[P, C] c = e_j`. The correction after measuring `j` is `X_k(−c_k m_j)` on every
  `k` with `c_k ≠ 0`, then `Z_l(−(A c)_l m_j)` on every node `l` not yet measured (eq. 39, summed
  over `k`); `CVFlow.z_corrections(j)` gives `{l: (A c)_l}`.
* **Layers**: `layers[0]` is the outputs, `layers[k + 1]` is measured before `layers[k]` (Mhalla and
  Perdrix 2008, qlustrix, graphix); nodes of one layer are measured together, so each one's equation
  has the whole layer in its past (eq. 40). `CVFlow.order` lists the layers from the first measured.
  `corrections[j]` is `{k: c_k}`.
* **Search**: the maximally delayed layers of Appendix B, nodes in label order. **Corrections**:
  `"l2"` (default) the minimum-norm solution from the SVD, singular values below `1e-12 σ_max`
  dropped; `"l1"` the least `Σ |c_k|` (HiGHS), solved again exactly on its support. A solution is
  accepted when `|A c − e|_∞ ≤ 1e-9 · max(1, max|A| · max|c| · columns)`; entries below
  `1e-12 max|c|` are set to zero.
* **Causal flow** (Def. 3): one correction node `f(j)`, `c = e_{f(j)}/A_{j f(j)}`; returned as a
  `CVFlow` with `is_causal`.
* **Graphs**: real weights and no self-loops (Sec. 1.3); anything else raises `InputError`.
* **Pattern of a flow**: `N(r)` on every non-input node, `E` in the order of `Graph.edges`, then for
  each layer from the first measured: its `M(α, β)`, then for each of its nodes its `X` and its `Z`
  corrections. With `|I| = |O|` the output tends to the ideal one as `r → ∞` (Sec. 3); with fewer
  inputs there is no limit state.

## Circuits and the map of a pattern **[tested]**

`qassian.mbqc.circuits`, `transpilation`, `precontraction`, `qassian.gaussian.maps`, roadmap S17,
decision D20:

* **Circuit**: logical Gaussian gates `R`, `S`, `P`, `F`, `D`, `X`, `Z`, `CZ`, `CX`, `BS` (the IR's,
  same conventions), numeric parameters only. `to_program()` names the modes `c0, c1, …`;
  `gaussian_map()` is `(S, d)` in the xxpp order of the modes, a displacement adding
  `(√2 Re α, √2 Im α)`.
* **Single-mode gadget**: a step of weight `w` with `β = s/2` maps `x → D(w) F P(s) x`. Weighted
  (default, `weighted_steps`): `d = 0` → one step `(c, −a c)`; `|d| ≥ |c|` → two steps
  `(w₁, c/d)`, `(−d w₁, b w₁ w₂)` with `w₁ = |d|^{−1/2}`; `|d| < |c|` → a step `(1, 0)` (an `F`), then the
  two steps of `S F⁻¹`. Unit weights (`unit_weights=True`, `shear_steps`):
  `S = F P(s₄) F P(s₃) F P(s₂) F P(s₁)`; with `c ≠ 0`, `(s₁, s₂, s₃, s₄) = (0, −(d − 1)/c, c, −(a − 1)/c)`;
  with `c = 0`, `s₁ = 1` and the rest from `S P(−1)`. The correction of a step is `X(−m/w)`; the
  displacement is a pair of shifts on the output.
* **Transpilation**: input node `k` holds mode `k`; runs of single-mode gates are fused; `CZ(g)` is
  `E(g)` between the current nodes; `CX(g)` on `(a, b)` is `F_b`, `CZ(g)`, `R_b(−π/2)`; `BS(θ, φ)`
  is `R_b(−φ)`, `CX_{b→a}(−tan θ/2)`, `CX_{a→b}(sin θ)`, `CX_{b→a}(−tan θ/2)`, `R_b(φ)`, with
  `|θ| > π/2` split in halves. `transpile` returns `outputs[k]`, the node of mode `k`.
* **Map of a program**: averaged over outcomes, `x_out = X x_in + d + noise(Y)`, `X` of shape
  `2|O| x 2|I|` in xxpp order of `inputs` and of the outputs (modes not measured at the end, in
  register order). Noise variables have variance `½`; a preparation `(μ, V)` contributes
  `(2V)^{1/2}`, a channel `(2Y)^{1/2}`, a detector the variance `(1 − η + v_el)/(2η)` on its
  outcome. Shares by step add up to `Y` exactly; in `pattern_map` they are named `N<node>` (kind
  `squeezing`). Supported: Gaussian preparations, gates and channels except `PhaseNoise`, `Homodyne`
  without a fixed outcome, affine `X`/`Z` feed-forward.
* **Pre-contraction**: a measured node is removable when it is not an input, has no input
  neighbour, and has numeric `α`, `β` and `γ = 0`; the pattern must be in standard form. The
  remaining resource is the graph state of `Z'` (MFvL rules: shear `P(2β)`, then homodyne of `p`)
  with mean `gain · (m − α)`; it is prepared by `S = [[U^{−1/2}, 0], [V U^{−1/2}, U^{1/2}]]`
  (`Z' = V + iU`) and shifts. The rest of the pattern takes the resource nodes as inputs and the
  removed outcomes as numbers.
* **Averaged and single-shot**: one shot's mean differs from the averaged output by `K (m − m̄)` with
  `K = O(e^{−2r})` and `Std m = O(e^{r})`: the shot-to-shot spread is `O(e^{−r})` (wire: `|c|/√s`, tested).
  With `|I| = |O|`, any two valid corrections of a flow give the same map (tested).

## Qubits **[tested]**

`qassian.qubit`, the qubit operations of the IR and the qubit backends, roadmap Q1, decision D16:

* **States.** `|0⟩ = (1, 0)`, `|1⟩ = (0, 1)`. Qubit 0 is the most significant bit: the amplitude of
  `|b₀ b₁ … b_{n−1}⟩` is entry `Σ b_k 2^{n−1−k}` (graphix's order). A gate on qubits `(q₁, …, q_k)` is a
  `2^k x 2^k` matrix whose first qubit `q₁` is the most significant.
* **Gates.** `H = (X + Z)/√2`, `S = diag(1, i)`, `S† = diag(1, −i)`, `RX(θ) = exp(−iθX/2)` (likewise `RY`,
  `RZ`), angles in **radians**; `CZ = diag(1, 1, 1, −1)`, `CX` with the first qubit the control, `SWAP`.
* **Measurement planes.** Plane `XY`, `YZ` or `XZ` at angle `α` measures `cos α A + sin α B` with
  `(A, B) = (X, Y)`, `(Z, Y)`, `(Z, X)`; outcome 0 is the eigenvalue `+1`. The state of outcome 0 is
  `(|0⟩ + e^{iα}|1⟩)/√2`, `cos(α/2)|0⟩ + i sin(α/2)|1⟩` or `cos(α/2)|0⟩ + sin(α/2)|1⟩` (graphix's
  `PlanarState`, phase included); outcome 1 is the state at `α + π`. Owner's decision for Q1: graphix
  0.4.1's orientation, not the older one with `cos α` on `Y` (in `YZ`) and on `X` (in `XZ`).
* **Cliffords.** Index `k` is graphix's `Clifford(k)`; the matrix is the product of the word `WORDS[k]`
  (`S H S` is `S @ H @ S`), equal to graphix's up to a global phase. `PAULI_IMAGE[k][P]` is
  `C_k P C_k†`; graphix's `Clifford(k).measure(P)` is `C_k† P C_k`.
* **Channels.** Depolarising `p`: `√(1 − p) I`, `√(p/3) {X, Y, Z}`; dephasing `p`: `√(1 − p) I`, `√p Z`;
  amplitude damping `γ`: `[[1, 0], [0, √(1 − γ)]]`, `[[0, √γ], [0, 0]]`; graphix's parameters. A Kraus set
  must satisfy `Σ K†K = I` to 1e-10.
* **Programs.** Qubit operations are named `q…`; a program holds qubit operations or mode operations,
  not both. Every qubit starts in `|0⟩`; a measurement consumes its qubit, reports 0 or 1 with its
  probability as the density; its label gives the bit to expressions. Preparing a live qubit again
  traces it out (density matrix) or requires it to be in a product state (state vector). A
  post-selected outcome of probability below `1e-14` raises `InputError`. Backends `statevector` (≤ 20
  qubits, no channels, priority 40), `density_matrix` (≤ 10 qubits, priority 50) and `stabilizer` (below, priority 60). The limits count the
  qubits held at once: a qubit joins the state when first used and leaves it when measured.
* **Conditional Paulis.** `qX`, `qY`, `qZ` take an integer `power` (default 1) that may depend on outcomes:
  the Pauli when it is odd, the identity when even, exactly (no global phase); the correction `X^s` is
  `qX(power=s)`, and a sum of bits needs no parity.
* **Drawings.** A qubit operation is labelled without its `q` (`qRX` is `RX(θ)`), a Pauli with its power
  (`X^s`, `X^(s1 + s3)`), a measurement with its
  plane and angle.

## Qubit patterns **[tested]**

`qassian.mbqc.qubit_patterns`, roadmap Q2, decision D16; graphix 0.4.1's commands, in radians:

* **Commands.** `N(j, plane, α)` prepares the `+1` eigenstate of the plane observable (default `XY`, `0`:
  `|+⟩`); `E(i, j)` is `CZ`; `M(j, plane, α, s, t)` applies `X^s Z^t` (each the parity of the outcomes of
  its domain) and then measures; `X(j, domain)`, `Z(j, domain)` apply the Pauli to the parity of the
  domain, nothing for an empty domain; `C(j, k)` applies `CLIFFORDS[k]`. A domain is a `frozenset` of
  nodes measured earlier. The outcome of node `j` is labelled `m<j>`.
* **Inputs and outputs.** Inputs start in `|+⟩` (graphix's default; owner's decision for Q2) unless an
  input operation prepares them. Outputs are the unmeasured nodes in **increasing order**, which is
  the order of the output state.
* **Standard form.** `N`, `E`, `M`, then `Z`, `X`, `C` on the outputs (graphix's order), each group
  sorted by node; empty domains and identity Cliffords are left out (graphix keeps them). Two `E` on
  one pair cancel. A Clifford before an `E` on its node must keep `Z` up to a sign (`I X Y Z S SDG` and
  graphix's 9 and 10); otherwise `InputError` (graphix: `NotImplementedError`). Equal to the original
  on every branch up to a global phase.
* **Clifford absorbed by a measurement.** `M_O C = M_{C†OC}`: the new plane and angle come from the
  signs and the order of `C†AC`, `C†BC`, without trigonometry (`α`, `−α`, `π − α`, `α + π`, or the same of
  `π/2 − α`); angles are not reduced modulo `2π` (graphix reduces to `[0, 2)` in units of `π`).
* **Signal shifting.** `XY` gives up its `t` domain, `YZ` its `s` domain, `XZ` its `s` domain, which is
  also added to `t`; the result maps node `j` to that domain (graphix's `shift_signals`). The old
  outcome of `j` is the new one plus the parity of the signal; later domains holding `j` take the
  symmetric difference.
* **Lowering.** Node `j` is the qubit `n<j>` (increasing node order); `M` with domains becomes
  `qX(power=Σ m)`, `qZ(power=Σ m)` (over the domains), then `qMeasure`; `X`, `Z` with domains become
  `qX`, `qZ` with that power; `C` becomes `qClifford`. Owner's decision for Q2: Paulis before the
  measurement, not adapted angles. JSON schema `qassian.qubit-pattern/1`; domains as sorted lists.

## Qubit flows **[tested]**

`qassian.mbqc.qubit_flows`, roadmap Q3, decision D16 (Browne, Kashefi, Mhalla and Perdrix 2007; Simmons 2021):

* **Open graphs** have edges of weight 1 and no self-loop (`CZ`); anything else is an `InputError`.
* **Labels.** A measured node is labelled with a plane (`XY`, `YZ`, `XZ`: any angle) or a Pauli axis (`X`, `Y`,
  `Z`), `XY` by default. Owner's decision for Q3: labels are explicit; `pauli_label(plane, angle)` gives the
  axis of an angle within `1e-12` of a multiple of `π/2`, and the plane otherwise. The sign of the Pauli
  does not matter to a flow.
* **Correction sets.** `p(u)` is a set of prepared nodes; `Odd(p)` the nodes with an odd number of neighbours in
  it. `u` belongs to its own `p(u)` for `XZ`, `YZ` and `Z` (graphix's convention); nothing is ever applied to a
  measured node.
* **Layers** follow from the correction sets: layer 0 is the outputs, layer `k + 1` is measured before layer
  `k`, each node as late as its correction allows. A g-flow is the case of planes only, a causal flow the case of
  `XY` and single nodes.
* **Pattern of a flow**: `N` on the prepared nodes, `E` in the order of `Graph.edges`, then each layer's
  measurements followed by `X` on `p(u)` and `Z` on `Odd(p(u))`, both on later layers only, with the domain `{u}`.
* **Flow of a pattern.** Owner's decision for Q3: `flow_of_pattern` returns the flow whose corrections the
  pattern applies (`X` from `s` domains and `X` commands of the standard form, `Z` from `t` domains and `Z`
  commands), or `None`; it does not search for another. The part of `p(u)` absorbed by Pauli measurements
  leaves no trace and is solved for.
* **g-flow and CV flow** of the same unweighted graph are independent: the hexagon has only a CV flow, a graph of
  seven nodes only a g-flow.
* **Drawings**: as a CV flow, without labels on the arrows, every other layer lowered by a quarter of a row;
  the nodes of each label and those in their own correction set are listed below the graph.

## Stabiliser states and Pauli measurements **[tested]**

`qassian.qubit.StabilizerState`, `qassian.mbqc.remove_pauli_measurements`, roadmap Q4, decision D16:

* **Graph form.** `⊗_k C_k |G⟩`, with `|G⟩ = Π CZ |+…+⟩` and `C_k = CLIFFORDS[k]` ("Qubits"); up to a global phase.
  It is not unique: `isclose` compares the states, `edges` and `cliffords` only one way to write them.
* **Local complementation.** `|G⟩ = RX(−π/2)_a Π_{b ∈ N(a)} S_b |G*a⟩`, with `G*a` the graph whose edges between neighbours
  of `a` are complemented.
* **Stabilisers** are written as a sign and one letter per qubit, qubit 0 first (`"+XZI"`).
* **Backend** `stabilizer` (priority 60, no limit on the number of qubits): angles within `1e-12` of a multiple of `π/2`,
  no channels. An angle that depends on outcomes is checked during the run.
* **Removed measurements.** Every Pauli measurement of a node prepared in `|+⟩`, except an `X` (after the
  Cliffords of the graph) whose neighbours are all inputs or prepared otherwise. Nodes keep their numbers.
* **Outcomes.** Owner's decision for Q4: 0 when it is possible, the certain value otherwise, both reported in
  `PauliRemoval.outcomes`; the caller may choose others, and a choice of probability zero is an `InputError`. They
  are the outcomes without domains: the original outcome adds the parity of `PauliRemoval.signals`
  (`original_outcomes`). A measured node left without edges stays (graphix drops it).
* **Space.** `max_space()` is the largest number of nodes alive at once, inputs alive from the start;
  `minimize_space()` returns the pattern itself when its greedy order is not better (CV and qubit patterns).

## Qubit circuits **[tested]**

`qassian.mbqc.QubitCircuit`, `transpile_qubits`, `circuit_of_flow`, `to_qasm3`, roadmap Q5, decision D20:

* **Gates** are the qubit gates of the IR, first gate first; Q5 adds `qRZZ` (`exp(−iθ Z⊗Z/2)`) and `qCCX` (controls first, target
  last). Equalities of circuits and patterns hold up to a global phase. `T` is `qRZ` at `π/4`.
* **J.** `J(θ) = H RZ(−θ)` is a node measured at `θ` in `XY`. Danos, Kashefi and Panangaden, and graphix, call it `J(−θ)`.
* **Nodes.** Qubit `k` is input node `k`; `outputs[k]` holds it at the end, while the output state of a pattern is in increasing node
  order. A program starts its qubits in `|0⟩`, a pattern its inputs in `|+⟩`: give both the same `inputs`.
* **Free parameters.** Owner's decision for Q5: a pattern keeps them, so a circuit is transpiled once and its pattern bound
  many times. `ir.Parameter` with `+`, `−` and products by numbers gives `ir.Affine`, always in simplest form (a number or a
  parameter when it is one); no product of two parameters, no mix with measurement outcomes. A free angle is never
  treated as a Pauli. JSON: `{"affine": {"terms": {name: coefficient}, "constant": c}}`.
* **Circuit of a flow.** Owner's decision for Q5: causal flows only. `starts[k]` and `ends[k]` are the nodes of qubit `k`.
* **OpenQASM 3.** Qubit `k` is `q[k]`, radians, every digit written, `rzz` declared in the text, free parameters as
  `input float[64]`; names that OpenQASM uses are refused. qiskit's matrices take qubit 0 as the least significant bit,
  qassian's as the most significant.

## Experiments: samplers and sweeps **[tested]**

`qassian.experiments`, roadmap S18:

* **Samplers** take a `numpy.random.Generator` and nothing else random. `measurement_settings`:
  `{node: (α, β)}`, each uniform in its interval, nodes in the order given (`α` then `β` per node).
  `squeezings`: `{node: r}`, uniform in dB (`10 log₁₀ e^{2r}`). `random_circuit`: two-mode with
  probability `two_mode` (when `M ≥ 2`), gate names uniform in `R S P F D` or `CZ CX BS`; `θ, φ`
  uniform in `(−π, π)` (beam splitter `θ` in `(−π/2, π/2)`), `r` uniform in `(−0.5, 0.5)`, shears and
  gains standard normal, `Re α`, `Im α` normal of deviation 0.5.
* **Sweep**: trials numbered over the grid in the order of its keys, the last key varying fastest and
  the repeats innermost; trial `k` receives `default_rng(SeedSequence(seed).spawn(N)[k])`, `N` the
  number of trials; that child has spawn key `(k,)`, so its stream depends on `seed` and `k` only. Columns: the parameters, `trial`, `repeat`, then the results in the order the
  trial returns them (`trial` and `repeat` are reserved). Values are plain (bool, int, finite float,
  str); NumPy scalars are converted. JSON schema `qassian.sweep/1`; floats are written by `repr` and
  read back bit for bit.

## Drawings **[tested]**

`qassian.viz`, session V1, decision D19. A drawing is a scene of shapes in abstract units (one
circuit column or one layout unit), `y` pointing down; renderers map each shape's role to a style.

* **Circuit.** One wire per mode, top to bottom in register order, named at the left. Operations in
  columns as early as their modes allow; an operation on modes `a` and `b` blocks the wires between
  them; an operation that depends on an outcome comes after its measurement and keeps free the
  wires its feed-forward line crosses. A measurement ends its wire; a preparation starts it again.
* **Feed-forward.** A double line from the measurement's right side, along its ended wire, then
  vertically to the operation's box; the outcome label is written on it.
* **Labels.** Short name and the parameters that differ from their defaults, three significant
  digits (coefficients of expressions included), complex numbers as `a+bi`, expressions and free parameters as written; a homodyne shows
  `x`, `p` or `x(φ)`; matrices and mode functions are not printed.
* **Styles.** `"gates"` (default): boxes, CZ as two dots and a line, channels dashed. `"optics"`:
  beam splitters as crossing paths, phase shifts as circles, loss as a mirror and a leak, detectors as
  D shapes. In both, CX is a dot on its control (first mode) and a ring on its target, `●` and `⊕` in
  text **[tested]**.
* **Graph.** Numbered nodes, straight edges, weights written unless all are 1 (three significant
  digits, imaginary parts as `i0.135`), self-loops into the widest free angle. Layouts `grid` (row
  by row), `circle` (node 0 at the top, clockwise), `line`, `spectral` (eigenvectors 2 and 3 of
  `D − |A|`, signs fixed, closest pair `1.4` apart; a circle when not unique).
* **Pattern** (S15). The graph of the `E` commands with the pattern's node numbers; inputs boxed in
  a square, outputs with a double ring; the measurements listed below in time order (`M<j>: p`, or
  the non-zero parameters). Layout `layered`: inputs in column 0, each other node one column
  further than its nearest input, rows following the parent's. The SVG rules of these roles are
  written only into pattern drawings.
* **Flow** (S16). The open graph with its layers in columns `3.0` apart (layout `columns`), the first
  measured on the left and the outputs on the right; edges dashed, weights two thirds along; one
  arrow (role `correction`) from each measured node `j` to each node `k` of its correction, labelled
  `c_k` a quarter of the way along (the correction is `X_k(−c_k m_j)`). The SVG rules of this role
  are written only into flow drawings.
* **Steps** (S18). `mbqc.stepping.measurement_steps`: the pattern is standardised; step 0 is the
  Gaussian graph after every `E`, step `k` after the `k`-th measurement (rule of `P(2β)`, then
  homodyne of `p`); parts below `1e-12` of the largest entry of `Z` are set to zero. Needs numeric
  `β` and `γ = 0`; the input, vacuum by default, must be pure. `viz.steps`: one scene per step on
  a common canvas, nodes at their places in the pattern drawing, the next node ringed (role
  `measure`, drawn under its label); the canvas fits the graph, with no caption in the frames.
  `Steps.captions`: `start` or `step k: measured j`, then `; next: M<j>` or `; outputs left`, written
  once in the HTML page, next to the controls. The page is self-contained XHTML with *previous*,
  *next* and a slider, and no external script.
* **Colours** (all renderers): blue operations and nodes, orange classical lines, self-loops and
  correction arrows, aqua measurements, grey channels and wires.
* **Output.** SVG at 48 px per unit, TikZ at 0.8 cm per unit, two decimals; an unchanged scene gives
  an unchanged file. matplotlib is imported only by its renderer (extra `plot`).

## Symplectic library **[tested]**

`qassian.gaussian.symplectic` (matrices) and `qassian.gaussian.ops` (gates applied to states):

* **Composition.** Gates `g₁, g₂, …` applied in that order have `S = ⋯ S₂ S₁`; on states
  `d → S d`, `V → S V Sᵀ`.
* **Quadratic Hamiltonians.** `from_hamiltonian(H, t)` is the gate `exp(−i t H)` with
  `H = ½ rᵀ H r`: `S = expm(t Ω H)`. `H = −I` gives `R(t)`; `H = −[[0, 1], [1, 0]]` gives `S(t, 0)`.
* **Clements mesh.** A cell on modes `(m, m+1)` is `T(θ, φ) = BS(θ, 0) · R_m(φ)`, unitary
  `[[e^{iφ} cos θ, −sin θ], [e^{iφ} sin θ, cos θ]]`; `U = diag(phases) · T_K ⋯ T_1` with
  `N(N−1)/2` cells, depth `N`, `θ ∈ [0, π/2]`, `φ ∈ (−π, π]`. `Clements.gates()` lists the gates
  in time order in the conventions of the gate table.
* **State preparation.** `state = D(d) · I(U₁) · Sq(r) · I(U₂) · ⊗ thermal(ν)`, `r` descending,
  `ν` ascending (Williamson, then Bloch–Messiah, with their gauge); `U₂ = I` for a pure state.
* **Mode bases.** `change_basis(state, U)`: new mode `b_k = Σ_j conj(U_jk) a_j`, so column `k`
  of `U` is the mode function of `b_k` in the old basis; `d' = S(U)ᵀ d`, `V' = S(U)ᵀ V S(U)`. The
  supermodes of a state are the columns of the `U` of its Bloch–Messiah `O1`.

## Channels and the noise ledger **[tested]**

* **Channels** `GaussianChannel(X, Y, c)`: `d → X d + c`, `V → X V Xᵀ + Y`; completely positive
  iff `Y + (i/2)(Ω − X Ω Xᵀ) >= 0` (checked at construction, `PhysicalityError` otherwise).
  `a.then(b)` is `a` first: `X = X_b X_a`, `Y = X_b Y_a X_bᵀ + Y_b`. Loss `η` into `n̄`:
  `X = √η I`, `Y = (1 − η)(n̄ + ½) I`; amplifier `G`: `X = √G I`, `Y = (G − 1)(n̄ + ½) I`; lossy
  linear optics `T` (`‖T‖ <= 1`): `X = S(T)`, `Y = ½(I − XXᵀ)`.
* **Phase diffusion** `φ ~ N(0, σ²)` is not Gaussian: qassian returns the Gaussian state with the
  exact first and second moments (mean × `e^{−σ²/2}`, anisotropic part of the mode's second moments
  × `e^{−2σ²}`, its correlations × `e^{−σ²/2}`) and warns with `ApproximationWarning`.
* **Noise ledger** (decision D7, approved convention): `V_out = signal + Σ_k C_k` with
  `signal = 𝓛_n ⋯ 𝓛_1(V_in)` and `C_k = 𝓛_n ⋯ 𝓛_{k+1}(Y_k)` — each component's added noise
  *carried forward to the output* through every later gate, channel and dephasing map. The
  contributions add up to `V_out − signal` exactly and are tagged by component and kind; a
  loss-like step (`X = √η I`, `η < 1`) also records its transmissivity. Quadrature budgets are
  `uᵀ C_k u` for `x_φ` of a mode, in shot-noise units by default. **dB are not additive**:
  `db_recovered(component)` replays the chain with that component ideal and is reported as a
  separate what-if view; such numbers do not sum to the total loss of squeezing. Phase-diffusion
  entries (the variance of the randomly rotated mean) are flagged `approximate`.

## Measurements **[tested]**

`qassian.gaussian.measure`. One model: a measurement on modes `A` records `y = L r_A + ξ`,
`ξ ~ N(0, N)`; the outcome has mean `L d_A` and covariance `Σ = L V_A Lᵀ + N`; the other modes
are conditioned by the Schur complement `V_B' = V_B − K Σ Kᵀ`, `d_B' = d_B + K(y − μ)`,
`K = V_{BA} Lᵀ Σ⁻¹`; the measured modes are consumed.

* **Homodyne** of `x_φ = cos φ x + sin φ p` (`L = (cos φ, sin φ)`); several modes can be measured
  jointly. **Heterodyne**: `L = I`, ideal `N = I/2`; outcome `α = (y_x + i y_p)/√2`, density per
  `d²α` (the Husimi function `⟨α|ρ|α⟩/π` for an ideal detector).
* **Detector**: efficiency `η` and electronic noise `v_el` (shot-noise units, per photodiode pair)
  are loss and added noise before an ideal detector, the outcome **rescaled by `1/√η`** so that it
  estimates the quadrature at the detector input. Added variance: `(1 − η + v_el)/(2η)` for
  homodyne, `½ + (1 − η + v_el)/η` per quadrature for heterodyne (each arm sees half the signal).
* **Local oscillator in any mode**: the measured mode is `b = Σ_j conj(f_j) a_j` (unit `f`); the
  remaining modes are returned in a basis completing `f`, whose mode functions come with the
  result. Mode mismatch (a non-normalised overlap) is a hardware model (S19), not accepted here.

## Backends **[tested]**

* A program runs from the vacuum; a measured mode is consumed until prepared again;
  `Result.modes` lists the program modes of the final state, in register order.
* Measurement outcomes given in the program are post-selected, the others sampled from `rng`.
* **Registry** (decision D12): every backend declares its `Capabilities` (operations, measurements
  it can sample, feed-forward, maximum number of modes). `run(program)` takes the first registered
  backend, in order of priority, whose capabilities cover the program: `gaussian` (10), `qttlind`
  (20, when installed), `fock` (30). A backend asked for something it lacks raises `InputError`
  naming it ("cannot sample operation 3 (Heterodyne)"). Options (`cutoff`) go only to the backends
  that accept them.
* **Outcome policy at run time**: `outcomes={label: value}` post-selects those measurements;
  `outcomes="zero"` sets every outcome the program does not fix to 0 (the zero branch); a
  measurement whose outcome the program fixes cannot be given another. The policy is applied
  before a backend is chosen.
* **Shots**: `run(..., shots=N)` runs the program `N` times with one generator and returns `Shots`;
  `values(label or op index)` is one measurement across the shots (complex for heterodyne); final
  states are kept only with `keep_states=True`.
* **`HomodyneLO(modes, lo, phi, …)`** measures `x_φ` of the mode `b = Σ_j conj(f_j) a_j` of its
  modes (`f = lo`, unit norm) and **consumes all of them** (a balanced detector absorbs the whole
  beam). For `f_j = u_j + i v_j`, `x_{b,φ} = Σ_j (u_j cos φ − v_j sin φ) x_j + (v_j cos φ + u_j sin φ) p_j`;
  with `f = e^{iθ} e_k` it is the homodyne of mode `k` at angle `φ + θ`. Backends run it as the
  interferometer `U†` (`U = complete_basis(f)`, first column `f`) and a homodyne of the first mode.
* `FockBackend`: density matrices, mode 0 most significant, cutoff `N` per mode. Gates are the
  exponentials of their generators on the touched modes; `Interferometer` runs as its Clements
  mesh and `Symplectic` as Bloch–Messiah. Every phase-insensitive channel is pure loss then a
  quantum-limited amplifier: thermal loss `(η, n̄)` = loss `η/G'`, gain `G' = 1 + (1 − η) n̄`;
  thermal amplifier `(G, n̄)` = loss `G/G'`, gain `G' = G + (G − 1) n̄`; additive noise `σ²` = loss
  `1/G`, gain `G = 1 + σ²`. Phase noise is exact dephasing `ρ_nm e^{−σ²(n−m)²/2}`.

## Photon counting **[tested]**

`qassian.core.hafnian` and `qassian.gaussian.photon`.

* **Fock elements** of a Gaussian state: with `Q = σ_c + I/2` (`σ_c` the covariance of
  `(a, a†)`), `A = X(I − Q⁻¹)`, `γ = X Q⁻¹ β` and `T = exp(−½ β† Q⁻¹ β)/√det Q`,
  `⟨n|ρ|m⟩ = T lhaf(A_{(m⊕n)}; γ)/√(n! m!)`, computed by the recurrence
  `√(k_i + 1) g_{k+e_i} = γ_i g_k + Σ_j A_ij √k_j g_{k−e_j}`. `fock_density_matrix` has the layout
  of the Fock backend: `(n₁ n₂ …) × (m₁ m₂ …)`, mode 0 most significant.
* **Threshold detectors**: `P(clicks on S, none elsewhere) = Σ_{Z ⊆ S} (−1)^{|Z|} p₀(rest ∪ Z)`
  from vacuum probabilities of reduced states (the torontonian for zero mean).
* **Detector models** (as MrMustard): efficiency `η` is a loss channel before an ideal detector;
  PNR dark counts are Poissonian with mean `ν` and add to the count; a threshold detector clicks
  with probability `p_dark` with no light, independently of the photons.
* **Heralding**: `herald` returns the normalised state of the other modes and the probability of
  the pattern; the IR measurements `PNR` and `Threshold` do the same in the Fock backend
  (outcomes sampled or post-selected).

## Units and spectra **[tested]**

`qassian.core.units`. The hardware layer takes and returns **SI floats**: seconds, metres, hertz,
angular frequencies in rad/s; `NM`, `MM`, `FS`, `MHZ`, … are scale factors (`2 * units.NM`).

* Wavelength ↔ angular frequency `ω = 2πc/λ`; a wavelength bandwidth around `λ` is
  `Δω = 2πc Δλ/λ²` (first order). Frequency `f` (Hz) ↔ `Ω = 2πf`.
* Spectral widths are given as the **intensity FWHM** `Δ` (laboratory usage); the amplitude is
  `exp(−Ω²/(2σ²))` with `σ = Δ/(2√ln 2)`.
* Propagation loss in dB/cm ↔ power attenuation `κ` (1/m), `P(z) = P(0) e^{−κz}`:
  `κ = α_dB · ln(10)/10 · 100`.
* Detunings `Ω` are measured from the degenerate frequency `ω₀ = ω_p/2`; the pump detuning is
  `Ω₊ = Ω_s + Ω_i`. Cavity linewidths are half widths at half maximum, in rad/s.

## Sources **[tested]**

`qassian.hardware.jsa`, `.sources`, `.excess` (approved at the S11 check-in).

* **JSA.** Degenerate type-0/I down-conversion only (symmetric JSA; type-II is refused and
  deferred): `f(Ω_s, Ω_i) = α(Ω₊) φ(Ω_s, Ω_i)`. Phase matching from dispersion parameters only (no
  Sellmeier data): `Δk L = τ Ω₊ + ½ β_p Ω₊² − ½ β_s (Ω_s² + Ω_i²)`, `τ = L(k'_p − k'_s)`,
  `β = L k''`; `φ = sinc(ΔkL/2) e^{iΔkL/2}`, or `exp(−0.193 (ΔkL/2)²) e^{iΔkL/2}` (apodised /
  Gaussian approximation, equal amplitude FWHM). The signal GVD `β_s` sets the width along
  `Ω_s − Ω_i` and must be non-zero for a finite Schmidt number.
* **Grid sizing** (`FrequencyGrid.auto`). The pump's `center` and `half_width` are the midpoint
  and half distance of the outermost half-maximum crossings of `|α|²` (one peak: its centre and
  HWHM); its `resolution_width` is the narrowest HWHM of the peaks above half maximum or, for a
  turning phase, `1/max|dφ/dΩ₊|` over them (`min(h, 1/(|c| h))` for a chirp `c`). The phase
  matching's half widths are the detunings closest to the origin with `|ΔkL/2| = π` along
  `Ω_s = Ω_i` (`2π/(|τ| + √(τ² + 2π|b|))`, `b = 2β_p − β_s`) and `Ω_s = −Ω_i` (`√(2π/|β_s|)`),
  for both shapes. Half span `|center|/2 + extent (w₊ + w₋)`; the step puts `points_per_width`
  points across the main-lobe scale (the side lobes of a sinc are not resolved to that standard).
* **Supermodes.** Pixel modes `a_j = √δ a(ω₀ + Ω_j)` on a uniform grid; `J_jk = f(Ω_j, Ω_k)`
  normalised to `‖J‖_F = 1`; Takagi `J = U diag(s) Uᵀ` with degeneracy tolerance `1e-11`
  (`SCHMIDT_RTOL`); supermode `b_k = Σ_j conj(U_jk) a_j` (column `k` of `U`, the convention of
  `change_basis`), continuous mode function `U_jk/√δ`; Schmidt number `K = 1/Σ s_k⁴`. Supermodes
  are kept until their weight reaches `1 − tol` (default `tol = 1e-8`, at most 32).
* **Gain.** Undepleted pump, no time ordering: the source prepares
  `exp(½ Σ (conj(Z_jk) a_j a_k − Z_jk a_j† a_k†))|0⟩`, `Z = (r₀/s₀) J`; supermode `k` is squeezed
  in `x` by `r_k = r₀ s_k/s₀` (`r₀`: squeezing of supermode 0, the pump phase chosen so that it
  is `x`).
* **SPOPO** (below threshold, `σ = √(P/P_thr) ∈ [0, 1)`, `σ_k = σ s_k/s₀`): at analysis frequency
  `Ω`, `S_∓ = 1 ∓ η 4σ_k/((1 ± σ_k)² + (Ω/γ)²)`, booked as squeezing
  `e^{2r_k(Ω)} = ((1 + σ_k)² + x²)/((1 − σ_k)² + x²)` then loss `η` (`"OPO escape"`). From a
  cavity (good-cavity limit): `η = T/(T + L)`, `γ = f_rep (T + L)/2` (rad/s, HWHM). No cavity
  detuning, no intracavity dispersion.
* **Waveguide**: squeezing accumulated uniformly in each supermode while a frequency-flat power
  loss `κ` acts; exact per supermode: gate `S(r_k)`, then the channel `X = e^{−κℓ/2} I`,
  `Y = (κℓ/2) diag((1 − e^{−(2r + κℓ)})/(2r + κℓ), (e^{2r − κℓ} − 1)/(2r − κℓ))`
  (`"waveguide propagation loss"`), then a lumped output coupling. `effective_transmissivity` is
  the lumped loss costing the same squeezing.
* **Excess noise** (kind `"excess"`): phase-sensitive `Y = diag(0, ε_k)` at the source output,
  `ε₀` raising the antisqueezing of supermode 0 by the requested dB, `ε_k = ε₀ r_k/r₀` (default)
  or constant; gain fluctuations `r ~ N(r_k, (g r_k)²)` with exact second moments
  (`⟨e^{±2r}⟩ = e^{±2r_k + 2σ²}`; the waveguide's propagation noise averaged by 48-node
  Gauss–Hermite), `ApproximationWarning`. `calibrate(sq_dB, anti_dB, η)` inverts the pure-loss
  model `V_∓ = η e^{∓2r} + 1 − η` and returns the excess (shot-noise units and dB) at the
  measurement point. Without `η`, data within `rtol` of a pure state (`V₋V₊ ∈ [1 − rtol, 1]`, or a
  fitted `η` rounding above 1) are read as pure: `η = 1`, `r = ¼ ln(V₊/V₋)`.
* **Equality**: `Supermodes` and `SourceOutput` (array holders, like `FrequencyGrid`) compare and
  hash by identity; `SPOPO`, `Waveguide`, `Pump`, `PhaseMatching` compare their fields.
* **Ledger order**: squeezing gate → gain fluctuations → source losses → excess antisqueezing.

## Sources and errata

Papers the formulas are taken from, and any typo or convention difference found in them. A formula
is implemented only after an independent re-derivation; a published error gets a test that would
fail with the printed version.

| Formula | Source | Conversion to qassian | Status |
| --- | --- | --- | --- |
| SPOPO supermodes, `σ_k = σ s_k/s₀` | G. Patera, N. Treps, C. Fabre, G. J. de Valcárcel, Eur. Phys. J. D 56, 123 (2010) | supermodes = Takagi vectors of the JSA; threshold of supermode 0 at `σ = 1` | re-derived; equation numbers not yet checked against the paper |
| OPO output spectra `S_∓(Ω)` | M. J. Collett, C. W. Gardiner, Phys. Rev. A 30, 1386 (1984) | shot-noise units; booked as squeezing `r_k(Ω)` then loss `η` (identical spectra) | re-derived (input–output oracle `reference.sources.opo_spectra`); equation numbers not yet checked |
| `sinc x ≈ exp(−γ x²)`, `γ = 0.193` | W. P. Grice, A. B. U'Ren, I. A. Walmsley, Phys. Rev. A 64, 063815 (2001); A. B. U'Ren et al., Laser Phys. 15, 146 (2005) | equal amplitude FWHM: `γ = ln 2/1.8955² = 0.1929` | checked numerically |
| Mixed-state fidelity | L. Banchi, S. L. Braunstein, S. Pirandola, Phys. Rev. Lett. 115, 260501 (2015) | ħ = 1, xxpp; pure modes removed first (the closed form is singular at `ν = ½`) | checked against the Fock oracle; equation numbers not yet checked |
| Measurement planes, Clifford order and channel parameters | graphix 0.4.1 (`graphix.fundamentals.Plane`, `graphix._db`, `graphix.channels`), read from its source (Apache-2.0) | angles in units of `π` there, radians here; same planes, order and parameters ("Qubits") | contract tests `tests/contract/test_contract_qubit.py` |
| Rectangular mesh | W. R. Clements et al., Optica 3, 1460 (2016) | cell and phase conventions of "Decompositions" | reconstruction tests |
| Waveguide with distributed loss | own derivation (`dV/dz = A V + V Aᵀ + (κ/2) I`) | — | Van Loan oracle `reference.sources.lossy_multimode_squeezer` |
| Coherent-state teleportation, unit gain: output = input + `e^{−2r}` per quadrature | S. L. Braunstein, H. J. Kimble, Phys. Rev. Lett. 80, 869 (1998) | ħ = 1; corrections `X(√2 u)`, `Z(√2 v)` for the beam-splitter and two-mode-squeezing conventions above (derived in the guide book) | re-derived; Fock oracle, 5σ sampling and MrMustard; citation from memory, equation numbers not checked |
| Teleportation with gain `tanh r` gives `\|tanh(r) α⟩` for every outcome | own derivation (Gaussian conditioning, guide book) | — | exact, Gaussian engines and Fock oracle |
| One-edge CZ wire: output `X(m/w) S(ln w) F` applied to the input | own derivation; agrees with the teleportation formula in qlustrix's public documentation, in its conventions (`S(η)` stretches `q` by `η`) | `S(r)` with `r = ln w`; with the correction `X(−m/w)`, `D(w) F U(α, β)`, `D(w) = diag(1/w, w)` for any `w ≠ 0` | ideal limit, error `∝ e^{−2r}`; wavefunction of a non-Gaussian input against the Fock oracle; exact finite-`r` closed form; qlustrix |
| Wire as teleportation, `ψ → F U ψ` | M. Gu, C. Weedbrook, N. C. Menicucci, T. C. Ralph, P. van Loock, Phys. Rev. A 79, 062318 (2009) | ħ = 1; measurement of `p` after `U`; outcome-dependent `X` correction | re-derived; citation from memory, equation numbers not checked |
| Measurement calculus, standard form | V. Danos, E. Kashefi, P. Panangaden, J. ACM 54, 8 (2007), arXiv:0704.1263 (qubits) | the CV rewriting rules of "Patterns", re-derived from `E p_i E† = p_i − w q_j` and `U(q + s)` | re-derived; same state for a pattern and its standard form; citation from memory |
| CV pattern commands `N`, `E`, `M(α, β, γ)`, `X`, `Z` | qlustrix documentation (main commit `11fac38`) | map of "Patterns". **Differences:** the documentation calls `r` a "squeezing ratio"; its CV-MX rule gives `p → p + 2βq` but its MrMustard backend applies `4βq`, and it ignores `α` | measured by black-box runs; strict xfails in `tests/contract/test_contract_patterns.py` |
| Gaussian graph `Z`, graph rules, canonical and H-graph states | N. C. Menicucci, S. T. Flammia, P. van Loock, Phys. Rev. A 83, 042335 (2011), arXiv:1007.0725 | same ħ = 1, vacuum `I/2`, xxpp and `ψ ∝ exp(i/2 qᵀZq)`. **Differences:** the paper's phase shift `S_phase(θ) = [[cos, sin], [−sin, cos]]` (Eq. 3.17) is qassian's `R(−θ)`; its `S_squeeze(r) = diag(e^r, e^{−r})` (Eq. 3.15) squeezes `p` and is qassian's `S(r, π)`; in Appendix C (Eqs. C15–C17) its `L` is the adjoint of the matrix given to `ops.interferometer` | equations 2.19–2.42, 3.7–3.23, 4.2–4.29, 4.39–4.41 and C15–C17 checked (`tests/test_graphs.py`, `TestPaperResults`); no error found |
| Separability bound `Var u + Var v >= Σ_P \|Σ_{k∈P} h_k g_k\|` | P. van Loock, A. Furusawa, Phys. Rev. A 67, 052315 (2003), arXiv:quant-ph/0212052, Eqs. (17)–(21) | the paper has `[q, p] = i/2` and the bound `(…)/2`; in qassian's units the factor ½ disappears. Extended here to any two quadrature combinations (derivation in `qassian.mbqc.witnesses`) | re-derived; Eqs. 18–21 checked after conversion; random product states never violate it |
| CV flow: correction matrix, flow equation, corrections, search by layers | R. I. Booth, D. Markham, Quantum 7, 1146 (2023), arXiv:2104.00572 (accepted version), Defs. 3, 5, 6, eqs. (30), (36)–(42), Appendix B | same ħ = 1, `[Q, P] = i`, `X(s) = e^{−isP}`, `Z(s) = e^{isQ}`, `CZ(w) = e^{iwQQ}`, measurement of `P` after `U(α, β, γ)`: no conversion. **Errata**: (1) Sec. 1.2, eq. (23) and Prop. 1 give the teleported output `X(wm) S(w) F U` and the correction `X(−wm)`; the paper's own proof (eqs. 74–75, `CZ(w) = S₂(w)* CZ(1) S₂(w)`) and eq. (30) give `S(1/w) F U` and `X(−m/w)`, and `S(w) = exp(−i ln w (QP + PQ))` is undefined for `w ≤ 0`; (2) eq. (39) sums the `Z` corrections over all of `V`: the measured nodes must be left out; (3) eq. (43) copies the `Z` part of the causal channel (it names `f(j)`); (4) Lemma 2 writes `N(k)` for `N(j)`; (5) Appendix B stores one correction per layer, `flow(k)`, where one per node is meant, and computes `O′` without using it; (6) cross-references: "equation (69)" for (38), "definition 20" for Def. 5, "equation (45)" for (36); (7) Prop. 25: the cube without a vertex has no g-flow (Prop. 10 over GF(2), brute force; graphix 0.4.1), so it is not an example of a g-flow without a CV flow; (8) Prop. 26: the hexagon's CV flow is not unique: one layer suffices; its figure labels the stabiliser `X(+m/2)` where eq. (38) applies `X(−m/2)` | Defs. 3, 5, 6, eqs. (30)–(42), Lemmas 7–8, Appendix B and Props. 25–26 read and checked; Fig. 2 numbers reproduced; errata (1), (2), (7), (8) tested (`tests/test_flows.py`, `tests/contract/test_contract_flows.py`); Sec. 3 (convergence when `\|I\| = \|O\|`) quoted, not re-proved |
| Any single-mode Gaussian unitary in four measurement steps | R. Ukai, J. Yoshikawa, N. Iwata, P. van Loock, A. Furusawa, Phys. Rev. A 81, 032315 (2010) | steps `F P(s)` of unit-weight wires; the decomposition `U L U L` derived here | derived; tested by multiplying back and by the exact map of the gadget; citation from memory, the paper not re-read |
| Averaged output of a pattern as a channel (deferred measurement) | standard quantum-information argument, e.g. M. A. Nielsen, I. L. Chuang, *Quantum Computation and Quantum Information*, Sec. 4.4 (principle of deferred measurement); for CV gate teleportation Gu et al. (2009) | measured `p` kept as an operator; affine shifts become controlled shifts | derived; deferred-measurement program on the backend, Fock oracle, wire closed form; citation from memory |
| Squeezers and one interferometer give a cluster state | P. van Loock, C. Weedbrook, M. Gu, Phys. Rev. A 76, 032321 (2007) (reference [14] of MFvL) | `L = exp(i arctan A) O`; the closed form `Z = (A + iε)(I − iεA)⁻¹` is derived here from MFvL Eq. 2.24 | derived; Bloch–Messiah spectrum, The Walrus; the 2007 paper not re-read |

| Qubit flows: causal flow, g-flow, Pauli flow, their patterns | D. E. Browne, E. Kashefi, M. Mhalla, S. Perdrix, New J. Phys. 9, 250 (2007), arXiv:quant-ph/0702212, Defs. 2, 3, 5, Theorems 1, 2, 4; W. Simmons, EPTCS 343, 50 (2021), arXiv:2109.05654, Defs. 2.6, 4.1, Lemma B.1, Appendix A; search by layers: M. Mhalla, S. Perdrix, ICALP 2008, arXiv:0709.2670 | planes and axes as in "Qubits"; angles in radians. **Errata** of Browne et al.: (1) Def. 5 (P3) asks that a `Y` node of the past in `p(i)` be in `Odd(p(i))` but not the converse, so a bare `Z` may be left on it; with the printed condition the pattern of Theorem 4 is not deterministic on three nodes; Simmons' Def. 4.1 has the equivalence; (2) Theorem 2 writes `Z` on `Odd(g(i))`, which holds `i` itself in the planes `XY` and `XZ`: `i`, already measured, must be left out; (3) the comment after Def. 3 places the nodes with odd connection in the past where the future is meant. Simmons: (4) Algorithm 1 adds the `Z` nodes to `LY`; (5) Appendix A says that one elimination per round is not possible for Pauli flow: with the past's equations as rows the matrix does not depend on the node, and one is enough | definitions read and re-derived from the stabilisers; search against a brute force over orders and sets; determinism on the dense oracle; erratum (1) and the claim against (5) tested (`tests/test_qubit_flows.py`), (2) by the pattern's own validation |
| Stabiliser states in graph form, local complementation, Pauli measurements and `CZ` in this form | S. Anders, H. J. Briegel, Phys. Rev. A 73, 022334 (2006), arXiv:quant-ph/0504117, Theorem 3; existence of the form: M. Van den Nest, J. Dehaene, B. De Moor, Phys. Rev. A 69, 022316 (2004); Pauli measurements of graph states: M. Hein, J. Eisert, H. J. Briegel, Phys. Rev. A 69, 062311 (2004) | graphix's Clifford order instead of the paper's table; one rule (local complementation) used for measurements and for `CZ` | rule derived in `qassian.qubit.graph_form`; state vectors, tableau oracle; Anders and Briegel read, the two others cited from memory |
| Removal of Pauli measurements from a pattern | M. Backens, H. Miller-Bakewell, G. de Felice, L. Lobski, J. van de Wetering, Quantum 5, 421 (2021), arXiv:2003.01664, Lemmas 4.3–4.11, Theorem 4.12; R. Raussendorf, D. E. Browne, H. J. Briegel, Phys. Rev. A 68, 022312 (2003) | planes as in "Qubits"; the paper fixes outcomes at 0, qassian follows certain outcomes | the rules derived, every branch against the dense oracle; Theorem 4.12 read and quoted, tested on 40 patterns with a flow; the 2003 paper cited from memory |

Three cited papers have errors: Booth and Markham (2023), Browne et al. (2007) and Simmons (2021), listed above.

## Figures of merit **[tested]**

`qassian.gaussian.GaussianState`, checked against the Fock oracle and, where it has them, qttlind:

* **Purity** `Tr ρ² = 1/(2^M √det V)`. **Entropy** von Neumann, in **nats** by default
  (`entropy(base=2)` for bits).
* **Fidelity** is the *squared* Uhlmann fidelity `F = (Tr √(√ρ σ √ρ))²` (= `|⟨ψ|φ⟩|²` for pure
  states), as in qttlind. Pure Williamson modes (`ν − ½ < pure_tol · max(1, ‖S‖²)`, default
  `PURE_TOL = 1e-12`) are projected out exactly, then mixed states use Banchi, Braunstein &
  Pirandola (2015); this avoids the `√ε` amplification of round-off near `ν = ½`.
* **Logarithmic negativity** `E_N = log‖ρ^{T_A}‖₁` in **bits** by default (`base=math.e` for
  nats), as in qttlind: the two-mode squeezed vacuum has `E_N = 2r / ln 2`.
* **Photon moments**: `⟨n_k⟩`, `Cov(n_j, n_k)`, and `(⟨a⟩, ⟨a†a⟩, ⟨aa⟩)` with
  `N_jk = ⟨a_j† a_k⟩`, `A_jk = ⟨a_j a_k⟩`.
* **Wigner function** normalised to `∫ W d^{2M}r = 1` over `(x, p)` (not over `α`).

## Decompositions **[tested]**

`qassian.core.linalg` is the only module that calls LAPACK (**[guarded]**). Its symplectic
decompositions follow these rules:

* **Ordering.** Williamson `ν` ascending; Bloch–Messiah `r >= 0` descending (most squeezed
  supermode first); Takagi `s` descending.
* **Factors.** `williamson`: `V = S diag(ν, ν) Sᵀ`, `S` symplectic. `bloch_messiah`:
  `S = O1 diag(e^{−r}, e^{r}) O2`, `O1`, `O2` orthogonal symplectic to round-off; the supermodes are
  `U[:, k]` with `O1 = [[Re U, −Im U], [Im U, Re U]]`. `takagi`: `A = U diag(s) Uᵀ`, `U` unitary.
* **Degeneracy.** Values within a relative `rtol` (default `1e-8`, `DEGENERACY_RTOL`) form a group;
  every decomposition returns its `groups`. Squeezing below `rtol` is reported as `r = 0`
  (reconstruction error at most about `rtol · ‖S‖`). Grouping values that differ by `ε` (a larger
  `rtol`) costs a reconstruction error of order `ε`.
* **Gauge.** Inside a group the factors are defined only up to a rotation: `O(k)` for equal
  `r > 0` and equal `s > 0`, the passive `U(k)` for `r = 0`, `s = 0` and every Williamson group. It
  is fixed by **orthogonal Procrustes against a reference basis**: the `k` reference columns with
  the largest weight in the group's subspace are selected (in reference order) and the group is
  rotated to be closest to them. The default reference is the input modes; `reference=` accepts a
  previous result (to keep a parameter sweep continuous) or a user basis (e.g. Hermite–Gauss mode
  functions). For a one-dimensional group this fixes the sign (largest component of positive real
  part) or the phase (largest component real positive). Results therefore do not depend on the
  basis LAPACK happens to return.
* **Physical projection.** `nearest_physical_covariance` raises every symplectic eigenvalue below
  `1/2` to `1/2` in the Williamson basis: the correction is pure added noise and vanishes for a
  physical input (eigenvalues within `atol · max(1, max|V|)` below `1/2`, default `atol = 1e-12`,
  are Williamson round-off and count as physical: the input is returned unchanged). It is not the
  Frobenius-nearest physical matrix (a semidefinite program).

## Comparison with other libraries

How the same decompositions come out of The Walrus 0.22, Strawberry Fields 0.23 and MrMustard
0.7.3 (read from their sources and checked numerically, October 2026). All three use ħ = 2
(vacuum `V = I`) and the xxpp ordering with `Ω = [[0, I], [−I, 0]]`; apart from ħ this is qassian's
convention. Decomposition *factors* do not depend on ħ; symplectic eigenvalues scale with it
(vacuum `ν = 1` there, `1/2` here). Entries marked **[contract]** are asserted by
`tests/contract/test_contract_thewalrus.py` (marker `thewalrus`, extra `compare`): the matrix
relating the two results is computed and must have exactly the stated form, acting inside the
degeneracy groups only. Strawberry Fields and MrMustard are not installed for the tests (heavy
dependencies); their entries were checked by running their decomposition code by hand.

| | qassian | The Walrus (`thewalrus.decompositions`) | Strawberry Fields (`sf.decompositions`) |
| --- | --- | --- | --- |
| Williamson: result | `(nu, S, groups)`, `V = S diag(ν, ν) Sᵀ` | `(Db, S)`, `V = S Db Sᵀ` | `(Db, S)`, `V = S Db Sᵀ` (the docstring says `Sᵀ Db S`; the code returns the former) |
| Williamson: order of ν | ascending | LAPACK's Schur order, unsorted **[contract]** | Schur order, unsorted |
| Williamson: gauge | Procrustes (sign/phase per mode, `U(k)` per group) | LAPACK's per-mode rotation **[contract]** | LAPACK's; can differ from The Walrus's |
| Bloch–Messiah: result | `S = O1 diag(e^{−r}, e^{r}) O2` | `S = O D Q`, `D = diag(e^{r}, e^{−r})` | `S = O1 D O2`, `D = diag(e^{r}, e^{−r})` |
| Bloch–Messiah: blocks | squeezed quadrature first | anti-squeezed first: `O = O1 Ω K`, `K` a gauge rotation **[contract]** | anti-squeezed first; per-mode signs can differ from The Walrus |
| Bloch–Messiah: order | `r` descending | `r` descending **[contract]** | `r` descending |
| Bloch–Messiah: no squeezing | `O1 = I`, `O2 = S` | `O = I`, `Q = S` **[contract]** | `O1 = S`, `O2 = I` |
| Bloch–Messiah: degeneracy | relative `rtol` (1e-8), reported in `groups` | not detected; LAPACK's basis **[contract]** | values rounded to 9 decimals, then an SVD per group |
| Takagi: result | `(s, U, groups)`, `s` descending | `(s, U)`, `s` descending | `(s, U)`, `s` descending and rounded to 13 decimals |
| Takagi: gauge | sign / `O(k)` fixed by Procrustes | LAPACK's signs **[contract]** | LAPACK's signs; groups found by rounding |
| Symplectic eigenvalues | ascending, vacuum 1/2 | unsorted, in the input's scale (vacuum 1 for ħ = 2) **[contract]** | — |

**MrMustard 0.7.3** has no Williamson, Bloch–Messiah or Takagi of its own and does not call The
Walrus's (it imports The Walrus only to report its version). Its
`physics.gaussian.symplectic_eigenvals` returns `|eig(iΩ V · 2/ħ)|[::2]`: unsorted, in shot-noise
units (vacuum 1).

**What the gauge buys.** In these libraries the gauge is whatever LAPACK returns: repeatable on one
machine, but with nothing else guaranteed. For example, The Walrus's Williamson factor changes when
the same covariance is rescaled from ħ = 1 to ħ = 2, or when the modes are relabelled and then
relabelled back. The Walrus and Strawberry Fields can also return different supermode signs for the
same matrix. qassian's factors are invariant under the ħ rescaling and follow a relabelling of the
modes (`S(PVPᵀ) = P S(V)` for non-degenerate ν; inside a degenerate group the columns may be
reordered) **[tested]**. With `reference=` they also stay continuous along a parameter sweep. To
compare a qassian result with one of these libraries, compare gauge-invariant quantities (ν, r, s,
`O1 D O2`, projectors on degenerate groups) or compute the relating rotation as the contract tests
do.

## Errors and warnings

* Every deliberate error derives from `qassian.errors.QassianError`: `InputError` (also a
  `ValueError`) for invalid arguments, with the subclasses `ShapeError` (inconsistent shapes or
  mode counts), `PhysicalityError` (a state or channel that violates quantum mechanics beyond the
  numerical tolerance) and `CalibrationError` (calibration data the model cannot produce);
  `ConvergenceError` (also a `RuntimeError`) for iterative methods that fail.
* Validate at public entry points; messages state what was expected and what was received.
  Scalars go through `qassian.core._checks` (`finite`, `in_range`, `positive`, `non_negative`,
  `integer`): a value that is not a real number at all also raises `InputError`.
* Warnings derive from `QassianWarning`: `ApproximationWarning` when a result relies on an
  approximation (for instance moment-matched phase noise), `CutoffWarning` when a Fock cutoff is
  nearly exhausted. The test suite turns them into errors unless a test expects them.

## Randomness

* Every stochastic function takes a `numpy.random.Generator` (argument `rng`); the legacy global
  state (`np.random.seed`, `np.random.normal`, …) is never used. Tests use the seeded `rng`
  fixture. **[guarded]** by `tests/test_guards.py`.

## Architecture rules **[guarded]**

Checked by parsing every module (`tests/test_guards.py`), each guard being itself tested on
synthetic violations:

* the layer rule of `qassian._layers` (a module imports its own layer or lower ones; `errors`
  imports nothing from qassian; `reference` imports nothing from qassian and is imported by tests only;
  subpackages never import the package root);
* `qttlind` is imported only in `qassian.backends`, and every other module imports in an interpreter
  where qttlind is absent;
* `numpy.linalg` and `scipy.linalg` are used only in `qassian.core.linalg` and the oracles;
* every module has a docstring; every public module an `__all__` that lists real names; every
  public function a docstring, with a numpydoc *Parameters* section when it takes arguments.

## Feature flags

`qassian.FEATURES` lists the implemented capabilities, `qassian.KNOWN_FEATURES` every planned one (with
the session that delivers it). A name enters `FEATURES` only when its API is complete and tested.
Callers check features (`qassian.require("gaussian")`), never a bare import.
