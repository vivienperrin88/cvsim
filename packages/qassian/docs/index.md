# qassian

**Hardware-aware simulation of multimode continuous-variable quantum optics, with noise accounting.**

qassian models multimode CV photonic experiments — frequency-comb and waveguide squeezers, supermode
bases, mode-selective homodyne detection and photon subtraction, reconfigurable cluster states,
Gaussian reservoir computing — and books every imperfection in a **noise ledger**.

It is developed next to qttlind, in the same repository: qttlind's quantics comb is an optional
backend for non-Gaussian and Lindblad dynamics, and its Gaussian engine can be selected in place
of qassian's own; the two are cross-validated.

```python
import qassian

assert qassian.__version__
```

The {download}`guide book (PDF) <book/qassian-guide.pdf>` explains the conception, the mathematics,
the algorithms and the physical models in one document.

```{toctree}
:hidden:
:maxdepth: 2

quickstart
installation
guide/index
tutorials/index
design/architecture
design/roadmap
design/equivalence
testing/strategy
testing/catalog
conventions
api/index
changelog
```
