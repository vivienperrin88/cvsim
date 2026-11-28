# Contributing

`main` is always green: every change arrives through a short-lived branch, with its tests. The
rules are qttlind's (`packages/qttlind/CONTRIBUTING.md`), extended to two packages.

## Workflow

```bash
git switch main && git pull
git switch -c feat/gaussian-channels          # <type>/<topic>; one session = one branch
# ... implement, test, commit often ...
uv run ruff check && uv run ruff format --check            # from the root: both packages
(cd packages/qassian   && uv run mypy && uv run pytest)
(cd packages/qttlind && uv run mypy && uv run pytest)      # when qttlind or the adapter changed
git switch main && git merge --no-ff feat/gaussian-channels
```

## Commits

Small and focused, tests included, [Conventional Commits](https://www.conventionalcommits.org/),
with the package in the scope when it is not obvious:

```
feat(qassian/gaussian): thermal-loss channel with ledger entry
test(qassian/contract): squeezing agrees with qttlind.gaussian on random inputs
fix(qttlind/circuits): ...
build: bump numpy
```

Pre-commit hooks (ruff check and format, whitespace, large files) run on every commit; install
them once with `uv run pre-commit install`. Notebooks are committed **with** their outputs.

## Review checklist

- [ ] `uv run pytest` passes in every package touched (and `--runslow` for numerical changes).
- [ ] New public functions have a docstring with Parameters / Returns / Raises.
- [ ] Every invalid input raises the package's `errors` type with a message saying what was
      expected and what was received; there is a test for it.
- [ ] New numerics are checked against an independent reference (dense oracle, closed form, the
      other Gaussian engine, a measured convergence order) — values, not just "it runs".
- [ ] **Reference baselines (qassian, every session):** every Gaussian or CV feature that The Walrus
      or MrMustard also implements is compared with both in `tests/contract`
      (markers `thewalrus`, `mrmustard`; `packages/qassian/tools/setup_reference_envs.sh` builds the
      MrMustard environment), with the convention mapping stated in the test. CV patterns are also
      compared with qlustrix (marker `qlustrix`; GPL-3.0, so only as a separate process through its
      bridge, never imported or copied; same script), and flows with qlustrix and, for causal flow
      and g-flow on unweighted graphs, with graphix (marker `graphix`, Apache-2.0, extra `compare`).
      A disagreement is
      arbitrated by the Fock oracle or a closed form; an upstream error becomes an
      `xfail(strict=True)` test naming it. `docs/design/equivalence.md` is updated in the same
      session, including what neither library offers and how that part is checked instead.
- [ ] No `numpy.linalg` / `scipy.linalg` call outside the package's `core/linalg.py` on a hot path.
- [ ] A module imports only from its own layer or lower ones (`qassian._layers`; enforced by
      `tests/test_guards.py` in qassian, by review in qttlind).
- [ ] `ruff`, `ruff format --check` and `mypy` are clean; the docs build with `-W`.
- [ ] The package's `CHANGELOG.md` has an entry under "Unreleased"; `PROGRESS.md` is updated.

## Dependencies

```bash
uv add --package qassian <package>       # runtime dependency of one package (keep qassian at NumPy/SciPy)
uv add --dev <package>                 # development tool (root dev group)
uv lock --upgrade-package numpy        # bump one package deliberately
```

Commit `pyproject.toml` and `uv.lock` together; CI installs with `uv sync --locked`.

## Releases

Each package is versioned on its own (semver). Bump `version` in its `pyproject.toml`, move the
"Unreleased" entries of its `CHANGELOG.md`, `uv build --package <name>`, test the wheel in a fresh
environment, then tag `<name>-vX.Y.Z`.
