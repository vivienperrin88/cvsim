"""Build the guide book ``docs/book/qassian-guide.pdf`` from its sources, reproducibly.

    uv run python tools/build_book.py            # numbers, figures, listings, PDF
    uv run python tools/build_book.py --check    # the gate: nothing may differ from what is committed

Four steps, each of which can fail the build:

1. **values** -- every number quoted in the text is computed here with qassian, asserted against
   an independent closed form where one exists, and written as a LaTeX macro to
   ``docs/book/generated/values.tex``. The text never contains a hand-typed result.
2. **figures** -- the data figures of ``docs/book/figures`` (matplotlib, vector PDF, no dates in
   the files). The diagrams are TikZ and live in the chapters.
3. **listings** -- each ``docs/book/listings/*.py`` is run in a fresh namespace; they assert
   every value they show.
4. **latex** -- ``latexmk`` in ``docs/book/build`` (ignored by git), then the PDF is copied next to
   the sources. Undefined references or citations fail the build.

``--check`` recomputes the values and compares them with the committed file, runs the listings and
compiles; it does not rewrite the committed figures or PDF.
"""

from __future__ import annotations

import argparse
import math
import runpy
import shutil
import subprocess
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np

from qassian.core import conventions as cv
from qassian.core import units as u
from qassian.gaussian import GaussianChannel, GaussianState, NoiseLedger, photon
from qassian.hardware import excess, jsa, sources

BOOK = Path(__file__).resolve().parents[1] / "docs" / "book"
MAIN = "qassian-guide"

# Categorical colours in fixed order (blue, orange, aqua, yellow), validated for colour-vision
# deficiencies on a white page; every series is also told apart by a label or a line style.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


# ------------------------------------------------------------------------------- shared models
def default_supermodes() -> jsa.Supermodes:
    """The crystal used throughout the book: 2 nm pump at 397.5 nm, sinc phase matching."""
    pump = jsa.Pump.gaussian(u.angular_bandwidth(2 * u.NM, 397.5 * u.NM))
    crystal = jsa.PhaseMatching.sinc(gvm=400 * u.FS, gvd_signal=300 * u.FS**2, gvd_pump=400 * u.FS**2)
    return jsa.supermodes(pump, crystal)


def lossy_squeezer(r: float = 1.0, eta_escape: float = 0.9, eta_detector: float = 0.8) -> NoiseLedger:
    """The chain of listing 3: squeezer, escape loss, detector loss."""
    return (
        NoiseLedger.start(GaussianState.vacuum(1))
        .gate(cv.squeezing(r), component="squeezer")
        .channel(GaussianChannel.loss(eta_escape), component="escape", kind="loss")
        .channel(GaussianChannel.loss(eta_detector), component="detector", kind="loss")
    )


# ------------------------------------------------------------------------------- values
def compute_values() -> dict[str, str]:
    """``{macro name: formatted value}``; every entry is asserted against a reference first."""
    out: dict[str, str] = {}

    out["valDbPerNeper"] = f"{cv.DB_PER_NEPER:.3f}"
    assert math.isclose(cv.DB_PER_NEPER, 20 / math.log(10))

    # lossy squeezer (chapter on the ledger)
    led = lossy_squeezer()
    rows = {row.label: row.variance for row in led.budget()}
    assert math.isclose(rows["signal"], 0.72 * math.exp(-2.0))
    assert math.isclose(rows["escape"], 0.08) and math.isclose(rows["detector"], 0.2)
    measured = float(cv.db_from_variance(led.state.cov[0, 0]))
    assert math.isclose(measured, 10 * math.log10(0.72 * math.exp(-2.0) + 0.28))
    out["valLedgerSignal"] = f"{rows['signal']:.4f}"
    out["valLedgerDb"] = f"{measured:.2f}"
    out["valLedgerLost"] = f"{cv.DB_PER_NEPER + measured:.2f}"
    out["valLedgerEsc"] = f"{led.db_recovered('escape'):.2f}"
    out["valLedgerDet"] = f"{led.db_recovered('detector'):.2f}"
    out["valLedgerBoth"] = f"{led.db_recovered('escape') + led.db_recovered('detector'):.2f}"

    # sources
    sm = default_supermodes()
    out["valGridN"] = str(sm.grid.size)
    out["valSchmidtK"] = f"{sm.schmidt_number:.1f}"
    out["valSchmidtKept"] = str(sm.kept)
    out["valSchmidtFirst"] = f"{sm.coefficients[0]:.3f}"
    assert math.isclose(float(np.sum(sm.coefficients**2)), 1.0, rel_tol=1e-12)

    opo = sources.SPOPO.from_cavity(sm)
    sq, anti = opo.output().quadrature_db()
    sig = 0.5
    x = sources.DEFAULT_ANALYSIS_FREQUENCY / opo.linewidth
    eta = opo.escape_efficiency
    assert math.isclose(10 ** (sq[0] / 10), 1 - eta * 4 * sig / ((1 + sig) ** 2 + x**2), rel_tol=1e-12)
    assert math.isclose(10 ** (anti[0] / 10), 1 + eta * 4 * sig / ((1 - sig) ** 2 + x**2), rel_tol=1e-12)
    out["valOpoEta"] = f"{eta:.3f}"
    out["valOpoGammaMHz"] = f"{u.hertz(opo.linewidth) / u.MHZ:.2f}"
    out["valOpoSq"] = f"{sq[0]:.2f}"
    out["valOpoAnti"] = f"{anti[0]:.2f}"
    out["valOpoSqLast"] = f"{sq[-1]:.2f}"

    guide = sources.Waveguide(sm)
    gsq, ganti = guide.output().quadrature_db()
    a = guide.attenuation_length
    vx = 0.5 * (math.exp(-(2 + a)) + a * (1 - math.exp(-(2 + a))) / (2 + a))  # r = 1, before the coupler
    assert math.isclose(10 ** (gsq[0] / 10), 0.9 * 2 * vx + 0.1, rel_tol=1e-12)
    out["valWgEtaProp"] = f"{guide.propagation_transmissivity:.3f}"
    out["valWgEtaEff"] = f"{guide.effective_transmissivity()[0]:.3f}"
    out["valWgSq"] = f"{gsq[0]:.2f}"
    out["valWgAnti"] = f"{ganti[0]:.2f}"

    # calibration of the published -0.45 dB / +0.7 dB reading under pure loss
    fit = excess.calibrate(-0.45, 0.7)
    vm, vp = 10**-0.045, 10**0.07
    assert math.isclose(fit.efficiency, (vp - 1) * (1 - vm) / (vp + vm - 2), rel_tol=1e-12)
    out["valCalR"] = f"{fit.r:.3f}"
    out["valCalEta"] = f"{fit.efficiency:.3f}"
    out["valCalRdB"] = f"{cv.db_from_r(fit.r):.2f}"

    # heralded photon, r = 0.5, detector efficiency 0.6
    lam2 = math.tanh(0.5) ** 2
    h = photon.herald(GaussianState.two_mode_squeezed(0.5), [1], [1], 25, efficiency=0.6)
    assert math.isclose(h.probability, 0.6 * lam2 * (1 - lam2) / (1 - 0.4 * lam2) ** 2, rel_tol=1e-10)
    assert math.isclose(h.dm[1, 1].real, (1 - 0.4 * lam2) ** 2, rel_tol=1e-10)
    out["valHeraldP"] = f"{h.probability:.4f}"
    out["valHeraldF"] = f"{h.dm[1, 1].real:.4f}"
    return out


def values_tex(values: dict[str, str]) -> str:
    lines = ["% Generated by tools/build_book.py -- do not edit; every value is asserted there."]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in sorted(values.items())]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------- figures
def _style() -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "lines.linewidth": 1.5,
            "legend.frameon": False,
            "figure.dpi": 150,
            "pdf.fonttype": 42,
            "svg.hashsalt": "qassian",
        }
    )


def _save(fig: object, name: str) -> None:
    path = BOOK / "figures" / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None, "Producer": None})  # type: ignore[attr-defined]
    print(f"figure  {path.relative_to(BOOK)}")


def fig_wigner() -> None:
    """Wigner functions of the vacuum, a squeezed vacuum and the same after loss."""
    import matplotlib.pyplot as plt

    q = np.linspace(-3, 3, 241)
    squeezed = GaussianState.squeezed(0.8)
    cases = [
        ("vacuum", GaussianState.vacuum(1)),
        ("squeezed, $r = 0.8$", squeezed),
        ("then 40 % loss", GaussianChannel.loss(0.6).apply(squeezed)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.25), sharey=True)
    circle = np.linspace(0, 2 * np.pi, 200)
    for ax, (title, state) in zip(axes, cases):
        W = state.wigner_grid(q, q)
        ax.contourf(q, q, W, levels=np.linspace(0.02, 0.5, 9) / np.pi * 2, cmap="Blues", extend="max")
        # dashed circle: one standard deviation of the vacuum, radius sqrt(1/2)
        ax.plot(math.sqrt(0.5) * np.cos(circle), math.sqrt(0.5) * np.sin(circle), color=INK, lw=0.7, ls="--")
        ax.set_title(f"{title}\npurity {state.purity():.2f}", fontsize=8)
        ax.set_xlabel("$x$")
        ax.set_aspect("equal")
        ax.grid(False)
    axes[0].set_ylabel("$p$")
    _save(fig, "wigner")
    plt.close(fig)


def fig_budget() -> None:
    """Left: the additive variance budget of the lossy squeezer. Right: squeezing against efficiency."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.4), gridspec_kw={"width_ratios": [1, 1.25]})
    rows = lossy_squeezer().budget()
    names = [row.label for row in rows] + ["total"]
    widths = [row.variance for row in rows] + [sum(row.variance for row in rows)]
    lefts = [0.0, widths[0], widths[0] + widths[1], 0.0]  # a waterfall: each part starts where the last ended
    ypos = [3, 2, 1, 0]
    ax1.barh(ypos, widths, left=lefts, color=[BLUE, ORANGE, AQUA, MUTED], height=0.55)
    for y, left, width in zip(ypos, lefts, widths):
        ax1.text(left + width + 0.015, y, f"{width:.3f}", va="center")
    ax1.set_yticks(ypos, names)
    ax1.set_xlim(0, 0.56)
    ax1.set_xlabel("variance of $x$ (shot-noise units)")
    ax1.grid(axis="y", visible=False)

    eta = np.linspace(0.0, 1.0, 201)
    for r, colour, style in ((0.5, BLUE, "-"), (1.0, ORANGE, "--"), (1.5, AQUA, "-.")):
        db = 10 * np.log10(eta * math.exp(-2 * r) + 1 - eta)
        ax2.plot(eta, db, color=colour, ls=style)
        ax2.text(1.01, db[-1], f"$r = {r}$", va="center")
    with np.errstate(divide="ignore"):
        ax2.plot(eta, 10 * np.log10(1 - eta), color=MUTED, lw=0.8, ls=":")
    ax2.text(0.6, -11.5, "loss limit $10\\log_{10}(1-\\eta)$ (dotted)", color=INK, ha="right")
    ax2.set_ylim(-14, 0.5)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("total efficiency $\\eta$")
    ax2.set_ylabel("squeezing (dB)")
    _save(fig, "budget")
    plt.close(fig)


def fig_jsa(sm: jsa.Supermodes) -> None:
    """The joint spectral amplitude, its Schmidt coefficients and the first supermodes."""
    import matplotlib.pyplot as plt

    thz = sm.grid.detunings / (2 * np.pi) / 1e12
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.2), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    ax = axes[0]
    ax.pcolormesh(thz, thz, np.abs(sm.jsa), cmap="Blues", shading="auto", rasterized=True)
    ax.set_xlabel("signal detuning (THz)")
    ax.set_ylabel("idler detuning (THz)")
    ax.set_aspect("equal")
    ax.set_xlim(-70, 70)
    ax.set_ylim(-70, 70)
    ax.grid(False)
    ax.set_title("$|J(\\Omega_s, \\Omega_i)|$", fontsize=8)

    ax = axes[1]
    k = np.arange(sm.kept)
    ax.vlines(k, 0, sm.coefficients[: sm.kept], color=BLUE, lw=1.2)
    ax.plot(k, sm.coefficients[: sm.kept], "o", color=BLUE, ms=2.5)
    ax.set_xlabel("supermode $k$")
    ax.set_title(f"Schmidt coefficients $s_k$, $K = {sm.schmidt_number:.1f}$", fontsize=8)
    ax.set_ylim(0, None)

    ax = axes[2]
    functions = np.abs(sm.functions) * math.sqrt(2 * np.pi * 1e12)  # per sqrt(THz)
    for j, colour, style in ((0, BLUE, "-"), (1, ORANGE, "--"), (2, AQUA, "-.")):
        ax.plot(thz, functions[:, j], color=colour, ls=style, label=f"$k = {j}$")
    ax.set_xlim(-30, 30)
    ax.set_xlabel("detuning (THz)")
    ax.set_title("$|u_k(\\Omega)|$ (THz$^{-1/2}$)", fontsize=8)
    ax.legend(loc="upper right", handlelength=2.2)
    fig.tight_layout()
    _save(fig, "jsa")
    plt.close(fig)


def fig_spopo(sm: jsa.Supermodes) -> None:
    """Squeezing and antisqueezing spectra of three supermodes of the SPOPO."""
    import matplotlib.pyplot as plt

    opo = sources.SPOPO.from_cavity(sm)
    x = np.logspace(-2, 1.3, 300)
    spec = opo.spectrum(x * opo.linewidth)
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for j, colour in ((0, BLUE), (15, ORANGE), (31, AQUA)):
        ax.plot(x, 10 * np.log10(spec.squeezed[j]), color=colour, label=f"supermode {j}")
        ax.plot(x, 10 * np.log10(spec.antisqueezed[j]), color=colour, ls="--")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("analysis frequency $\\Omega/\\gamma$")
    ax.set_ylabel("noise (dB, shot noise = 0)")
    ax.text(0.011, 5.6, "antisqueezed (dashed)", color=INK)
    ax.text(0.011, -5.9, "squeezed (solid)", color=INK)
    ax.set_ylim(-6.8, 6.8)
    ax.legend(loc="center right")
    _save(fig, "spopo")
    plt.close(fig)


def fig_waveguide(sm: jsa.Supermodes) -> None:
    """Distributed against lumped propagation loss in a single-pass waveguide."""
    import matplotlib.pyplot as plt

    loss = np.linspace(0.0, 3.0, 61)
    exact, lumped, eta_eff, eta_prop = [], [], [], []
    for db_cm in loss:
        g = sources.Waveguide(sm, loss_db_per_cm=float(db_cm), output_coupling=1.0)
        exact.append(g.output().quadrature_db()[0][0])
        eta = g.propagation_transmissivity
        lumped.append(10 * math.log10(eta * math.exp(-2 * g.r0) + 1 - eta))
        eta_prop.append(eta)
        eta_eff.append(g.effective_transmissivity()[0])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.4))
    ax1.plot(loss, exact, color=BLUE, label="loss along the guide (exact)")
    ax1.plot(loss, lumped, color=ORANGE, ls="--", label="same loss after the guide")
    ax1.set_xlabel("propagation loss (dB/cm), 10 mm guide")
    ax1.set_ylabel("squeezing of supermode 0 (dB)")
    ax1.legend(loc="lower right")
    ax1.set_ylim(-9, -2)
    ax2.plot(eta_prop, eta_eff, color=BLUE)
    ax2.plot([0.5, 1], [0.5, 1], color=MUTED, lw=0.8, ls=":")
    ax2.text(0.74, 0.70, "equal", color=INK, rotation=38)
    ax2.set_xlabel("propagation transmissivity $e^{-\\kappa\\ell}$")
    ax2.set_ylabel("effective transmissivity $\\eta_\\mathrm{eff}$")
    ax2.set_xlim(0.5, 1)
    ax2.set_ylim(0.5, 1.02)
    fig.tight_layout()
    _save(fig, "waveguide")
    plt.close(fig)


def fig_herald() -> None:
    """Heralded single photon: fidelity and heralding probability against detector efficiency."""
    import matplotlib.pyplot as plt

    etas = np.linspace(0.1, 1.0, 10)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.3))
    fine = np.linspace(0.1, 1.0, 200)
    for r, colour, style, marker in ((0.3, BLUE, "-", "o"), (0.6, ORANGE, "--", "s"), (0.9, AQUA, "-.", "^")):
        lam2 = math.tanh(r) ** 2
        state = GaussianState.two_mode_squeezed(r)
        hs = [photon.herald(state, [1], [1], 30, efficiency=float(e)) for e in etas]
        ax1.plot(fine, (1 - (1 - fine) * lam2) ** 2, color=colour, ls=style, label=f"$r = {r}$")
        ax1.plot(etas, [h.dm[1, 1].real for h in hs], marker, color=colour, ms=3)
        ax2.plot(fine, fine * lam2 * (1 - lam2) / (1 - (1 - fine) * lam2) ** 2, color=colour, ls=style)
        ax2.plot(etas, [h.probability for h in hs], marker, color=colour, ms=3)
    ax1.set_xlabel("heralding efficiency $\\eta$")
    ax1.set_ylabel("fidelity with $|1\\rangle$")
    ax1.legend(loc="lower right")
    ax2.set_xlabel("heralding efficiency $\\eta$")
    ax2.set_ylabel("heralding probability")
    fig.tight_layout()
    _save(fig, "herald")
    plt.close(fig)


def fig_cutoff() -> None:
    """Population left above the Fock cutoff for squeezed vacua: how to choose a cutoff."""
    import matplotlib.pyplot as plt

    cutoffs = np.arange(4, 61, 4)
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    for r, colour, style, marker in ((0.5, BLUE, "-", "o"), (1.0, ORANGE, "--", "s"), (1.5, AQUA, "-.", "^")):
        missing = []
        for n in cutoffs:
            p = photon.pnr_distribution(GaussianState.squeezed(r), [0], int(n))
            missing.append(max(1.0 - float(p.sum()), 1e-17))
        ax.plot(cutoffs, missing, marker, color=colour, ls=style, ms=3, label=f"$r = {r}$ ({cv.db_from_r(r):.1f} dB)")
    ax.axhline(1e-8, color=INK, lw=0.6, ls=":")
    ax.text(59, 2e-8, "default warning level", ha="right", color=INK)
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 2)
    ax.set_xlabel("cutoff (levels per mode)")
    ax.set_ylabel("population above the cutoff")
    ax.legend(loc="lower left")
    _save(fig, "cutoff")
    plt.close(fig)


def make_figures() -> None:
    _style()
    (BOOK / "figures").mkdir(exist_ok=True)
    sm = default_supermodes()
    fig_wigner()
    fig_budget()
    fig_jsa(sm)
    fig_spopo(sm)
    fig_waveguide(sm)
    fig_herald()
    fig_cutoff()


# ------------------------------------------------------------------------------- listings and LaTeX
def run_listings() -> None:
    for path in sorted((BOOK / "listings").glob("*.py")):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            runpy.run_path(str(path), run_name="__book_listing__")
        print(f"listing {path.name}: ok")


def run_latex(copy: bool) -> None:
    if shutil.which("latexmk") is None:
        raise SystemExit("latexmk not found: install TeX Live (latexmk, pgf, listings, algorithmicx) to build the book")
    build = BOOK / "build"
    cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", f"-outdir={build}", f"{MAIN}.tex"]
    done = subprocess.run(cmd, cwd=BOOK, capture_output=True, text=True, check=False)
    log = (build / f"{MAIN}.log").read_text(errors="replace") if (build / f"{MAIN}.log").exists() else done.stdout
    if done.returncode != 0:
        print(log[-4000:])
        raise SystemExit("LaTeX failed")
    bad = [line for line in log.splitlines() if "undefined" in line.lower() or "multiply defined" in line.lower()]
    if bad:
        print("\n".join(bad[:20]))
        raise SystemExit("LaTeX: undefined or multiply defined references")
    if copy:
        shutil.copyfile(build / f"{MAIN}.pdf", BOOK / f"{MAIN}.pdf")
    print(f"latex   {MAIN}.pdf: ok")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="verify against the committed files; write nothing")
    parser.add_argument("--no-latex", action="store_true", help="skip the LaTeX compilation")
    args = parser.parse_args(argv)

    steps: list[tuple[str, Callable[[], None]]] = []
    text = values_tex(compute_values())
    target = BOOK / "generated" / "values.tex"
    if args.check:
        if not target.exists() or target.read_text() != text:
            print("values.tex differs from the recomputed values: run tools/build_book.py and commit the result")
            return 1
        print("values  identical to the committed file")
    else:
        target.parent.mkdir(exist_ok=True)
        target.write_text(text)
        print(f"values  {len(text.splitlines()) - 1} macros written")
        steps.append(("figures", make_figures))
    steps.append(("listings", run_listings))
    if not args.no_latex:
        steps.append(("latex", lambda: run_latex(copy=not args.check)))
    for _, step in steps:
        step()
    return 0


if __name__ == "__main__":
    sys.exit(main())
