"""Execute the tutorial and reproduction notebooks in place (outputs saved), and report failures and timings.

    uv run python tools/run_notebooks.py                 # all notebooks, quick mode
    uv run python tools/run_notebooks.py 06 08           # selected notebooks (by prefix)
    QASSIAN_PAPER_SIZE=1 uv run python tools/run_notebooks.py --timeout 36000
    uv run python tools/run_notebooks.py --check         # execute, write nothing, fail on stale outputs

Each notebook's ``checks`` dictionary (``name -> (error, tolerance)``), when it defines one, is
verified after execution: the script fails if any error exceeds its tolerance. With ``--check`` it
also fails when the outputs it produces differ from the committed file (the committed outputs must
be exactly what running the notebook gives; rerun without ``--check`` to refresh them).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

CHECK_CELL = """
try:
    _c = checks
except NameError:
    _c = {}
_bad = {k: v for k, v in _c.items() if not (v[0] <= v[1])}
print("QASSIAN_CHECKS", len(_c), "failed:", _bad)
assert not _bad, f"checks failed: {_bad}"
"""


def merge_adjacent_streams(nb: nbformat.NotebookNode) -> None:
    """Join consecutive stream outputs of the same name (stdout, stderr) into one, in place.

    The kernel sends what a cell prints every 0.2 s, so a cell that computes for longer between two
    prints (or is stalled on a loaded machine) gives two outputs instead of one. Joining them makes
    the saved file independent of timing. Outputs separated by a figure stay apart, in their order
    (nbclient's ``coalesce_streams`` would move them before the figure).
    """
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        merged: list[nbformat.NotebookNode] = []
        for out in cell.outputs:
            prev = merged[-1] if merged else None
            if prev is not None and out.output_type == prev.output_type == "stream" and out.name == prev.name:
                prev.text += out.text
            else:
                merged.append(out)
        cell.outputs = merged


def execute(nb: nbformat.NotebookNode, timeout: int) -> None:
    """Run ``nb`` in a fresh kernel, its outputs saved in place; start the kernel a second time if it never answered.

    A clock correction on the machine (a resumed laptop, WSL) can end nbclient's 60 s wait for the
    kernel after a few seconds. No cell has run at that point, so a second start hides no failure.
    """
    for attempt in (1, 2):
        # record_timing=False: no execution timestamps in the saved file, so a rerun leaves it unchanged
        client = NotebookClient(
            nb,
            timeout=timeout,
            kernel_name="python3",
            resources={"metadata": {"path": str(NB_DIR)}},
            record_timing=False,
        )
        try:
            client.execute()
            return
        except RuntimeError as exc:
            if attempt == 2 or "Kernel didn't respond" not in str(exc):
                raise


def run(path: Path, timeout: int, write: bool) -> tuple[bool, float, str]:
    committed = path.read_text(encoding="utf-8")
    nb = nbformat.read(path, as_version=4)
    probe = nbformat.v4.new_code_cell(CHECK_CELL)
    nb.cells.append(probe)
    t0 = time.perf_counter()
    try:
        execute(nb, timeout)
        ok, msg = True, ""
    except Exception as exc:
        ok, msg = False, str(exc).splitlines()[-1] if str(exc) else type(exc).__name__
    dt = time.perf_counter() - t0
    summary = ""
    for out in probe.get("outputs", []):
        if out.get("name") == "stdout" and "QASSIAN_CHECKS" in out.get("text", ""):
            summary = out["text"].strip()
    nb.cells.pop()  # never save the probe
    merge_adjacent_streams(nb)
    if write and ok:
        nbformat.write(nb, path)
    elif ok and nbformat.writes(nb) + "\n" != committed:
        ok, summary = False, "outputs differ from the committed file: rerun tools/run_notebooks.py and commit"
    return ok, dt, summary or msg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefixes", nargs="*", help="notebook name prefixes (default: all)")
    ap.add_argument("--timeout", type=int, default=3600, help="per-cell timeout in seconds")
    ap.add_argument("--check", action="store_true", help="execute without writing outputs")
    args = ap.parse_args()
    paths = sorted(NB_DIR.glob("[0-9][0-9]_*.ipynb"))
    if not paths:
        print(f"no notebooks in {NB_DIR}")
        return 0
    if args.prefixes:
        paths = [p for p in paths if any(p.name.startswith(x) for x in args.prefixes)]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    # the kernel inherits this environment: an MPLBACKEND set in the shell (e.g. Agg) would replace
    # the inline figures by warnings, so the backend is fixed here
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    failed = 0
    for p in paths:
        ok, dt, info = run(p, args.timeout, write=not args.check)
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {dt:8.1f} s  {p.name}  {info}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
