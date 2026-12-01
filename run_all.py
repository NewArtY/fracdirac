"""Regenerate the original calculations and the v1.1.0 revision sequentially."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASELINE_JOBS = [
    ("tests", "verification.py"),
    ("analysis", "tables.py"),
    ("figures", "fig1_kinematics.py"),
    ("figures", "fig2_markov.py"),
    ("figures", "fig3_fractional.py"),
    ("figures", "fig4_models.py"),
    ("figures", "fig5_phase_diagram.py"),
    ("figures", "fig6_adiabatic.py"),
    ("figures", "fig7_lzs_maps.py"),
    ("figures", "fig8_fringes.py"),
    ("figures", "graphical_abstract.py"),
]
REVISION_JOBS = [
    ("revision/scripts", name) for name in (
        "regression_check.py", "p0_memory_check.py", "p1_postprocess.py",
        "p2_choi.py", "p2_choi_mp_check.py", "p2b_gauge_covariance.py",
        "p3_scans.py", "p3_figure.py", "p4_figures.py", "validate_results.py")
]
REVISION_PLOTS = {"p3_figure.py", "p4_figures.py"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--revision-only", action="store_true",
                       help="run revision calculations using the shipped v1.0.0 data")
    group.add_argument("--baseline-only", action="store_true",
                       help="run only the original v1.0.0 pipeline")
    parser.add_argument("--plot-only", action="store_true",
                        help="only redraw figures from stored data; no numerical recalculation")
    parser.add_argument("--list", action="store_true", help="list selected jobs without running")
    args = parser.parse_args()
    jobs = ([] if args.revision_only else BASELINE_JOBS) + (
        [] if args.baseline_only else REVISION_JOBS)
    if args.plot_only:
        jobs = [(f, s) for f, s in jobs if f == "figures" or s in REVISION_PLOTS]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", MPLBACKEND="Agg")
    for folder, name in jobs:
        script = ROOT / folder / name
        cmd = [sys.executable, str(script)]
        if args.plot_only and folder == "figures":
            cmd.append("--plot-only")
        if args.list:
            print(f"{folder}/{name}" + (" --plot-only" if len(cmd) > 2 else ""))
            continue
        logdir = ROOT / ("revision/logs" if folder.startswith("revision/") else "output")
        logdir.mkdir(parents=True, exist_ok=True)
        logpath = logdir / (script.stem + ".log")
        started = time.monotonic()
        print(f"[run_all] {folder}/{name} ...", flush=True)
        with logpath.open("w", encoding="utf-8", newline="\n") as log:
            result = subprocess.run(cmd, cwd=script.parent, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        print(f"[run_all]   exit code {result.returncode}, "
              f"{time.monotonic() - started:.0f} s", flush=True)
        if result.returncode:
            print(f"[run_all] See {logpath.relative_to(ROOT)}", file=sys.stderr)
            return result.returncode
    print("[run_all] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
