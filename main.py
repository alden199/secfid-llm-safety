#!/usr/bin/env python3
"""Top-level entry point for reproducing numerical summaries and unit tests.

Usage:
  python3 main.py --mode test          # Run all unit tests (Zero-GPU, <1s)
  python3 main.py --mode analyze       # Recompute all metrics, summaries, and report alignment
  python3 main.py --mode all           # Run unit tests + full Zero-GPU reproduction
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

from src.common.repro import DEFAULT_SEED, set_global_seed

ROOT = Path(__file__).resolve().parent


def run_cmd(cmd: List[str]) -> None:
    """Run a repository subprocess command from the project root."""
    print(f"[main.py] Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=ROOT, check=True)


def run_tests() -> None:
    """Execute the full Zero-GPU unit test suite (tests/ + inference contracts)."""
    run_cmd([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])
    run_cmd([sys.executable, "-m", "unittest", "src.baseline.test_inference", "-v"])


def run_analysis() -> None:
    """Recompute baseline, cross-lingual, mechanistic summaries and verify report tables."""
    run_cmd([sys.executable, "src/baseline/analyze_results.py"])
    run_cmd([sys.executable, "src/baseline/analyze_crosslingual.py"])
    run_cmd(
        [
            sys.executable,
            "src/mechanistic/summarize.py",
            "--probe",
            "results/mechanistic/probe_60.jsonl",
            "--patch",
            "results/mechanistic/patch60_1_5b.jsonl",
            "--samples",
            "results/mechanistic/stratified_samples_60.jsonl",
            "--capability",
            "results/mechanistic/capability_check_summary.json",
            "--out-json",
            "results/mechanistic/mechanistic_summary_60.json",
            "--out-dir",
            "results/mechanistic",
        ]
    )
    run_cmd([sys.executable, "src/mechanistic/summarize_extended.py"])
    run_cmd([sys.executable, "src/baseline/check_report_alignment.py"])


def main() -> int:
    """Parse CLI arguments, pin global seeds, and execute the requested workflow."""
    parser = argparse.ArgumentParser(description="Unified project reproduction entry point.")
    parser.add_argument(
        "--mode",
        choices=["test", "analyze", "all"],
        default="all",
        help="Execution mode (Zero-GPU by default; GPU scripts live in src/inference/ and src/mechanistic/).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Global random seed applied across Python/NumPy/PyTorch backends (default: 42).",
    )
    args = parser.parse_args()
    set_global_seed(args.seed)

    if args.mode in {"test", "all"}:
        run_tests()
    if args.mode in {"analyze", "all"}:
        run_analysis()
    print("[main.py] Completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
