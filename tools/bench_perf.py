#!/usr/bin/env python3
"""Measure 5-run median end-to-end Release wall-clock timings of cmd/audit_suite across JS, Wasm-GC, and Native."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def artifact_cmd(target: str) -> list[str]:
    if target == "js":
        p = ROOT / "_build" / "js" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.js"
        if not p.is_file():
            raise SystemExit(f"Missing JS release artifact: {p}. Run: moon build --target js --release")
        return ["node", str(p)]
    if target == "wasm-gc":
        p = ROOT / "_build" / "wasm-gc" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.wasm"
        if not p.is_file():
            raise SystemExit(f"Missing Wasm-GC release artifact: {p}. Run: moon build --target wasm-gc --release")
        return ["moonrun", str(p)]
    if target == "native":
        base = ROOT / "_build" / "native" / "release" / "build" / "cmd" / "audit_suite"
        candidates = (
            [base / "audit_suite.exe", base / "audit_suite"]
            if os.name == "nt"
            else [base / "audit_suite", base / "audit_suite.exe"]
        )
        for cand in candidates:
            if cand.is_file():
                return [str(cand)]
        raise SystemExit(f"Missing Native release artifact in {base}. Run: moon build --target native --release")
    raise ValueError(f"Unsupported target: {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5, help="Measured runs per backend (default: 5)")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    args = parser.parse_args()
    if args.runs < 1:
        raise SystemExit("--runs must be >= 1")

    results: dict[str, dict[str, float | int]] = {}
    if not args.json:
        print(
            f"Release end-to-end benchmark: cmd/audit_suite "
            f"(18 multivariate/chemometrics scenarios incl. wide NIR SIMPLS/NIPALS, 3-response PLS2, PLS-DA, PLSSVD/PLSCanonical, Classic+Ridge CCA, OPLS+S-Plot, ASTM E1655 diag + permutation, FastICA 3 contrasts, PCA-MSP; median of {args.runs} runs)"
        )

    for target in ("js", "wasm-gc", "native"):
        cmd = artifact_cmd(target)
        # Warmup run to prime OS/runtime caches
        warm = subprocess.run(cmd, cwd=str(ROOT), check=True, capture_output=True, text=True, encoding="utf-8")
        scenarios = sum(1 for ln in warm.stdout.splitlines() if ln.strip().startswith("{"))
        times_ms = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            subprocess.run(cmd, cwd=str(ROOT), check=True, capture_output=True)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(times_ms)
        mn = min(times_ms)
        mx = max(times_ms)
        results[target] = {
            "scenarios": scenarios,
            "runs": args.runs,
            "median_ms": round(med, 2),
            "min_ms": round(mn, 2),
            "max_ms": round(mx, 2),
        }
        if not args.json:
            print(
                f"  {target:7s}: median = {med:7.2f} ms (min = {mn:7.2f} ms, max = {mx:7.2f} ms, scenarios = {scenarios})"
            )

    if args.json:
        print(json.dumps({"ok": True, "suite": "cmd/audit_suite", "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
