#!/usr/bin/env python3
"""Build and run the standalone external public-package consumer (`examples/public_consumer`)
inside an isolated `moon work` workspace across JS, Wasm-GC, and Native backends."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"_build", ".git", ".mooncakes", "__pycache__", "node_modules"}


def copy_tree(src: Path, dst: Path) -> None:
    def ignore(directory, names):
        return [n for n in names if n in SKIP]

    shutil.copytree(src, dst, ignore=ignore)


def run_cmd(cmd, cwd: Path, env: dict) -> str:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command {cmd} failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="pls-pub-consumer-") as td:
        ws = Path(td)
        product = ws / "product"
        receiver = ws / "receiver"
        copy_tree(ROOT, product)
        shutil.copytree(ROOT / "examples" / "public_consumer", receiver)
        nested = product / "examples" / "public_consumer"
        if nested.exists():
            shutil.rmtree(nested)

        env = os.environ.copy()
        run_cmd(["moon", "work", "init", "./product", "./receiver"], ws, env)
        env["MOON_WORK"] = str((ws / "moon.work").resolve())

        results = {}
        for target in ("js", "wasm-gc", "native"):
            run_cmd(
                ["moon", "-C", str(receiver), "check", "--target", target, "--deny-warn"],
                ws,
                env,
            )
            out = run_cmd(
                ["moon", "-C", str(receiver), "run", ".", "--target", target],
                ws,
                env,
            )
            lines = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("{")]
            assert lines, f"No JSON output from public_consumer on {target}:\n{out}"
            payload = json.loads(lines[-1])
            assert payload["ok"] is True, f"public_consumer ok=False on {target}: {payload}"
            assert payload["pls_certified"] is True
            assert payload["pca_certified"] is True
            assert payload["ica_certified"] is True
            assert payload["cca_certified"] is True
            assert payload["opls_certified"] is True
            assert payload["pca_alarms"] == 6
            assert payload["svg_bytes"] > 2000
            assert payload["splot_svg_bytes"] > 1500
            assert payload["html_bytes"] > 5000
            results[target] = payload
            print(
                f"  PASS public_consumer [{target:7s}] | sha256={payload['pls_sha256'][:16]} "
                f"| q2={payload['cv_best_q2']:.4f} | amari={payload['ica_amari']:.5f} "
                f"| cca_r1={payload['cca_rho1']:.4f} | opls_r2y={payload['opls_r2_y']:.4f} "
                f"| svg={payload['svg_bytes']}B | html={payload['html_bytes']}B"
            )

        base = results["js"]
        for t in ("wasm-gc", "native"):
            cur = results[t]
            for k in (
                "pls_certified",
                "pca_certified",
                "ica_certified",
                "cca_certified",
                "opls_certified",
                "pls_sha256",
                "pca_alarms",
                "diag_n_eval",
            ):
                assert cur[k] == base[k], (
                    f"Cross-backend mismatch on {k}: js={base[k]} vs {t}={cur[k]}"
                )
            for k in ("pls_r2_y", "cv_best_q2", "ica_amari", "cca_rho1", "opls_r2_y", "svd_s1"):
                assert abs(cur[k] - base[k]) < 1e-11, (
                    f"Cross-backend float mismatch on {k}: js={base[k]} vs {t}={cur[k]}"
                )

    print("PASS Standalone public-package consumer verified across JS, Wasm-GC, and Native!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
