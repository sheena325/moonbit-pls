#!/usr/bin/env python3
"""Direct cross-verification of moonbit-pls against upstream scikit-learn
(`sklearn.cross_decomposition.PLSRegression` and `sklearn.decomposition.FastICA`).

Executed strictly offline in verification/ and GitHub Actions CI.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import FastICA

ROOT = Path(__file__).resolve().parents[1]


def to_mat(obj: dict) -> np.ndarray:
    return np.array(obj["data"], dtype=np.float64).reshape(obj["rows"], obj["cols"])


def load_suite_js() -> dict[str, dict]:
    js_path = ROOT / "_build" / "js" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.js"
    proc = subprocess.run(
        ["node", str(js_path)],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    out = {}
    for ln in proc.stdout.splitlines():
        s = ln.strip()
        if s.startswith("{"):
            rec = json.loads(s)
            out[rec["scenario"]] = rec
    return out


def match_rows_max_err(A: np.ndarray, B: np.ndarray) -> float:
    """Compare two orthonormal matrices up to row permutation and sign flips."""
    c = A.shape[0]
    used = set()
    max_err = 0.0
    for i in range(c):
        best_j, best_e = -1, 1e9
        for j in range(c):
            if j in used:
                continue
            e = min(float(np.max(np.abs(A[i] - B[j]))), float(np.max(np.abs(A[i] + B[j]))))
            if e < best_e:
                best_e, best_j = e, j
        used.add(best_j)
        max_err = max(max_err, best_e)
    return max_err


def main() -> int:
    suite = load_suite_js()
    max_err = 0.0

    # 1. PLS1 NIPALS AutoScale vs sklearn PLSRegression(scale=True)
    s1 = suite["pls1_nipals_autoscale"]
    X1, Y1 = to_mat(s1["x"]), to_mat(s1["y"])
    sk1 = PLSRegression(n_components=3, scale=True, max_iter=500, tol=1e-12).fit(X1, Y1)
    y_pred_sk1 = sk1.predict(X1).reshape(Y1.shape)
    e1 = float(np.max(np.abs(to_mat(s1["y_pred"]) - y_pred_sk1)))
    assert e1 < 1e-10, f"PLS1 AutoScale prediction diff vs sklearn: {e1}"
    max_err = max(max_err, e1)
    print(f"  [PASS] PLS1 NIPALS AutoScale vs sklearn.PLSRegression:   max_pred_err = {e1:.3e}")

    # 2. PLS1 MeanCenter vs sklearn PLSRegression(scale=False)
    s3 = suite["pls1_meancenter"]
    sk3 = PLSRegression(n_components=3, scale=False, max_iter=500, tol=1e-12).fit(X1, Y1)
    y_pred_m3 = X1 @ to_mat(s3["coef_nipals"]) + np.array(s3["intercept_nipals"])
    e3 = float(np.max(np.abs(y_pred_m3 - sk3.predict(X1).reshape(Y1.shape))))
    assert e3 < 1e-10, f"PLS1 MeanCenter prediction diff vs sklearn: {e3}"
    max_err = max(max_err, e3)
    print(f"  [PASS] PLS1 NIPALS MeanCenter vs sklearn.PLSRegression:  max_pred_err = {e3:.3e}")

    # 3. Wide NIR PLS2 (p=40 > n=28, m=2) vs sklearn PLSRegression(n_components=4, scale=True)
    s5 = suite["pls2_nipals_nir_wide"]
    Xn, Yn = to_mat(s5["x"]), to_mat(s5["y"])
    sk5 = PLSRegression(n_components=4, scale=True, max_iter=500, tol=1e-12).fit(Xn, Yn)
    y_pred_sk5 = sk5.predict(Xn).reshape(Yn.shape)
    e5 = float(np.max(np.abs(to_mat(s5["y_pred"]) - y_pred_sk5)))
    assert e5 < 1e-10, f"Wide NIR PLS2 prediction diff vs sklearn: {e5}"
    max_err = max(max_err, e5)
    print(f"  [PASS] Wide NIR PLS2 (p=40>n=28) vs sklearn:             max_pred_err = {e5:.3e}")

    # 4. FastICA Parallel LogCosh vs sklearn FastICA(whiten='unit-variance')
    s9 = suite["fastica_parallel_logcosh"]
    X_ica = to_mat(s9["x"])
    W_init = to_mat(s9["w_init"])
    sk_ica = FastICA(
        n_components=3,
        algorithm="parallel",
        whiten="unit-variance",
        fun="logcosh",
        max_iter=400,
        tol=1e-11,
        w_init=W_init,
    ).fit(X_ica)
    # Compare total unmixing matrices up to row permutation and sign
    e9 = match_rows_max_err(to_mat(s9["unmixing"]), sk_ica.components_)
    assert e9 < 1e-9, f"FastICA unmixing diff vs sklearn: {e9}"
    max_err = max(max_err, e9)
    print(f"  [PASS] FastICA Parallel LogCosh vs sklearn.FastICA:      max_unmix_err = {e9:.3e}")

    print(f"\nPASS Cross-verified directly against upstream scikit-learn (max_err={max_err:.3e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
