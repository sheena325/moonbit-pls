#!/usr/bin/env python3
"""Direct cross-verification of moonbit-pls against upstream scikit-learn
(`sklearn.cross_decomposition.PLSRegression`, `sklearn.decomposition.FastICA`,
and `sklearn.metrics` for PLS-DA confusion matrix, macro-F1, and ROC-AUC).

Executed strictly offline in verification/ and GitHub Actions CI.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import FastICA
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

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
    assert len(out) == 14, f"Expected 14 audit_suite scenarios, got {len(out)}"
    return out


def match_rows_max_err(A: np.ndarray, B: np.ndarray) -> float:
    """Compare two matrices up to row permutation and sign flips."""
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
    # Note: scikit-learn compares squared weight delta ||dw||^2 < tol,
    # whereas moonbit-pls compares ||dw|| < 1e-12 (equivalent to sklearn tol=1e-24).
    s1 = suite["pls1_nipals_autoscale"]
    X1, Y1 = to_mat(s1["x"]), to_mat(s1["y"])
    sk1 = PLSRegression(n_components=3, scale=True, max_iter=500, tol=1e-24).fit(X1, Y1)
    y_pred_sk1 = np.asarray(sk1.predict(X1), dtype=np.float64).reshape(Y1.shape)
    e1 = float(np.max(np.abs(to_mat(s1["y_pred"]) - y_pred_sk1)))
    assert e1 < 1e-12, f"PLS1 AutoScale prediction diff vs sklearn: {e1}"
    max_err = max(max_err, e1)
    print(f"  [PASS] PLS1 NIPALS AutoScale vs sklearn.PLSRegression:   max_pred_err = {e1:.3e}")

    # 2. PLS1 MeanCenter vs sklearn PLSRegression(scale=False)
    s3 = suite["pls1_meancenter"]
    sk3 = PLSRegression(n_components=3, scale=False, max_iter=500, tol=1e-24).fit(X1, Y1)
    y_pred_m3 = X1 @ to_mat(s3["coef_nipals"]) + np.array(s3["intercept_nipals"])
    y_pred_sk3 = np.asarray(sk3.predict(X1), dtype=np.float64).reshape(Y1.shape)
    e3 = float(np.max(np.abs(y_pred_m3 - y_pred_sk3)))
    assert e3 < 1e-12, f"PLS1 MeanCenter prediction diff vs sklearn: {e3}"
    max_err = max(max_err, e3)
    print(f"  [PASS] PLS1 NIPALS MeanCenter vs sklearn.PLSRegression:  max_pred_err = {e3:.3e}")

    # 3. Wide NIR PLS2 (p=40 > n=28, m=2) vs sklearn PLSRegression(n_components=4, scale=True)
    s5 = suite["pls2_nipals_nir_wide"]
    Xn, Yn = to_mat(s5["x"]), to_mat(s5["y"])
    sk5 = PLSRegression(n_components=4, scale=True, max_iter=500, tol=1e-24).fit(Xn, Yn)
    y_pred_sk5 = np.asarray(sk5.predict(Xn), dtype=np.float64).reshape(Yn.shape)
    e5 = float(np.max(np.abs(to_mat(s5["y_pred"]) - y_pred_sk5)))
    assert e5 < 1e-12, f"Wide NIR PLS2 prediction diff vs sklearn: {e5}"
    max_err = max(max_err, e5)
    print(f"  [PASS] Wide NIR PLS2 (p=40>n=28) vs sklearn:             max_pred_err = {e5:.3e}")

    # 4. Multi-analyte 3-response NIR PLS2 (m=3) vs sklearn PLSRegression(n_components=4)
    s14 = suite["nir_3y_and_unit_twin_mabs_ugl"]
    X3, Y3 = to_mat(s14["x_3y"]), to_mat(s14["y_3y"])
    sk14 = PLSRegression(n_components=4, scale=True, max_iter=500, tol=1e-24).fit(X3, Y3)
    y_pred_m14 = X3 @ to_mat(s14["nipals_3y_coef"]) + (
        Y3.mean(axis=0) - X3.mean(axis=0) @ to_mat(s14["nipals_3y_coef"])
    )
    y_pred_sk14 = np.asarray(sk14.predict(X3), dtype=np.float64).reshape(Y3.shape)
    e14 = float(np.max(np.abs(y_pred_m14 - y_pred_sk14)))
    assert e14 < 1e-12, f"3-response NIR PLS2 prediction diff vs sklearn: {e14}"
    max_err = max(max_err, e14)
    print(f"  [PASS] 3-Response NIR PLS2 (m=3) vs sklearn:             max_pred_err = {e14:.3e}")

    # 5. FastICA Parallel LogCosh vs sklearn FastICA(whiten='unit-variance')
    # Align initial W to sklearn's SVD eigenvector sign convention (D = diag(+-1))
    # so both fixed-point solvers start from the identical initial unmixing operator.
    s9 = suite["fastica_parallel_logcosh"]
    X_ica = to_mat(s9["x"])
    W_init = to_mat(s9["w_init"])
    U_moon = to_mat(s9["unmixing"])
    W_orth_moon = to_mat(s9["w_orth"])
    Xc = X_ica - X_ica.mean(axis=0)
    u_sk, d_sk, _ = np.linalg.svd(Xc.T, full_matrices=False)
    u_sk *= np.sign(u_sk[0])
    K_sk = np.sqrt(X_ica.shape[0]) * (u_sk / d_sk).T[:3]
    K_moon = np.linalg.solve(W_orth_moon, U_moon)
    D_sign = np.diag(np.sign(np.diag(K_moon @ np.linalg.pinv(K_sk))))
    sk_ica = FastICA(
        n_components=3,
        algorithm="parallel",
        whiten="unit-variance",
        fun="logcosh",
        max_iter=400,
        tol=1e-10,
        w_init=W_init @ D_sign,
    ).fit(X_ica)
    assert sk_ica.n_iter_ == s9["n_iter"], (
        f"FastICA iteration mismatch: moon={s9['n_iter']} vs sklearn={sk_ica.n_iter_}"
    )
    e9 = match_rows_max_err(U_moon, sk_ica.components_)
    assert e9 < 1e-12, f"FastICA unmixing diff vs sklearn: {e9}"
    max_err = max(max_err, e9)
    print(f"  [PASS] FastICA Parallel LogCosh vs sklearn.FastICA:      max_unmix_err = {e9:.3e}")

    # 6. PLS-DA confusion matrix, macro-F1, and exact binary ROC-AUC vs sklearn.metrics
    s13 = suite["pls_da_cultivars_and_binary"]
    for prefix, is_bin in (("cultivar", False), ("binary", True)):
        labels = s13[f"{prefix}_labels"]
        classes = sorted(set(labels))
        scores = to_mat(s13[f"{prefix}_scores"])
        pred_lbls = [classes[int(i)] for i in np.argmax(scores, axis=1)]
        ev = s13[f"{prefix}_eval"]
        cm_sk = confusion_matrix(labels, pred_lbls, labels=classes).tolist()
        assert ev["confusion_matrix"] == cm_sk, f"{prefix} confusion matrix mismatch"
        f1_sk = float(f1_score(labels, pred_lbls, labels=classes, average="macro"))
        e_f1 = abs(ev["macro_f1"] - f1_sk)
        assert e_f1 < 1e-12, f"{prefix} macro-F1 mismatch: {e_f1}"
        max_err = max(max_err, e_f1)
        if is_bin:
            y_true_bin = np.array([1 if lbl == classes[1] else 0 for lbl in labels])
            auc_sk = float(roc_auc_score(y_true_bin, scores[:, 1] - scores[:, 0]))
            e_auc = abs(ev["binary_roc_auc"] - auc_sk)
            assert e_auc < 1e-12, f"binary ROC-AUC mismatch vs sklearn: {e_auc}"
            max_err = max(max_err, e_auc)
    print("  [PASS] PLS-DA confusion matrix, macro-F1 & ROC-AUC vs sklearn.metrics")

    print(f"\nPASS Cross-verified directly against upstream scikit-learn (max_err={max_err:.3e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
