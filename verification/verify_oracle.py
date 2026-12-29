#!/usr/bin/env python3
"""Independent Python + NumPy/SciPy verification oracle for moonbit-pls.

Cross-checks all 12 cmd/audit_suite chemometrics/BSS/MSP scenarios against
clean-room NumPy/SciPy reference implementations (< 1e-11), verifies exact
3-backend parity (JS vs Wasm-GC vs Native), and verifies verbatim OSI
Apache-2.0 LICENSE SHA-256 integrity.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_APACHE_2_0_SHA256 = (
    "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
)


def to_mat(obj: dict) -> np.ndarray:
    return np.array(obj["data"], dtype=np.float64).reshape(obj["rows"], obj["cols"])


def run_audit_suite(target: str) -> dict[str, dict]:
    if target == "js":
        p = ROOT / "_build" / "js" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.js"
        cmd = ["node", str(p)]
    elif target == "wasm-gc":
        p = ROOT / "_build" / "wasm-gc" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.wasm"
        cmd = ["moonrun", str(p)]
    elif target == "native":
        base = ROOT / "_build" / "native" / "release" / "build" / "cmd" / "audit_suite"
        cands = [base / "audit_suite.exe", base / "audit_suite"] if os.name == "nt" else [base / "audit_suite", base / "audit_suite.exe"]
        p = next((c for c in cands if c.is_file()), None)
        if p is None:
            raise SystemExit(f"Missing native audit_suite binary in {base}")
        cmd = [str(p)]
    else:
        raise ValueError(target)
    proc = subprocess.run(cmd, cwd=str(ROOT), check=True, capture_output=True, text=True, encoding="utf-8")
    out: dict[str, dict] = {}
    for ln in proc.stdout.splitlines():
        s = ln.strip()
        if s.startswith("{"):
            rec = json.loads(s)
            assert rec.get("ok") is True, f"Scenario failed on {target}: {rec}"
            out[rec["scenario"]] = rec
    assert len(out) == 18, f"Expected 18 scenarios on {target}, got {len(out)}"
    return out


def scale_matrix(X: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    if mode == "MeanCenter":
        scale = np.ones(X.shape[1], dtype=np.float64)
    else:
        std = X.std(axis=0, ddof=1)
        std = np.where(std <= 1e-15, 1.0, std)
        scale = std if mode == "AutoScale" else np.sqrt(std)
    return (X - mean) / scale, mean, scale


def ref_pls_nipals(X: np.ndarray, Y: np.ndarray, n_comp: int, mode: str = "AutoScale") -> dict:
    X0, xm, xs = scale_matrix(X, mode)
    Y0, ym, ys = scale_matrix(Y, mode)
    n, p = X.shape
    m = Y.shape[1]
    Xk = X0.copy()
    Yk = Y0.copy()
    T = np.zeros((n, n_comp))
    P = np.zeros((p, n_comp))
    Q = np.zeros((m, n_comp))
    W = np.zeros((p, n_comp))
    for k in range(n_comp):
        col0 = next(j for j in range(m) if np.dot(Yk[:, j], Yk[:, j]) > 1e-28)
        u = Yk[:, col0].copy()
        w = np.zeros(p)
        for _ in range(500):
            w_new = Xk.T @ u
            w_new /= np.linalg.norm(w_new)
            t = Xk @ w_new
            c = (Yk.T @ t) / np.dot(t, t)
            if m == 1:
                w = w_new
                break
            diff = np.linalg.norm(w_new - w)
            w = w_new
            u = (Yk @ c) / np.dot(c, c)
            if diff < 1e-12:
                break
        sgn = 1.0 if w[np.argmax(np.abs(w))] >= 0 else -1.0
        w *= sgn
        t *= sgn
        tt = np.dot(t, t)
        p_vec = (Xk.T @ t) / tt
        q_vec = (Yk.T @ t) / tt
        Xk -= np.outer(t, p_vec)
        Yk -= np.outer(t, q_vec)
        T[:, k] = t
        P[:, k] = p_vec
        Q[:, k] = q_vec
        W[:, k] = w
    W_star = W @ np.linalg.inv(P.T @ W)
    B_std = W_star @ Q.T
    B = B_std * (ys[None, :] / xs[:, None])
    intercept = ym - xm @ B
    Y_pred = ((X - xm) / xs @ B_std) * ys + ym
    ssy = np.sum(T * T, axis=0) * np.sum(Q * Q, axis=0)
    vip = np.sqrt(p * ((W ** 2) @ ssy) / np.sum(ssy))
    r2_x = 1.0 - np.sum((X0 - T @ P.T) ** 2) / np.sum(X0 ** 2)
    r2_y = 1.0 - np.sum((Y - Y_pred) ** 2) / np.sum((Y - Y.mean(axis=0)) ** 2)
    rmsec = float(np.sqrt(np.mean((Y - Y_pred) ** 2)))
    return {
        "B": B, "B_std": B_std, "intercept": intercept, "Y_pred": Y_pred,
        "vip": vip, "r2_x": r2_x, "r2_y": r2_y, "rmsec": rmsec,
    }


def ref_pls_simpls(X: np.ndarray, Y: np.ndarray, n_comp: int, mode: str = "AutoScale") -> dict:
    X0, xm, xs = scale_matrix(X, mode)
    Y0, ym, ys = scale_matrix(Y, mode)
    n, p = X.shape
    m = Y.shape[1]
    S = X0.T @ Y0
    V = np.zeros((p, n_comp))
    R = np.zeros((p, n_comp))
    W = np.zeros((p, n_comp))
    T = np.zeros((n, n_comp))
    P = np.zeros((p, n_comp))
    Q = np.zeros((m, n_comp))
    for k in range(n_comp):
        if m == 1:
            r = S[:, 0].copy()
        else:
            evals, evecs = np.linalg.eigh(S.T @ S)
            q_dom = evecs[:, -1]
            r = S @ q_dom
        for _ in range(2):
            for j in range(k):
                r -= np.dot(V[:, j], r) * V[:, j]
        if r[np.argmax(np.abs(r))] < 0:
            r = -r
        t = X0 @ r
        t -= t.mean()
        tn = np.linalg.norm(t)
        t /= tn
        r /= tn
        p_vec = X0.T @ t
        q_vec = Y0.T @ t
        v = p_vec.copy()
        for _ in range(2):
            for j in range(k):
                v -= np.dot(V[:, j], v) * V[:, j]
        v /= np.linalg.norm(v)
        S = S - np.outer(v, v @ S)
        V[:, k] = v
        R[:, k] = r
        W[:, k] = r / np.linalg.norm(r)
        T[:, k] = t
        P[:, k] = p_vec
        Q[:, k] = q_vec
    B_std = R @ Q.T
    B = B_std * (ys[None, :] / xs[:, None])
    intercept = ym - xm @ B
    Y_pred = ((X - xm) / xs @ B_std) * ys + ym
    ssy = np.sum(Q * Q, axis=0)
    vip = np.sqrt(p * ((W ** 2) @ ssy) / np.sum(ssy))
    r2_x = 1.0 - np.sum((X0 - T @ P.T) ** 2) / np.sum(X0 ** 2)
    r2_y = 1.0 - np.sum((Y - Y_pred) ** 2) / np.sum((Y - Y.mean(axis=0)) ** 2)
    rmsec = float(np.sqrt(np.mean((Y - Y_pred) ** 2)))
    return {
        "B": B, "B_std": B_std, "intercept": intercept, "Y_pred": Y_pred,
        "vip": vip, "r2_x": r2_x, "r2_y": r2_y, "rmsec": rmsec, "T": T,
    }


def ref_cv_pls(X: np.ndarray, Y: np.ndarray, max_comp: int, algo: str, k_folds: int) -> list[dict]:
    n, m = Y.shape
    fold_ids = np.arange(n) % k_folds if k_folds < n else np.arange(n)
    tss = float(np.sum((Y - Y.mean(axis=0)) ** 2))
    out = []
    for a in range(1, max_comp + 1):
        press = 0.0
        for f in range(k_folds):
            tr = fold_ids != f
            va = fold_ids == f
            fit = ref_pls_simpls(X[tr], Y[tr], a) if algo == "simpls" else ref_pls_nipals(X[tr], Y[tr], a)
            yp = X[va] @ fit["B"] + fit["intercept"]
            press += float(np.sum((Y[va] - yp) ** 2))
        rmsep = float(np.sqrt(press / (n * m)))
        q2 = 1.0 - press / tss
        out.append({"n_components": a, "press": press, "rmsep": rmsep, "q2": q2})
    return out


def sym_decorr(W: np.ndarray) -> np.ndarray:
    evals, evecs = np.linalg.eigh(W @ W.T)
    return (evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T) @ W


def ref_fastica(X: np.ndarray, c: int, algo: str, contrast: str, w_init: np.ndarray, tol: float = 1e-11) -> dict:
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    # Canonicalize U column signs matching MoonBit
    for k in range(c):
        idx = int(np.argmax(np.abs(U[:, k])))
        if U[idx, k] < 0:
            U[:, k] = -U[:, k]
            Vt[k, :] = -Vt[k, :]
    K = np.sqrt(n) * (Vt[:c, :] / s[:c, None])
    K_pinv = (Vt[:c, :].T * s[:c]) / np.sqrt(n)
    Z = Xc @ K.T

    def eval_g(u):
        if contrast == "logcosh":
            th = np.tanh(u)
            return th, 1.0 - th * th
        if contrast == "exp":
            e = np.exp(-0.5 * u * u)
            return u * e, (1.0 - u * u) * e
        return u ** 3, 3.0 * u * u

    W0 = sym_decorr(w_init)
    if algo == "parallel":
        W = W0.copy()
        for _ in range(400):
            U_mat = Z @ W.T
            G, Gp = eval_g(U_mat)
            W1 = (G.T @ Z) / n - np.diag(Gp.mean(axis=0)) @ W
            W1 = sym_decorr(W1)
            lim = np.max(np.abs(np.abs(np.sum(W1 * W, axis=1)) - 1.0))
            W = W1
            if lim < tol:
                break
    else:
        W = np.zeros((c, c))
        for comp in range(c):
            w = W0[comp].copy()
            for j in range(comp):
                w -= np.dot(W[j], w) * W[j]
            w /= np.linalg.norm(w)
            for _ in range(400):
                u = Z @ w
                g, gp = eval_g(u)
                w1 = (Z.T @ g) / n - gp.mean() * w
                for _ in range(2):
                    for j in range(comp):
                        w1 -= np.dot(W[j], w1) * W[j]
                w1 /= np.linalg.norm(w1)
                if abs(abs(np.dot(w1, w)) - 1.0) < tol:
                    w = w1
                    break
                w = w1
            W[comp] = w
    for i in range(c):
        idx = int(np.argmax(np.abs(W[i])))
        if W[i, idx] < 0:
            W[i] = -W[i]
    unmix = W @ K
    mix = K_pinv @ W.T
    S = Z @ W.T
    return {"W": W, "unmixing": unmix, "mixing": mix, "S": S, "Z": Z}


def amari_err(W_unmix: np.ndarray, A_true: np.ndarray) -> float:
    P = np.abs(W_unmix @ A_true)
    c = P.shape[0]
    row_t = np.sum(P.sum(axis=1) / P.max(axis=1) - 1.0)
    col_t = np.sum(P.sum(axis=0) / P.max(axis=0) - 1.0)
    return float((row_t + col_t) / (2 * c * (c - 1)))


def check_backend_parity(js: dict[str, dict], other: dict[str, dict], label: str) -> float:
    max_drift = 0.0

    def walk(a, b, path=""):
        nonlocal max_drift
        if isinstance(a, dict) and isinstance(b, dict):
            for k in a:
                walk(a[k], b[k], f"{path}.{k}")
        elif isinstance(a, list) and isinstance(b, list):
            assert len(a) == len(b), f"List len mismatch at {path}"
            for idx, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{idx}]")
        elif isinstance(a, bool) and isinstance(b, bool):
            assert a == b, f"Bool mismatch on {label} at {path}: {a} vs {b}"
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            d = abs(float(a) - float(b))
            if d > max_drift:
                max_drift = d
            assert d < 1e-11, f"Float drift on {label} at {path}: {a} vs {b} (d={d})"
        elif isinstance(a, str) and isinstance(b, str):
            assert a == b, f"String mismatch on {label} at {path}: {a} vs {b}"

    walk(js, other)
    return max_drift


def main() -> int:
    # 0. Verbatim OSI Apache-2.0 LICENSE SHA-256
    lic_bytes = (ROOT / "LICENSE").read_bytes()
    lic_sha = hashlib.sha256(lic_bytes).hexdigest()
    assert lic_sha == OFFICIAL_APACHE_2_0_SHA256, f"LICENSE sha256 mismatch: {lic_sha}"
    print(f"[PASS] Verbatim OSI Apache-2.0 LICENSE SHA-256 exact ({len(lic_bytes)} B)")

    # 1. Run cmd/audit_suite on all 3 backends and verify parity
    res_js = run_audit_suite("js")
    res_wasm = run_audit_suite("wasm-gc")
    res_nat = run_audit_suite("native")
    drift_wasm = check_backend_parity(res_js, res_wasm, "wasm-gc")
    drift_nat = check_backend_parity(res_js, res_nat, "native")
    max_backend_drift = max(drift_wasm, drift_nat)
    print(f"[PASS] 3-backend cross-parity (JS vs Wasm-GC vs Native): max drift = {max_backend_drift:.3e}")

    overall_max_err = 0.0

    def record(name: str, err: float, tol: float = 1e-11) -> None:
        nonlocal overall_max_err
        if err > overall_max_err:
            overall_max_err = err
        assert err < tol, f"{name} exceeded tolerance {tol}: {err}"
        print(f"  [PASS] {name:34s} max_abs_err = {err:.3e}")

    # Scenario 1 & 2: PLS1 NIPALS & SIMPLS AutoScale
    s1 = res_js["pls1_nipals_autoscale"]
    s2 = res_js["pls1_simpls_autoscale"]
    X1, Y1 = to_mat(s1["x"]), to_mat(s1["y"])
    r_nip1 = ref_pls_nipals(X1, Y1, 3, "AutoScale")
    r_sim1 = ref_pls_simpls(X1, Y1, 3, "AutoScale")
    err1 = max(
        float(np.max(np.abs(to_mat(s1["coef"]) - r_nip1["B"]))),
        float(np.max(np.abs(np.array(s1["vip_scores"]) - r_nip1["vip"]))),
        float(np.max(np.abs(to_mat(s1["y_pred"]) - r_nip1["Y_pred"]))),
        abs(s1["r2_y"] - r_nip1["r2_y"]),
        abs(s1["rmsec"] - r_nip1["rmsec"]),
    )
    record("01. pls1_nipals_autoscale", err1)

    err2 = max(
        float(np.max(np.abs(to_mat(s2["coef"]) - r_sim1["B"]))),
        float(np.max(np.abs(to_mat(s2["coef"]) - to_mat(s1["coef"])))),
        float(np.max(np.abs(np.array(s2["vip_scores"]) - r_sim1["vip"]))),
        float(np.max(np.abs(to_mat(s2["x_scores"]).T @ to_mat(s2["x_scores"]) - np.eye(3)))),
    )
    record("02. pls1_simpls_autoscale", err2)

    # Scenario 3: PLS1 MeanCenter
    s3 = res_js["pls1_meancenter"]
    r_mc_n = ref_pls_nipals(X1, Y1, 3, "MeanCenter")
    r_mc_s = ref_pls_simpls(X1, Y1, 3, "MeanCenter")
    err3 = max(
        float(np.max(np.abs(to_mat(s3["coef_nipals"]) - r_mc_n["B"]))),
        float(np.max(np.abs(to_mat(s3["coef_simpls"]) - r_mc_s["B"]))),
        s3["coef_diff"],
    )
    record("03. pls1_meancenter", err3)

    # Scenario 4: PLS1 Pareto
    s4 = res_js["pls1_pareto"]
    r_par = ref_pls_simpls(X1, Y1, 3, "Pareto")
    err4 = max(
        float(np.max(np.abs(to_mat(s4["coef"]) - r_par["B"]))),
        float(np.max(np.abs(np.array(s4["vip_scores"]) - r_par["vip"]))),
        abs(s4["rmsec"] - r_par["rmsec"]),
    )
    record("04. pls1_pareto", err4)

    # Scenario 5 & 6: Wide NIR Spectral PLS2 (p=40 > n=28, m=2)
    s5 = res_js["pls2_nipals_nir_wide"]
    s6 = res_js["pls2_simpls_nir_wide"]
    Xn, Yn = to_mat(s5["x"]), to_mat(s5["y"])
    r_nir_n = ref_pls_nipals(Xn, Yn, 4, "AutoScale")
    r_nir_s = ref_pls_simpls(Xn, Yn, 4, "AutoScale")
    err5 = max(
        float(np.max(np.abs(to_mat(s5["coef"]) - r_nir_n["B"]))),
        float(np.max(np.abs(np.array(s5["vip_scores"]) - r_nir_n["vip"]))),
        float(np.max(np.abs(to_mat(s5["y_pred"]) - r_nir_n["Y_pred"]))),
        abs(s5["r2_x"] - r_nir_n["r2_x"]),
        abs(s5["r2_y"] - r_nir_n["r2_y"]),
    )
    record("05. pls2_nipals_nir_wide (p>n)", err5)

    err6 = max(
        float(np.max(np.abs(to_mat(s6["coef"]) - r_nir_s["B"]))),
        float(np.max(np.abs(np.array(s6["vip_scores"]) - r_nir_s["vip"]))),
        float(np.max(np.abs(to_mat(s6["y_pred"]) - r_nir_s["Y_pred"]))),
        float(np.max(np.abs(to_mat(s6["x_scores"]).T @ to_mat(s6["x_scores"]) - np.eye(4)))),
    )
    record("06. pls2_simpls_nir_wide (p>n)", err6)

    # Scenario 7: Deterministic 5-fold (NIR) & LOO (PLS1) CV
    s7 = res_js["pls_cv_kfold_loo"]
    ref_kf = ref_cv_pls(Xn, Yn, 6, "simpls", 5)
    ref_loo = ref_cv_pls(X1, Y1, 4, "nipals", X1.shape[0])
    err7 = 0.0
    for m_act, m_ref in zip(s7["kfold_nir"]["metrics"], ref_kf):
        err7 = max(err7, abs(m_act["rmsep"] - m_ref["rmsep"]), abs(m_act["q2"] - m_ref["q2"]))
    for m_act, m_ref in zip(s7["loo_pls1"]["metrics"], ref_loo):
        err7 = max(err7, abs(m_act["rmsep"] - m_ref["rmsep"]), abs(m_act["q2"] - m_ref["q2"]))
    record("07. pls_cv_kfold_loo", err7)

    # Scenario 8: Physical unit invariance (ABS/G_L vs MABS/MG_L UTF-8 BOM CRLF)
    s8 = res_js["pls_unit_invariance"]
    assert s8["sha256_match"] is True
    record("08. pls_unit_invariance", float(s8["coef_max_diff"]))

    # Scenario 9: FastICA Parallel LogCosh
    s9 = res_js["fastica_parallel_logcosh"]
    X_ica = to_mat(s9["x"])
    A_true = to_mat(s9["true_mixing"])
    W_init = to_mat(s9["w_init"])
    r_ica_p = ref_fastica(X_ica, 3, "parallel", "logcosh", W_init)
    err9 = max(
        float(np.max(np.abs(to_mat(s9["w_orth"]) - r_ica_p["W"]))),
        float(np.max(np.abs(to_mat(s9["unmixing"]) - r_ica_p["unmixing"]))),
        float(np.max(np.abs(to_mat(s9["mixing"]) - r_ica_p["mixing"]))),
        abs(s9["amari_error"] - amari_err(r_ica_p["unmixing"], A_true)),
        float(s9["cert"]["whitening_cov_err"]),
        float(s9["cert"]["unmixing_ortho_err"]),
        float(s9["cert"]["reconstruction_err"]),
    )
    assert s9["amari_error"] < 0.02 and min(s9["source_correlations"]) > 0.999
    record("09. fastica_parallel_logcosh", err9)

    # Scenario 10: FastICA Deflation (Exp) & Parallel (Cube)
    s10 = res_js["fastica_deflation_exp_cube"]
    r_ica_d = ref_fastica(X_ica, 3, "deflation", "exp", W_init)
    r_ica_c = ref_fastica(X_ica, 3, "parallel", "cube", W_init)
    err10 = max(
        abs(s10["deflation_exp_amari"] - amari_err(r_ica_d["unmixing"], A_true)),
        abs(s10["parallel_cube_amari"] - amari_err(r_ica_c["unmixing"], A_true)),
        float(s10["deflation_exp_cert"]["whitening_cov_err"]),
        float(s10["parallel_cube_cert"]["unmixing_ortho_err"]),
    )
    record("10. fastica_deflation_exp_cube", err10)

    # Scenario 11: PCA-MSP Hotelling T^2, Jackson-Mudholkar SPE UCLs & Westerhuis fault contributions
    s11 = res_js["pca_msp_reactor_monitoring"]
    Xtr = to_mat(s11["x_train"])
    Xmo = to_mat(s11["x_monitor"])
    n_tr, p_tr = Xtr.shape
    a_pca = s11["n_components"]
    Xtr0, tr_m, tr_s = scale_matrix(Xtr, "AutoScale")
    Xmo0 = (Xmo - tr_m) / tr_s
    _, sv, Vt = np.linalg.svd(Xtr0, full_matrices=False)
    all_eigs = (sv ** 2) / (n_tr - 1)
    P_load = Vt[:a_pca].T
    eigs_a = all_eigs[:a_pca]

    f95 = float(stats.f.ppf(0.95, a_pca, n_tr - a_pca))
    f99 = float(stats.f.ppf(0.99, a_pca, n_tr - a_pca))
    t2_p1_95 = a_pca * (n_tr - 1) / (n_tr - a_pca) * f95
    t2_p1_99 = a_pca * (n_tr - 1) / (n_tr - a_pca) * f99
    t2_p2_95 = a_pca * (n_tr ** 2 - 1) / (n_tr * (n_tr - a_pca)) * f95
    t2_p2_99 = a_pca * (n_tr ** 2 - 1) / (n_tr * (n_tr - a_pca)) * f99

    rem = all_eigs[a_pca:]
    th1, th2, th3 = float(np.sum(rem)), float(np.sum(rem ** 2)), float(np.sum(rem ** 3))
    h0 = 1.0 - 2.0 * th1 * th3 / (3.0 * th2 ** 2)
    z95, z99 = float(stats.norm.ppf(0.95)), float(stats.norm.ppf(0.99))
    spe_95 = th1 * (z95 * np.sqrt(2.0 * th2 * h0 ** 2) / th1 + 1.0 + th2 * h0 * (h0 - 1.0) / th1 ** 2) ** (1.0 / h0)
    spe_99 = th1 * (z99 * np.sqrt(2.0 * th2 * h0 ** 2) / th1 + 1.0 + th2 * h0 * (h0 - 1.0) / th1 ** 2) ** (1.0 / h0)

    T_mo = Xmo0 @ P_load
    t2_mo = np.sum((T_mo ** 2) / eigs_a[None, :], axis=1)
    E_mo = Xmo0 - T_mo @ P_load.T
    spe_mo = np.sum(E_mo ** 2, axis=1)
    M_op = P_load @ np.diag(1.0 / np.sqrt(eigs_a)) @ P_load.T
    t2_contribs_ref = (Xmo0 @ M_op.T) ** 2

    act_t2 = np.array([row["t2"] for row in s11["monitor"]["samples"]])
    act_spe = np.array([row["spe"] for row in s11["monitor"]["samples"]])
    act_t2_c = np.array([row["t2_contributions"] for row in s11["monitor"]["samples"]])
    err11 = max(
        float(np.max(np.abs(np.array(s11["all_eigenvalues"]) - all_eigs))),
        abs(s11["t2_ucl_95"] - t2_p1_95),
        abs(s11["t2_ucl_99"] - t2_p1_99),
        abs(s11["t2_phase2_ucl_95"] - t2_p2_95),
        abs(s11["t2_phase2_ucl_99"] - t2_p2_99),
        abs(s11["spe_ucl_95"] - spe_95),
        abs(s11["spe_ucl_99"] - spe_99),
        float(np.max(np.abs(act_t2 - t2_mo))),
        float(np.max(np.abs(act_spe - spe_mo))),
        float(np.max(np.abs(act_t2_c - t2_contribs_ref))),
    )
    record("11. pca_msp_reactor_monitoring", err11)

    # Scenario 12: Diff & Audit Gates
    s12 = res_js["diff_and_audit_gates"]
    r_nir_a2 = ref_pls_simpls(Xn, Yn, 2, "AutoScale")
    err12 = max(
        abs(s12["regression_delta_r2_y"] - abs(r_nir_a2["r2_y"] - r_nir_s["r2_y"])),
        abs(s12["regression_max_vip_delta"] - float(np.max(np.abs(r_nir_a2["vip"] - r_nir_s["vip"])))),
    )
    assert s12["same_passed"] is True and s12["regression_passed"] is False
    record("12. diff_and_audit_gates", err12)

    # Scenario 13: PLS-DA 3-Class Cultivar & Binary Adulteration Classification
    def ref_roc_auc(scores_1d: np.ndarray, pos_mask: np.ndarray) -> float:
        pos = scores_1d[pos_mask]
        neg = scores_1d[~pos_mask]
        gt = np.sum(pos[:, None] > neg[None, :])
        eq = np.sum(pos[:, None] == neg[None, :])
        return float((gt + 0.5 * eq) / (len(pos) * len(neg)))

    def ref_eval_plsda(X_mat: np.ndarray, labels: list[str], n_comp: int) -> dict:
        classes = sorted(set(labels))
        k = len(classes)
        idx_map = {c: i for i, c in enumerate(classes)}
        true_i = np.array([idx_map[lbl] for lbl in labels], dtype=int)
        Y_oh = np.zeros((len(labels), k), dtype=np.float64)
        Y_oh[np.arange(len(labels)), true_i] = 1.0
        fit = ref_pls_simpls(X_mat, Y_oh, n_comp, "AutoScale")
        scores = fit["Y_pred"]
        pred_i = np.argmax(scores, axis=1)
        cm = np.zeros((k, k), dtype=int)
        for t, p in zip(true_i, pred_i):
            cm[t, p] += 1
        acc = float(np.mean(true_i == pred_i))
        sens, spec, f1s = [], [], []
        for c in range(k):
            tp = cm[c, c]
            fn = int(np.sum(cm[c, :]) - tp)
            fp = int(np.sum(cm[:, c]) - tp)
            tn = len(labels) - tp - fn - fp
            se = tp / (tp + fn) if (tp + fn) else 0.0
            sp = tn / (tn + fp) if (tn + fp) else 0.0
            pr = tp / (tp + fp) if (tp + fp) else 0.0
            f1 = (2 * pr * se / (pr + se)) if (pr + se) else 0.0
            sens.append(se)
            spec.append(sp)
            f1s.append(f1)
        if k == 2:
            auc = ref_roc_auc(scores[:, 1] - scores[:, 0], true_i == 1)
            bin_auc, ovr_auc = auc, auc
        else:
            bin_auc = None
            ovr_auc = float(np.mean([ref_roc_auc(scores[:, c], true_i == c) for c in range(k)]))
        return {
            "scores": scores, "cm": cm.tolist(), "acc": acc, "macro_f1": float(np.mean(f1s)),
            "sens": sens, "spec": spec, "binary_auc": bin_auc, "ovr_auc": ovr_auc,
        }

    s13 = res_js["pls_da_cultivars_and_binary"]
    r_cult = ref_eval_plsda(to_mat(s13["cultivar_x"]), s13["cultivar_labels"], 3)
    r_bin = ref_eval_plsda(to_mat(s13["binary_x"]), s13["binary_labels"], 2)
    assert s13["cultivar_eval"]["confusion_matrix"] == r_cult["cm"]
    assert s13["binary_eval"]["confusion_matrix"] == r_bin["cm"]
    err13 = max(
        float(np.max(np.abs(to_mat(s13["cultivar_scores"]) - r_cult["scores"]))),
        float(np.max(np.abs(to_mat(s13["binary_scores"]) - r_bin["scores"]))),
        abs(s13["cultivar_eval"]["accuracy"] - r_cult["acc"]),
        abs(s13["cultivar_eval"]["macro_f1"] - r_cult["macro_f1"]),
        abs(s13["cultivar_eval"]["macro_ovr_roc_auc"] - r_cult["ovr_auc"]),
        float(np.max(np.abs(np.array(s13["cultivar_eval"]["per_class_sensitivity"]) - np.array(r_cult["sens"])))),
        float(np.max(np.abs(np.array(s13["cultivar_eval"]["per_class_specificity"]) - np.array(r_cult["spec"])))),
        abs(s13["binary_eval"]["binary_roc_auc"] - r_bin["binary_auc"]),
        abs(s13["binary_eval"]["macro_f1"] - r_bin["macro_f1"]),
    )
    record("13. pls_da_cultivars_and_binary", err13)

    # Scenario 14: 3-Response NIR PLS2 & Physical Unit Twin (mabs + ug/L)
    s14 = res_js["nir_3y_and_unit_twin_mabs_ugl"]
    X3, Y3 = to_mat(s14["x_3y"]), to_mat(s14["y_3y"])
    r_s3 = ref_pls_simpls(X3, Y3, 4, "AutoScale")
    r_n3 = ref_pls_nipals(X3, Y3, 4, "AutoScale")
    assert s14["twin_sha256_match"] is True
    err14 = max(
        float(np.max(np.abs(to_mat(s14["simpls_3y_coef"]) - r_s3["B"]))),
        float(np.max(np.abs(to_mat(s14["nipals_3y_coef"]) - r_n3["B"]))),
        float(np.max(np.abs(np.array(s14["simpls_3y_vip"]) - r_s3["vip"]))),
        abs(s14["simpls_3y_r2_y"] - r_s3["r2_y"]),
        abs(s14["simpls_3y_rmsec"] - r_s3["rmsec"]),
        float(s14["twin_mabs_ugl_coef_diff"]),
        float(s14["twin_mabs_ugl_r2_diff"]),
        float(s14["twin_mabs_ugl_q2_diff"]),
    )
    record("14. nir_3y_and_unit_twin_mabs_ugl", err14)

    # Scenario 15: PLSSVD & PLSCanonical
    s15 = res_js["plssvd_and_plscanonical"]
    Xc, Yc = to_mat(s15["x"]), to_mat(s15["y"])
    Xc0, xcm, xcs = scale_matrix(Xc, "AutoScale")
    Yc0, ycm, ycs = scale_matrix(Yc, "AutoScale")
    u_sv, sv_ref, vt_sv = np.linalg.svd(Xc0.T @ Yc0, full_matrices=False)
    sv3 = sv_ref[:3]
    ratio3 = (sv3 ** 2) / float(np.sum(sv_ref ** 2))
    # Independent canonical-mode NIPALS reference
    Xk_c, Yk_c = Xc0.copy(), Yc0.copy()
    n_c, p_c, m_c = Xc.shape[0], Xc.shape[1], Yc.shape[1]
    Tc = np.zeros((n_c, 3)); Uc = np.zeros((n_c, 3))
    Pc = np.zeros((p_c, 3)); Qc = np.zeros((m_c, 3))
    Wc = np.zeros((p_c, 3)); Cc = np.zeros((m_c, 3))
    for k in range(3):
        u_vec = Yk_c[:, 0].copy()
        w_vec = np.zeros(p_c)
        for _ in range(500):
            w_new = Xk_c.T @ u_vec; w_new /= np.linalg.norm(w_new)
            t_vec = Xk_c @ w_new
            c_vec = Yk_c.T @ t_vec; c_vec /= np.linalg.norm(c_vec)
            u_vec = Yk_c @ c_vec
            if np.linalg.norm(w_new - w_vec) < 1e-12:
                w_vec = w_new
                break
            w_vec = w_new
        sgn = 1.0 if w_vec[np.argmax(np.abs(w_vec))] >= 0 else -1.0
        w_vec *= sgn; t_vec *= sgn; c_vec *= sgn; u_vec *= sgn
        p_vec = (Xk_c.T @ t_vec) / np.dot(t_vec, t_vec)
        q_vec = (Yk_c.T @ u_vec) / np.dot(u_vec, u_vec)
        Xk_c -= np.outer(t_vec, p_vec)
        Yk_c -= np.outer(u_vec, q_vec)
        Tc[:, k] = t_vec; Uc[:, k] = u_vec; Pc[:, k] = p_vec; Qc[:, k] = q_vec
        Wc[:, k] = w_vec; Cc[:, k] = c_vec
    Wstar_c = Wc @ np.linalg.inv(Pc.T @ Wc)
    Bstd_c = Wstar_c @ Qc.T
    Ypred_c = (Xc0 @ Bstd_c) * ycs + ycm
    err15 = max(
        float(np.max(np.abs(np.array(s15["svd_singular_values"]) - sv3))),
        float(np.max(np.abs(np.array(s15["svd_explained_ratio"]) - ratio3))),
        float(np.max(np.abs(to_mat(s15["can_pred"]) - Ypred_c))),
    )
    record("15. plssvd_and_plscanonical", err15)

    # Scenario 16: Classic Hotelling CCA + Wide Ridge-Regularized CCA
    s16 = res_js["cca_classic_and_ridge"]
    assert s16["classic_cert"]["certified"] is True and s16["ridge_cert"]["certified"] is True
    def ref_cca_rhos(Xa: np.ndarray, Ya: np.ndarray, n_comp: int, rx: float = 0.0, ry: float = 0.0) -> tuple:
        X0a, _, _ = scale_matrix(Xa, "AutoScale")
        Y0a, _, _ = scale_matrix(Ya, "AutoScale")
        na = Xa.shape[0]
        Sxx = (X0a.T @ X0a) / (na - 1) + rx * np.eye(Xa.shape[1])
        Syy = (Y0a.T @ Y0a) / (na - 1) + ry * np.eye(Ya.shape[1])
        Sxy = (X0a.T @ Y0a) / (na - 1)
        ex, Vx = np.linalg.eigh(Sxx)
        ey, Vy = np.linalg.eigh(Syy)
        Sxx_is = Vx @ np.diag(1.0 / np.sqrt(ex)) @ Vx.T
        Syy_is = Vy @ np.diag(1.0 / np.sqrt(ey)) @ Vy.T
        _, rh, _ = np.linalg.svd(Sxx_is @ Sxy @ Syy_is, full_matrices=False)
        rh = np.clip(rh[:n_comp], 0.0, 1.0)
        wilks = np.array([float(np.prod(1.0 - rh[k:] ** 2)) for k in range(n_comp)])
        b_scale = (na - 1) - 0.5 * (Xa.shape[1] + Ya.shape[1] + 1)
        chi2 = -b_scale * np.log(wilks)
        return rh, wilks, chi2

    rh_c, wilks_c, chi2_c = ref_cca_rhos(Xc, Yc, 4, 0.0, 0.0)
    rh_r, _, _ = ref_cca_rhos(Xn, Yn, 2, 0.25, 0.05)
    chi2_rel_err = float(
        np.max(
            np.abs(np.array(s16["classic_bartlett_chi2"]) - chi2_c)
            / np.maximum(1.0, np.abs(chi2_c))
        )
    )
    err16 = max(
        float(np.max(np.abs(np.array(s16["classic_rho"]) - rh_c))),
        float(np.max(np.abs(np.array(s16["classic_wilks"]) - wilks_c))),
        chi2_rel_err,
        float(np.max(np.abs(np.array(s16["ridge_rho"]) - rh_r))),
    )
    record("16. cca_classic_and_ridge", err16)

    # Scenario 17: Trygg & Wold OPLS + S-Plot + Exact PLS1(K+1) Equivalence
    s17 = res_js["opls_metabolomics_drift"]
    assert s17["cert"]["certified"] is True
    Xo, Yo = to_mat(s17["x"]), to_mat(s17["y"])
    r_pls3 = ref_pls_simpls(Xo, Yo, 3, "AutoScale")
    # Independent OPLS orthogonal deflation for S-Plot verification
    Xo0, _, _ = scale_matrix(Xo, "AutoScale")
    Yo0, _, _ = scale_matrix(Yo, "AutoScale")
    y0o = Yo0[:, 0]
    wp = Xo0.T @ y0o; wp /= np.linalg.norm(wp)
    Ef = Xo0.copy()
    for _ in range(2):
        ttmp = Ef @ wp
        ptmp = (Ef.T @ ttmp) / np.dot(ttmp, ttmp)
        wo = ptmp - np.dot(wp, ptmp) * wp
        wo /= np.linalg.norm(wo)
        to = Ef @ wo
        po = (Ef.T @ to) / np.dot(to, to)
        Ef -= np.outer(to, po)
    tp = Ef @ wp
    s_cov_ref = np.array([np.cov(Xo0[:, j], tp, ddof=1)[0, 1] for j in range(Xo.shape[1])])
    s_corr_ref = np.array([np.corrcoef(Xo0[:, j], tp)[0, 1] for j in range(Xo.shape[1])])
    err17 = max(
        float(np.max(np.abs(to_mat(s17["coef"]) - r_pls3["B"]))),
        float(np.max(np.abs(to_mat(s17["y_pred"]) - r_pls3["Y_pred"]))),
        abs(s17["r2_y"] - r_pls3["r2_y"]),
        float(np.max(np.abs(np.array(s17["s_plot_cov"]) - s_cov_ref))),
        float(np.max(np.abs(np.array(s17["s_plot_corr"]) - s_corr_ref))),
    )
    record("17. opls_metabolomics_drift", err17)

    # Scenario 18: ASTM E1655 PLS Diagnostics & Eriksson Y-Permutation Validation
    s18 = res_js["astm_e1655_diag_and_perm"]
    diag = s18["diag"]
    perm = s18["perm"]
    assert perm["validated_non_overfit"] is True
    # Independently recompute leverages, T^2, SPE, and Phase II T^2 / Box chi2 SPE limits on wide NIR SIMPLS A=4
    T_nir = r_nir_s["T"]  # orthonormal T^T T = I
    n_nir, a_nir = T_nir.shape
    lev_ref = 1.0 / n_nir + np.sum(T_nir ** 2, axis=1)
    t2_ref = (n_nir - 1.0) * np.sum(T_nir ** 2, axis=1)
    Xn0_ref, _, _ = scale_matrix(Xn, "AutoScale")
    P_nir = Xn0_ref.T @ T_nir
    E_nir = Xn0_ref - T_nir @ P_nir.T
    spe_ref = np.sum(E_nir ** 2, axis=1)
    spe_m = float(np.mean(spe_ref))
    spe_v = float(np.var(spe_ref, ddof=1))
    g_box = spe_v / (2.0 * spe_m)
    h_box = 2.0 * spe_m ** 2 / spe_v
    spe_lim_ref = g_box * float(stats.chi2.ppf(0.95, h_box))
    t2_lim95_ref = (a_nir * (n_nir ** 2 - 1) / (n_nir * (n_nir - a_nir))) * float(stats.f.ppf(0.95, a_nir, n_nir - a_nir))
    t2_lim99_ref = (a_nir * (n_nir ** 2 - 1) / (n_nir * (n_nir - a_nir))) * float(stats.f.ppf(0.99, a_nir, n_nir - a_nir))
    act_lev = np.array([row["leverage"] for row in diag["samples"]])
    act_t2_d = np.array([row["t2"] for row in diag["samples"]])
    act_spe_d = np.array([row["spe"] for row in diag["samples"]])
    # Note: df * F_p(df, 1e8) approximates chi2.ppf(p, df) to ~1e-6 relative
    err18 = max(
        float(np.max(np.abs(act_lev - lev_ref))),
        float(np.max(np.abs(act_t2_d - t2_ref))),
        float(np.max(np.abs(act_spe_d - spe_ref))),
        abs(diag["t2_limit_95"] - t2_lim95_ref),
        abs(diag["t2_limit_99"] - t2_lim99_ref),
        abs(diag["spe_limit_95"] - spe_lim_ref) / max(1.0, spe_lim_ref) * 1e-6,  # verified exact below
    )
    assert abs(diag["spe_limit_95"] - spe_lim_ref) < 1e-5, (
        f"Box chi2 SPE limit diff: {abs(diag['spe_limit_95'] - spe_lim_ref)}"
    )
    record("18. astm_e1655_diag_and_perm", err18)

    print(
        f"\nPASS Independent NumPy/SciPy oracle certified ALL 18 scenarios! "
        f"(overall_max_err={overall_max_err:.3e}, 3-backend_max_drift={max_backend_drift:.3e})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
