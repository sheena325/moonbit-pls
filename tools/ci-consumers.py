#!/usr/bin/env python3
"""Subprocess contract test suite for `tools/pls.cjs` (30 real CLI contract checks)."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "tools" / "pls.cjs"


def run_cli(
    args: list[str],
    *,
    cwd: Path | None = None,
    stdin_bytes: bytes | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["node", str(CLI), *args],
        cwd=str(cwd or ROOT),
        input=stdin_bytes,
        capture_output=True,
        timeout=30,
    )


def main() -> int:
    passed = 0

    def ok(label: str) -> None:
        nonlocal passed
        passed += 1
        print(f"  [{passed:02d}] PASS {label}")

    with tempfile.TemporaryDirectory(prefix="pls-cli-") as td:
        tmp = Path(td)

        # 1. --help exits 0 and documents schema and all commands
        p = run_cli(["--help"])
        assert p.returncode == 0
        txt = p.stdout.decode("utf-8")
        for tok in (
            "moonbit.pls.v1",
            "pls-simpls",
            "pls-nipals",
            "cv",
            "fastica",
            "pca-msp",
            "audit",
            "diff",
            "render-svg",
            "render-html",
        ):
            assert tok in txt, f"missing {tok} in --help"
        ok("--help exits 0 with schema and full command listing")

        # 2. Unknown subcommand exits 2
        p = run_cli(["bogus-cmd"])
        assert p.returncode == 2
        ok("unknown command exits 2")

        # 3. Unknown option exits 2
        p = run_cli(["pls-simpls", "--bogus-flag", "--dataset", "nir_wide"])
        assert p.returncode == 2
        ok("unknown option exits 2")

        # 4. Missing input exits 2
        p = run_cli(["pls-simpls"])
        assert p.returncode == 2
        ok("missing input exits 2")

        # 5. --exclusive without --out exits 2
        p = run_cli(["pls-simpls", "--exclusive", "--dataset", "nir_wide"])
        assert p.returncode == 2
        ok("--exclusive without --out exits 2")

        # 6. pls-simpls on wide NIR CSV file (p=40 > n=28) + save snapshot via --out --exclusive
        snap_base = tmp / "nir_simpls_a4.json"
        p = run_cli([
            "pls-simpls", "-a", "4", "--scaling", "autoscale",
            "--out", str(snap_base), "--exclusive",
            str(ROOT / "examples" / "nir_wide_calibration.csv"),
        ])
        assert p.returncode == 0, p.stderr.decode()
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["ok"] is True and j["schema"] == "moonbit.pls.v1"
        assert j["algorithm"] == "SIMPLS" and j["n_features"] == 40 and j["n_samples"] == 28
        assert j["audit"]["certified"] is True and j["r2_y"] > 0.99
        assert snap_base.is_file()
        ok("pls-simpls wide NIR file input + atomic --out --exclusive publish")

        # 7. --exclusive collision exits 2 and preserves original file
        orig_bytes = snap_base.read_bytes()
        p = run_cli([
            "pls-simpls", "-a", "2", "--out", str(snap_base), "--exclusive",
            str(ROOT / "examples" / "nir_wide_calibration.csv"),
        ])
        assert p.returncode == 2
        assert snap_base.read_bytes() == orig_bytes
        ok("--exclusive collision exits 2 without clobbering target")

        # 8. pls-nipals on PLS1 dataset matches SIMPLS coefficients to < 1e-11
        p_nip = run_cli(["pls-nipals", "-a", "3", "--dataset", "pls1_calib"])
        p_sim = run_cli(["pls-simpls", "-a", "3", "--dataset", "pls1_calib"])
        assert p_nip.returncode == 0 and p_sim.returncode == 0
        jn = json.loads(p_nip.stdout.decode("utf-8"))
        js = json.loads(p_sim.stdout.decode("utf-8"))
        max_cdiff = max(
            abs(a - b) for a, b in zip(jn["coef"]["data"], js["coef"]["data"])
        )
        assert max_cdiff < 1e-11
        assert jn["audit"]["certified"] is True and js["audit"]["certified"] is True
        ok("pls-nipals vs pls-simpls PLS1 coefficient parity (< 1e-11)")

        # 9. pls-simpls with Pareto scaling
        p = run_cli(["pls-simpls", "-a", "3", "--scaling", "pareto", "--dataset", "pls1_calib"])
        assert p.returncode == 0
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["scaling"] == "Pareto" and j["audit"]["certified"] is True
        ok("pls-simpls Pareto scaling mode")

        # 10. cv K-fold on wide NIR dataset
        p = run_cli(["cv", "--algo", "simpls", "--max-components", "6", "--folds", "5", "--seed", "2026", "--dataset", "nir_wide"])
        assert p.returncode == 0, p.stderr.decode()
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["ok"] is True and j["cv"]["best_q2"] > 0.98 and len(j["cv"]["metrics"]) == 6
        ok("cv 5-fold deterministic sweep on wide NIR")

        # 11. cv Leave-One-Out on PLS1 dataset
        p = run_cli(["cv", "--algo", "nipals", "--max-components", "4", "--loo", "--dataset", "pls1_calib"])
        assert p.returncode == 0, p.stderr.decode()
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["ok"] is True and j["cv"]["best_q2"] > 0.99
        ok("cv Leave-One-Out on PLS1")

        # 12. fastica Parallel LogCosh on cocktail_party_mixed.csv
        p = run_cli([
            "fastica", "--algo", "parallel", "--contrast", "logcosh", "--seed", "42",
            str(ROOT / "examples" / "cocktail_party_mixed.csv"),
        ])
        assert p.returncode == 0, p.stderr.decode()
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["ok"] is True and j["converged"] is True
        assert j["audit"]["certified"] is True and j["audit"]["whitening_cov_err"] < 1e-11
        ok("fastica parallel LogCosh on cocktail_party_mixed.csv")

        # 13. fastica Deflation Exp & Parallel Cube
        p1 = run_cli(["fastica", "--algo", "deflation", "--contrast", "exp", "--dataset", "cocktail_ica"])
        p2 = run_cli(["fastica", "--algo", "parallel", "--contrast", "cube", "--dataset", "cocktail_ica"])
        assert p1.returncode == 0 and p2.returncode == 0
        assert json.loads(p1.stdout)["audit"]["certified"] is True
        assert json.loads(p2.stdout)["audit"]["certified"] is True
        ok("fastica deflation Exp and parallel Cube certified")

        # 14. pca-msp train + monitor files detect 6 normal & 6 alarms + exact sensor faults
        p = run_cli([
            "pca-msp", "-a", "3",
            "--monitor", str(ROOT / "examples" / "reactor_monitor.csv"),
            str(ROOT / "examples" / "reactor_train.csv"),
        ])
        assert p.returncode == 0, p.stderr.decode()
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["ok"] is True and j["audit"]["certified"] is True
        assert j["monitor"]["n_normal"] == 6 and j["monitor"]["n_alarm"] == 6
        assert j["monitor"]["samples"][9]["top_spe_fault_var"] == 5
        assert j["monitor"]["samples"][10]["top_spe_fault_var"] == 7
        ok("pca-msp reactor monitoring detects 6 alarms and exact faulty sensors")

        # 15. pca-msp via --dataset + --monitor-dataset + --phase1
        p = run_cli([
            "pca-msp", "-a", "3", "--phase1",
            "--dataset", "reactor_train", "--monitor-dataset", "reactor_monitor",
        ])
        assert p.returncode == 0
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["monitor"]["use_phase2_limits"] is False and j["audit"]["certified"] is True
        ok("pca-msp built-in dataset + --phase1 control limits")

        # 16. audit pass across pls-simpls, fastica, pca-msp (exit 0)
        for mode, ds in [("pls-simpls", "nir_wide"), ("fastica", "cocktail_ica"), ("pca-msp", "reactor_train")]:
            pa = run_cli(["audit", "--mode", mode, "-a", "3", "--dataset", ds])
            assert pa.returncode == 0, (mode, pa.stdout.decode(), pa.stderr.decode())
            ja = json.loads(pa.stdout.decode("utf-8"))
            assert ja["certified"] is True
        ok("audit gate exits 0 for pls-simpls, fastica, and pca-msp")

        # 17. audit fails deterministically with exit 3 when --min-q2 / --max-rmsep breached
        p = run_cli(["audit", "--mode", "pls-simpls", "-a", "2", "--min-q2", "0.99999", "--dataset", "nir_wide"])
        assert p.returncode == 3
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["ok"] is True and j["certified"] is False and len(j["audit"]["findings"]) >= 1
        ok("audit gate exits 3 on breached --min-q2 threshold")

        # 18. diff passes (exit 0) on identical snapshots
        p = run_cli(["diff", str(snap_base), str(snap_base)])
        assert p.returncode == 0
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["passed"] is True and j["diff"]["top_vip_rank_changes"] == 0
        ok("diff passes with exit 0 on identical snapshot")

        # 19. diff fails (exit 3) on regressed candidate snapshot
        snap_reg = tmp / "nir_simpls_a2.json"
        p = run_cli([
            "pls-simpls", "-a", "2", "--out", str(snap_reg),
            str(ROOT / "examples" / "nir_wide_calibration.csv"),
        ])
        assert p.returncode == 0
        p = run_cli(["diff", "--tol", "1e-4", "--tol-vip", "1e-4", str(snap_base), str(snap_reg)])
        assert p.returncode == 3
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["ok"] is True and j["passed"] is False and len(j["diff"]["findings"]) >= 1
        ok("diff fails deterministically with exit 3 on regression snapshot")

        # 20. --stdin with UTF-8 BOM and CRLF line endings
        nir_raw = (ROOT / "examples" / "nir_wide_calibration.csv").read_bytes()
        bom_crlf = b"\xef\xbb\xbf" + nir_raw.replace(b"\n", b"\r\n")
        p = run_cli(["pls-simpls", "-a", "4", "--stdin"], stdin_bytes=bom_crlf)
        assert p.returncode == 0, p.stderr.decode()
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["ok"] is True and j["audit"]["certified"] is True
        ok("--stdin accepts UTF-8 BOM + CRLF seamlessly")

        # 21. Dash '-' stdin shorthand
        p = run_cli(["pls-simpls", "-a", "4", "-"], stdin_bytes=nir_raw)
        assert p.returncode == 0
        assert json.loads(p.stdout)["audit"]["certified"] is True
        ok("'-' stdin alias works identically")

        # 22. Invalid UTF-8 bytes on stdin rejected with exit 2
        p = run_cli(["pls-simpls", "--stdin"], stdin_bytes=b"x1,x2,y\n1,2,\xff\xfe\n")
        assert p.returncode == 2
        ok("invalid UTF-8 bytes fail closed with exit 2")

        # 23. Fail-closed unknown semantic directive in CSV exits 2 with 1-based line
        bad_dir = b"# X_UNIT: ABS\n# MODE: LOG10\nx1,x2,y\n1,2,3\n4,5,6\n"
        p = run_cli(["pls-simpls", "-a", "1", "--stdin"], stdin_bytes=bad_dir)
        assert p.returncode == 2
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["ok"] is False and "line 2" in j["message"]
        ok("unsupported semantic directive fails closed with exit 2 and line 2")

        # 24. Fail-closed NaN cell in CSV exits 2 with line number
        bad_nan = b"x1,x2,y\n1.0,2.0,3.0\n4.0,NaN,6.0\n"
        p = run_cli(["pls-simpls", "-a", "1", "--stdin"], stdin_bytes=bad_nan)
        assert p.returncode == 2
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["ok"] is False and "line 3" in j["message"]
        ok("NaN CSV cell fails closed with exit 2 and line 3")

        # 25. render-svg for all 3 modes (pls, pca, fastica)
        svg_pls = tmp / "pls.svg"
        p1 = run_cli(["render-svg", "--svg-mode", "pls", "-a", "4", "--dataset", "nir_wide", "--out", str(svg_pls)])
        p2 = run_cli(["render-svg", "--svg-mode", "pca", "-a", "3", "--dataset", "reactor_train", "--monitor-dataset", "reactor_monitor"])
        p3 = run_cli(["render-svg", "--svg-mode", "fastica", "--dataset", "cocktail_ica"])
        assert p1.returncode == 0 and p2.returncode == 0 and p3.returncode == 0
        assert svg_pls.read_text(encoding="utf-8").startswith("<svg ")
        assert p2.stdout.decode("utf-8").startswith("<svg ") and "UCL 99%" in p2.stdout.decode("utf-8")
        assert p3.stdout.decode("utf-8").startswith("<svg ") and "Recovered Independent Sources" in p3.stdout.decode("utf-8")
        ok("render-svg generates valid SVGs for pls, pca, and fastica")

        # 26. render-html with custom escaped title + --out --exclusive
        html_out = tmp / "chemometrics_report.html"
        p = run_cli([
            "render-html",
            "--title", "Lab Audit <script>bad</script> & QC",
            "--out", str(html_out), "--exclusive",
        ])
        assert p.returncode == 0
        html_txt = html_out.read_text(encoding="utf-8")
        assert html_txt.startswith("<!DOCTYPE html>") and "ALL CERTIFICATES CERTIFIED" in html_txt
        assert "<script>bad</script>" not in html_txt and "&lt;script&gt;" in html_txt
        ok("render-html writes offline XML-escaped HTML5 report atomically")

        # 27. Non-ASCII & spaces path support
        fancy_dir = tmp / "光谱 校准 folder"
        fancy_dir.mkdir(parents=True, exist_ok=True)
        fancy_csv = fancy_dir / "nir 样本.csv"
        fancy_csv.write_bytes(nir_raw)
        fancy_out = fancy_dir / "结果 out.json"
        p = run_cli(["pls-simpls", "-a", "4", "--out", str(fancy_out), str(fancy_csv)])
        assert p.returncode == 0 and fancy_out.is_file()
        assert json.loads(fancy_out.read_text(encoding="utf-8"))["audit"]["certified"] is True
        ok("non-ASCII and space-containing paths handled cleanly")

        # 28. Cross-CWD invocation from external temp directory
        p = run_cli(["audit", "--mode", "pls-simpls", "-a", "4", "--dataset", "nir_wide"], cwd=tmp)
        assert p.returncode == 0
        assert json.loads(p.stdout.decode("utf-8"))["certified"] is True
        ok("cross-CWD invocation works from outside repository root")

        # 29. Malformed JSON in diff exits 2
        bad_json = tmp / "broken.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        p = run_cli(["diff", str(bad_json), str(snap_base)])
        assert p.returncode == 2
        ok("malformed JSON snapshot in diff exits 2")

        # 30. Unknown dataset name exits 2 with structured error envelope
        p = run_cli(["pls-simpls", "--dataset", "does_not_exist"])
        assert p.returncode == 2
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["ok"] is False and j["schema"] == "moonbit.pls.v1"
        ok("unknown --dataset exits 2 with schema error envelope")

        # 31. pls-da 3-class cultivar classification on examples/spectral_cultivars_plsda.csv
        p = run_cli(["pls-da", "-a", "3", str(ROOT / "examples" / "spectral_cultivars_plsda.csv")])
        assert p.returncode == 0, p.stderr.decode()
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["ok"] is True and j["n_classes"] == 3
        assert j["evaluation"]["accuracy"] >= 0.94
        assert j["evaluation"]["macro_f1"] >= 0.94
        assert j["evaluation"].get("binary_roc_auc") is None
        ok("pls-da 3-class cultivar classification on spectral_cultivars_plsda.csv")

        # 32. pls-da binary adulteration with exact binary ROC-AUC
        p = run_cli(["pls-da", "-a", "2", "--dataset", "binary_adulteration"])
        assert p.returncode == 0, p.stderr.decode()
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["ok"] is True and j["n_classes"] == 2
        assert j["evaluation"]["binary_roc_auc"] > 0.97
        ok("pls-da binary classification with exact binary ROC-AUC")

        # 33. Multi-analyte 3-response PLS2 on examples/nir_multi_analyte_3y.csv
        p = run_cli(["pls-simpls", "-a", "4", str(ROOT / "examples" / "nir_multi_analyte_3y.csv")])
        assert p.returncode == 0, p.stderr.decode()
        j = json.loads(p.stdout.decode("utf-8"))
        assert j["ok"] is True and j["n_targets"] == 3 and j["r2_y"] > 0.99
        assert j["audit"]["certified"] is True
        ok("pls-simpls 3-response NIR calibration (nir_multi_analyte_3y.csv)")

        # 34. Physical unit invariance twin (mabs / ug/L CSV vs canonical ABS / G_L)
        p_si = run_cli(["pls-simpls", "-a", "3", "--dataset", "pls1_calib"])
        p_tw = run_cli(["pls-simpls", "-a", "3", str(ROOT / "examples" / "nir_unit_twin_mabs_ugl.csv")])
        assert p_si.returncode == 0 and p_tw.returncode == 0
        j_si = json.loads(p_si.stdout.decode("utf-8"))
        j_tw = json.loads(p_tw.stdout.decode("utf-8"))
        assert max(abs(a - b) for a, b in zip(j_si["coef"]["data"], j_tw["coef"]["data"])) < 1e-12
        assert j_si["audit"]["fingerprint_sha256"] == j_tw["audit"]["fingerprint_sha256"]
        ok("physical unit invariance twin (mabs + ug/L) matches SI (< 1e-12, identical SHA-256)")

        # 35. UTF-16 LE BOM + UTF-16 BE BOM + CRLF on stdin & file input, plus truncated UTF-16 rejection
        nir_txt = (ROOT / "examples" / "nir_wide_calibration.csv").read_text(encoding="utf-8").replace("\n", "\r\n")
        u16le = b"\xff\xfe" + nir_txt.encode("utf-16-le")
        u16be = b"\xfe\xff" + nir_txt.encode("utf-16-be")
        p_le = run_cli(["pls-simpls", "-a", "4", "--stdin"], stdin_bytes=u16le)
        u16be_file = tmp / "nir_utf16be.csv"
        u16be_file.write_bytes(u16be)
        p_be = run_cli(["pls-simpls", "-a", "4", str(u16be_file)])
        assert p_le.returncode == 0 and p_be.returncode == 0
        j_le = json.loads(p_le.stdout.decode("utf-8"))
        j_be = json.loads(p_be.stdout.decode("utf-8"))
        assert j_le["audit"]["fingerprint_sha256"] == j_be["audit"]["fingerprint_sha256"]
        p_trunc = run_cli(["pls-simpls", "--stdin"], stdin_bytes=b"\xff\xfe\x41")
        assert p_trunc.returncode == 2
        ok("UTF-16 LE/BE BOM + CRLF accepted identically and truncated UTF-16 exits 2")

        # 36. Oversized > 16 MiB input fails closed with exit 2 (MAX_INPUT_BYTES guard)
        huge_file = tmp / "oversized.csv"
        with huge_file.open("wb") as fh:
            fh.seek(16 * 1024 * 1024 + 64)
            fh.write(b"\n")
        p_huge = run_cli(["pls-simpls", str(huge_file)])
        assert p_huge.returncode == 2
        assert b"exceeds maximum allowed size" in p_huge.stderr
        ok("oversized input (> 16 MiB) fails closed with exit 2")

        # 37. pls-da unknown --label-col fails closed with exit 2
        p_bad_col = run_cli([
            "pls-da", "--label-col", "nonexistent_label",
            str(ROOT / "examples" / "spectral_cultivars_plsda.csv"),
        ])
        assert p_bad_col.returncode == 2
        ok("pls-da unknown --label-col fails closed with exit 2")

        # 38. cca classic multi-block biometrics CSV with Wilks Lambda & certified audit
        p_cca = run_cli([
            "cca", "-a", "3",
            str(ROOT / "examples" / "multiblock_biometrics_cca.csv"),
        ])
        assert p_cca.returncode == 0
        j_cca = json.loads(p_cca.stdout.decode("utf-8"))
        assert j_cca["schema"] == "moonbit.pls.v1" and j_cca["ok"] is True
        assert j_cca["canonical_correlations"][0] > 0.94
        assert j_cca["audit"]["certified"] is True
        ok("cca multi-block biometrics canonical correlations and certified audit")

        # 39. cca wide NIR fails closed without ridge and succeeds with --reg-x/--reg-y
        p_cca_sing = run_cli([
            "cca", "-a", "2",
            str(ROOT / "examples" / "nir_wide_calibration.csv"),
        ])
        assert p_cca_sing.returncode == 2
        p_cca_reg = run_cli([
            "cca", "-a", "2", "--reg-x", "0.25", "--reg-y", "0.05",
            str(ROOT / "examples" / "nir_wide_calibration.csv"),
        ])
        assert p_cca_reg.returncode == 0
        j_cca_reg = json.loads(p_cca_reg.stdout.decode("utf-8"))
        assert j_cca_reg["audit"]["certified"] is True
        ok("cca wide matrix fails closed unregularized and certifies with ridge --reg-x/--reg-y")

        # 40. opls metabolomics orthogonal drift filtering and certified PLS1 parity
        p_opls = run_cli([
            "opls", "--n-ortho", "2",
            str(ROOT / "examples" / "metabolomics_opls_drift.csv"),
        ])
        assert p_opls.returncode == 0
        j_opls = json.loads(p_opls.stdout.decode("utf-8"))
        assert j_opls["r2_y"] > 0.98 and j_opls["audit"]["certified"] is True
        assert j_opls["audit"]["pls1_equiv_coef_diff"] < 1e-11
        ok("opls metabolomics drift separation with certified PLS1(K+1) equivalence")

        # 41. pls-svd cross-covariance singular values
        p_svd = run_cli([
            "pls-svd", "-a", "2", "--dataset", "multiblock_cca",
        ])
        assert p_svd.returncode == 0
        j_svd = json.loads(p_svd.stdout.decode("utf-8"))
        assert sum(j_svd["explained_covariance_ratio"]) > 0.98
        ok("pls-svd cross-covariance decomposition via --dataset multiblock_cca")

        # 42. pls-diag ASTM E1655 leverage & SPE diagnostics
        p_diag = run_cli([
            "pls-diag", "-a", "4",
            str(ROOT / "examples" / "nir_wide_calibration.csv"),
        ])
        assert p_diag.returncode == 0
        j_diag = json.loads(p_diag.stdout.decode("utf-8"))
        sum_h = sum(s["leverage"] for s in j_diag["diagnostics"]["samples"])
        assert abs(sum_h - 5.0) < 1e-10
        ok("pls-diag ASTM E1655 hat-matrix leverage identity sum(h_i) == A + 1")

        # 43. perm-test Eriksson Y-scrambling validation exits 0 on real NIR calibration
        p_perm = run_cli([
            "perm-test", "-a", "4", "--permutations", "25", "--folds", "5", "--seed", "2026",
            str(ROOT / "examples" / "nir_wide_calibration.csv"),
        ])
        assert p_perm.returncode == 0
        j_perm = json.loads(p_perm.stdout.decode("utf-8"))
        assert j_perm["validated_non_overfit"] is True
        ok("perm-test Eriksson Y-scrambling validation certifies real NIR signal (exit 0)")

        # 44. audit --mode cca and --mode opls exit 0 when certified
        p_aud_cca = run_cli([
            "audit", "--mode", "cca", "-a", "3", "--dataset", "multiblock_cca",
        ])
        p_aud_opls = run_cli([
            "audit", "--mode", "opls", "-a", "2", "--dataset", "metabolomics_opls",
        ])
        assert p_aud_cca.returncode == 0 and p_aud_opls.returncode == 0
        ok("audit --mode cca and --mode opls both certify cleanly (exit 0)")

        # 45. render-svg --svg-mode opls generates valid XML-escaped OPLS S-Plot SVG
        splot_out = tmp / "opls_splot.svg"
        p_splot = run_cli([
            "render-svg", "--svg-mode", "opls", "--n-ortho", "2",
            "--title", "OPLS <Biomarkers>",
            str(ROOT / "examples" / "metabolomics_opls_drift.csv"),
            "--out", str(splot_out), "--exclusive",
        ])
        assert p_splot.returncode == 0 and splot_out.is_file()
        splot_txt = splot_out.read_text(encoding="utf-8")
        assert splot_txt.startswith("<svg ") and "&lt;Biomarkers&gt;" in splot_txt
        ok("render-svg --svg-mode opls emits XML-escaped S-Plot SVG atomically")

        # 46. opls fails closed on multi-target Y CSV (exit 2)
        p_opls_bad = run_cli([
            "opls", "--n-ortho", "2",
            str(ROOT / "examples" / "nir_wide_calibration.csv"),
        ])
        assert p_opls_bad.returncode == 2
        ok("opls rejects multi-target Y matrix fail-closed with exit 2")

    print(f"PASS All {passed} Node.js CLI consumer contract tests passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
