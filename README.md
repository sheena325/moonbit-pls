# MoonBit PLS (`sheena325/pls`)

**Clean-room pure MoonBit multivariate statistics, cross-decomposition, chemometrics, blind-source-separation, and statistical process monitoring library** aligned with **`scikit-learn`** (`sklearn.cross_decomposition`: `PLSRegression`, `PLSCanonical`, `PLSSVD`, `CCA`; `sklearn.decomposition.FastICA`; `sklearn.metrics`, BSD-3-Clause) and classic peer-reviewed literature (de Jong 1993 SIMPLS, Wold et al. 2001 NIPALS, Trygg & Wold 2002 OPLS, Wiklund et al. 2008 S-Plot, Chong & Jun 2005 VIP, Hotelling 1936 CCA, Hyvärinen & Oja 2000 FastICA, Jackson & Mudholkar 1979 SPE/$Q$, Westerhuis et al. 2000 Fault Contributions, ASTM E1655, Eriksson et al. 2006).

- **100% Pure MoonBit 1.0**: Zero third-party runtime dependencies (only `moonbitlang/core`), zero C/Rust/Python FFI, and **0** `unwrap()` / `panic()` / `abort()` / `todo()` / `Err(_)` / `_ => ()` wildcards across all non-test `.mbt` files.
- **3-Backend Native Support (`moonc >= 1.0.0-rc3`)**: Tested in both **debug and `--release`** modes and release-built across JavaScript (`js`), WebAssembly GC (`wasm-gc`), and Native (`native`) under `moonc >= 1.0.0-rc3` (verified on **`moonc v1.0.0-rc3+59b6157b9`**).
- **Machine-Precision Dual Independent Verification**: **77 / 77** MoonBit tests × 3 backends × debug & `--release` (**462 passes**, `--deny-warn`, incl. 8 executable `README.mbt.md` doc-tests and 6 P0-5 tamper-detection negative-control audits) + **18 / 18** independent NumPy/SciPy oracle scenarios (**`8.171e-14`** max error) + **10 / 10** direct upstream `scikit-learn 1.10.0` cross-checks (**`5.684e-14`** max error).
- **Production Fail-Closed I/O & Visualization**: Pure-MoonBit UTF-8 / UTF-16 LE BOM / UTF-16 BE BOM bytes decoder (`decode_text_bytes`, `parse_csv_bytes`, `parse_pls_da_csv_bytes`), 1-based line diagnostics, physical unit normalization (`ABS`/`MABS`/`V`/`MV`/`UV` & `G_L`/`MG_L`/`UG_L`/`PPM`/`PCT`), 16 MiB CLI input guard, atomic `--out --exclusive` hard-link publishing, and zero-dependency offline **SVG** (PLS, PCA-MSP, FastICA, OPLS S-Plot) & **HTML5** audit reporting.

> **Live on `mooncakes.io`**: Install with `moon add sheena325/pls@0.2.2` ([mooncakes.io/docs/sheena325/pls](https://mooncakes.io/docs/sheena325/pls), verified live external `moon add` install) · Public repo: [github.com/sheena325/moonbit-pls](https://github.com/sheena325/moonbit-pls) · Verified green CI ([Run `52773479156`](https://github.com/sheena325/moonbit-pls/actions/runs/52773479156), `moonc >= 1.0.0-rc3`, 3-backend debug & `--release` tests, 18-scenario NumPy/SciPy `8.171e-14` & 10-check upstream `scikit-learn` `5.684e-14`).

---

## 1. Feature Matrix

| Capability | MoonBit Public API | CLI Subcommand (`tools/pls.cjs`) | Targets (Debug + `--release`) | Independent Oracle Status |
| --- | --- | --- | --- | --- |
| **Dense Linear Algebra & Exact Quantiles** | `thin_svd`, `symmetric_eigen`, `lu_factor`, `cholesky_lower`, `f_dist_quantile`, `normal_quantile` | Used internally across all commands | `js` / `wasm-gc` / `native` | `< 1e-13` vs NumPy/SciPy (clean-room, zero 3rd-party tables) |
| **Preprocessing & Unit Normalization** | `fit_scaler` (`MeanCenter`/`AutoScale`/`Pareto`), `parse_x_unit`, `parse_y_unit` | `--scaling`, auto `# X_UNIT`/`# Y_UNIT` | `js` / `wasm-gc` / `native` | `< 1e-12` SI/mabs/ug-L unit twin invariance (identical SHA-256) |
| **PLS1 / PLS2 Regression (SIMPLS & NIPALS)** | `fit_pls_simpls`, `fit_pls_nipals`, `PlsModel::predict`, `transform_x`, VIP scores | `pls-simpls`, `pls-nipals` | `js` / `wasm-gc` / `native` | `7.11e-15`~`2.13e-14` vs `sklearn.PLSRegression` |
| **Leak-Free Cross-Validation** | `cross_validate_pls` (`KFold`, `LeaveOneOut`) | `cv` (`--folds`, `--loo`) | `js` / `wasm-gc` / `native` | `1.78e-15` vs independent Python K-fold/LOO solver |
| **PLS-DA Classification & Exact ROC-AUC** | `fit_pls_da`, `predict_pls_da`, `evaluate_pls_da` | `pls-da` | `js` / `wasm-gc` / `native` | `0.00e+00` vs `sklearn.metrics` (F1, confusion, ROC-AUC) |
| **Cross-Decomposition (`PLSSVD`, `PLSCanonical`, `CCA`)** | `fit_pls_svd`, `fit_pls_canonical`, `fit_cca` (classic & L2 ridge, Wilks $\Lambda$, Bartlett $\chi^2$), `audit_cca` | `pls-svd`, `cca`, `audit --mode cca` | `js` / `wasm-gc` / `native` | `4.61e-15`~`5.68e-14` vs `sklearn.PLSSVD`/`PLSCanonical`/`CCA` |
| **Orthogonal PLS (`OPLS`) & Wiklund S-Plot** | `fit_opls`, `OplsModel::filter_orthogonal`, `OplsModel::predict`, `audit_opls`, `render_opls_splot_svg` | `opls`, `audit --mode opls`, `render-svg --svg-mode opls` | `js` / `wasm-gc` / `native` | `3.55e-15` exact `(K+1)`-component `PLSRegression` parity |
| **ASTM E1655 Diagnostics & Eriksson $Y$-Permutation** | `diagnose_pls_samples` (leverage $h_i$, $T^2$, $X$-SPE, studentized residuals), `permutation_test_pls` | `pls-diag`, `perm-test` | `js` / `wasm-gc` / `native` | `8.17e-14` vs SciPy `f.ppf` / `chi2.ppf` & hat-matrix identity |
| **FastICA Blind Source Separation (6 Variants)** | `fit_fastica` (`Parallel`/`Deflation` × `LogCosh`/`Exp`/`Cube`), `amari_error` | `fastica` | `js` / `wasm-gc` / `native` | `6.22e-15` vs `sklearn.FastICA` (exact `n_iter = 6`) |
| **PCA-MSP Control Charts & Fault Contributions** | `fit_pca_msp`, `PcaMspModel::monitor` (Phase I/II $T^2$, JM SPE, Westerhuis contributions) | `pca-msp` | `js` / `wasm-gc` / `native` | `5.33e-14` vs SciPy `f.ppf` / `norm.ppf` & fault attribution |
| **Fail-Closed UTF-8 / UTF-16 BOM I/O & Audit Gates** | `decode_text_bytes`, `parse_csv_bytes`, `parse_pls_da_csv_bytes`, `audit_*`, `diff_pls_snapshots` | `audit`, `diff`, `--stdin`, `--out --exclusive` | `js` / `wasm-gc` / `native` | 46 / 46 CLI contracts + 6 P0-5 tamper-detection audits |
| **Offline Zero-CDN SVG & HTML5 Reporting** | `render_pls_svg`, `render_pca_msp_svg`, `render_fastica_svg`, `render_opls_splot_svg`, `render_chemometrics_html_report` | `render-svg`, `render-html` | `js` / `wasm-gc` / `native` | Verified XML-escaped offline SVGs & HTML5 across 3 backends |

---

## 2. Ecosystem Pipeline & Adjacent-Package Positioning

`sheena325/pls` composes cleanly with existing laboratory spectroscopy, matrix factorization, and statistics packages in the MoonBit ecosystem (verified via full **5,035-package** `mooncakes.io` live index scan on **2026-12-30**):

```text
Instrument JCAMP-DX spectra (zbhzs1/moonjcamp@0.4.0)
  --> Baseline & scatter correction (Qjoy127/moonspectralprep@0.3.5)
    --> Wide-matrix SIMPLS/NIPALS calibration, OPLS + S-Plot, PLS-DA,
        PLSSVD / PLSCanonical / Regularized CCA, K-fold/LOO CV,
        ASTM E1655 outlier diagnostics & Eriksson Y-permutation,
        FastICA unmixing, PCA Hotelling T^2/SPE monitoring & HTML audit (sheena325/pls)
```

| Adjacent Mooncakes Package | Focus | How `sheena325/pls` Complements It |
| --- | --- | --- |
| `zbhzs1/moonjcamp@0.4.0` | JCAMP-DX spectroscopy container reader | Direct upstream data source feeding raw FT-IR/NIR/NMR spectra into `sheena325/pls` |
| `Qjoy127/moonspectralprep@0.3.5` | Spectral baseline removal & SNV/MSC scatter correction | Direct upstream preprocessor producing clean wide spectra ($p \gg n$) for `sheena325/pls` SIMPLS/NIPALS, `OPLS`, `PLS-DA`, and VIP selection |
| `moonbitstack/moonstat@0.2.4` | Univariate/descriptive statistics & hypothesis testing | Standard OLS fails on singular wide matrices ($p > n$); `sheena325/pls` supplies latent-variable cross-decomposition, CCA, FastICA, and multivariate process control |
| `Quietcatalpa/regdiag@0.4.1` | Full-rank OLS/WLS/GLM regression diagnostics | Targets full-rank design matrices ($n > p$); `sheena325/pls` handles rank-deficient collinear wide matrices, `PLS2`/`PLS-DA`/`OPLS`/`CCA`, FastICA, and PCA-MSP |
| `L1r0gn/NMFlib@0.1.6` | Non-negative Matrix Factorization (NMF) | Unsupervised non-negative decomposition; `sheena325/pls` provides supervised two-block cross-decomposition (`PLS`/`OPLS`/`PLSSVD`/`CCA`), negentropy `FastICA`, and `PCA-MSP` |

---

## 3. Repository Architecture & Module Map

| Path | Responsibility |
| --- | --- |
| `types.mbt` | Structured `PlsError` (with 1-based line numbers), validated row-major `Matrix`, enums (`ScalingMode`, `PlsAlgorithm`, `CvStrategy`, `FastIcaAlgorithm`, `FastIcaContrast`), `DatasetTable`, `LabeledDatasetTable`, `format_fixed`, `escape_xml`, clean-room NIST FIPS 180-4 `sha256_hex` |
| `linalg.mbt` | Dense matrix ops, pivoted LU (`LuFactor`, `mat_inverse`), Cholesky (`cholesky_lower`, `cholesky_solve_vec`), symmetric cyclic Jacobi eigendecomposition (`symmetric_eigen`), one-sided Hestenes-Jacobi thin SVD (`thin_svd` for both tall $n \ge p$ and wide $p > n$ without squaring condition numbers), SplitMix64 PRNG, exact rational Bernoulli Stirling `lgamma`, NIST DLMF 8.17.22 incomplete beta `f_dist_quantile`, and bracketed Halley `normal_quantile` (`< 1e-13` vs SciPy, zero third-party coefficient tables) |
| `preprocess.mbt` | `fit_scaler` (`MeanCenter`, `AutoScale` with `ddof=1`, `Pareto`), `transform_matrix`, `inverse_transform_matrix`, and fail-closed physical unit parsers (`parse_x_unit`, `parse_y_unit`) |
| `pls.mbt` | Wold NIPALS (`fit_pls_nipals`, `PLS1` & `PLS2`, regression-mode deflation aligned with `scikit-learn` `PLSRegression`), de Jong (1993) SIMPLS (`fit_pls_simpls`, two-pass MGS orthonormal $X$-scores $T^T T = I$, exact `PLS1` equivalence to NIPALS `< 1e-11`), cancellation-free `PlsModel::predict`, `transform_x`, VIP scores ($\frac{1}{p}\sum \text{VIP}_j^2 = 1$), deterministic leak-free $K$-fold & Leave-One-Out `cross_validate_pls` |
| `pls_da.mbt` | Partial Least Squares Discriminant Analysis (`fit_pls_da`, `predict_pls_da`, `evaluate_pls_da`) over canonical Unicode-lexicographic sorted class labels: $K \times K$ confusion matrix, accuracy, macro-F1, per-class sensitivity/specificity/precision/F1, exact Mann-Whitney binary ROC-AUC with mid-rank tie handling, and macro One-vs-Rest ROC-AUC |
| `cross_decomp.mbt` | Full `scikit-learn.cross_decomposition` suite: `fit_pls_svd` (`PLSSVD` cross-covariance SVD), `fit_pls_canonical` (symmetric canonical-mode NIPALS), and `fit_cca` (classic Hotelling & L2 ridge-regularized `CCA` with canonical correlations, sequential Wilks' $\Lambda$, Bartlett $\chi^2$ statistics, reduced-rank prediction, and independent `audit_cca`) |
| `opls.mbt` | Trygg & Wold (2002) Orthogonal Partial Least Squares (`fit_opls`, `OplsModel::filter_orthogonal`, `OplsModel::predict`): separates predictive vs. orthogonal systematic $X$-variation while matching `(K+1)`-component PLS1 exactly (`< 1e-11`), computes Wiklund et al. (2008) S-Plot `(s_plot_cov, s_plot_corr)` coordinates, and certifies via `audit_opls` |
| `pls_diag.mbt` | ASTM E1655 multivariate applicability-domain diagnostics (`diagnose_pls_samples`: hat-matrix leverage $h_i$, score-space Hotelling $T^2$ + Phase II UCLs, $X$-space SPE + Box $g\chi^2_h$ limit, studentized $Y$-residuals) and Eriksson et al. (2006) deterministic SplitMix64 $Y$-scrambling validation (`permutation_test_pls`) |
| `fastica.mbt` | SVD/PCA unit-variance whitening ($\frac{1}{n} Z^T Z = I$), symmetric decorrelation $(W W^T)^{-1/2} W$, Parallel & Deflationary schedules, all 3 contrast functions (`LogCosh(alpha)`, `Exp`, `Cube`), deterministic SplitMix64 or custom `w_init`, `transform`, `inverse_transform`, `amari_error`, and `source_recovery_correlations` |
| `pca_msp.mbt` | PCA Multivariate Statistical Process Monitoring (`fit_pca_msp`, `PcaMspModel::monitor`): exact Phase I & Phase II Hotelling $T^2$ 95%/99% UCLs ($F$-distribution), Jackson-Mudholkar (1979) SPE/$Q$-Residual 95%/99% UCLs, 3-state `Normal`/`Warning`/`Alarm` status, and exact non-negative Westerhuis variable fault contributions |
| `parser.mbt` | Pure-MoonBit strict `decode_text_bytes` (UTF-8 + optional BOM, UTF-16 LE BOM `FF FE`, UTF-16 BE BOM `FE FF`, rejecting invalid UTF-8, overlong encodings, odd-length UTF-16, and lone surrogates), fail-closed `parse_dataset_csv`, `parse_csv_bytes`, `parse_pls_da_csv`, `parse_pls_da_csv_bytes`, and round-trip CSV formatters |
| `audit.mbt` | Independent mathematical integrity certificates (`audit_pls`, `audit_fastica`, `audit_pca_msp`) + CI snapshot regression gate (`diff_pls_snapshots`) |
| `datasets.mbt` | 10 deterministic Tier-1 synthetic multivariate statistics, chemometrics, `PLS-DA`, `CCA`, `OPLS`, blind-source-separation, and industrial reactor benchmarks |
| `viz.mbt` | Pure MoonBit XML-escaped offline SVG generators (`render_pls_svg`, `render_pca_msp_svg`, `render_fastica_svg`, `render_opls_splot_svg`) and single-file zero-CDN HTML5 audit report (`render_chemometrics_html_report`) |
| `js/` & `tools/pls.cjs` | CommonJS foreign-library export (`#export_name`) and zero-dependency Node.js CLI (15 subcommands, `schema: "moonbit.pls.v1"`, 16 MiB cap, UTF-8/UTF-16 LE/BE BOM, `--stdin`/`-`, atomic `--out --exclusive`, deterministic exit codes `0`/`2`/`3`) |
| `cmd/*` & `examples/` | 4 runnable MoonBit executables (`cmd/main`, `cmd/audit_suite`, `cmd/render_svg`, `cmd/render_html`), 9 real CSV fixtures in `examples/`, and standalone external consumer `examples/public_consumer/` |
| `verification/` | Strictly offline independent NumPy/SciPy oracle (`verification/verify_oracle.py`, 18 scenarios + 3-backend parity + LICENSE SHA-256) and direct `scikit-learn` cross-verifier (`verification/verify_sklearn.py`, 10 checks) |

---

## 4. Pure MoonBit API Quickstart

Executable documentation tests covering every workflow below live in [README.mbt.md](README.mbt.md) and are automatically compiled and executed by `moon test` across JS, Wasm-GC, and Native (debug & `--release`).

### 4.1 Wide NIR Spectral Calibration (`p > n`), VIP Selection, CV & ASTM E1655 Diagnostics

```moonbit
let ds = @pls.nir_wide_calibration_dataset() // n = 28 samples, p = 40 wavelengths, m = 2 targets
match ds.y {
  Some(y) => {
    let cv = @pls.cross_validate_pls(
      ds.x, y, 6,
      algorithm=Simpls,
      scaling=AutoScale,
      strategy=KFold(5, Some(2026UL)),
    )
    let model = @pls.fit_pls_simpls(ds.x, y, 4, scaling=AutoScale)
    match (model, cv) {
      (Ok(m), Ok(cv_res)) => {
        let _cert = @pls.audit_pls(ds.x, y, m, cv_opt=Some(cv_res))
        let _diag = @pls.diagnose_pls_samples(m, ds.x, ds.x, y_new_opt=Some(y))
        let _perm = @pls.permutation_test_pls(ds.x, y, 4, n_permutations=25)
      }
      _ => ()
    }
  }
  None => ()
}
```

### 4.2 Multi-Block `CCA`, `PLSSVD`, `PLSCanonical` & Trygg-Wold `OPLS` + S-Plot

```moonbit
let bio = @pls.multiblock_biometrics_cca_dataset() // n = 48, p = 5, m = 4
match bio.y {
  Some(y) =>
    match @pls.fit_cca(bio.x, y, 3, scaling=AutoScale) {
      Ok(cca) => {
        let _cert = @pls.audit_cca(bio.x, y, cca) // Wilks Lambda + Bartlett chi2 + ortho cert
        let _svd = @pls.fit_pls_svd(bio.x, y, 2, scaling=AutoScale)
        let _can = @pls.fit_pls_canonical(bio.x, y, 2, scaling=AutoScale)
      }
      Err(_) => ()
    }
  None => ()
}

let met = @pls.metabolomics_opls_drift_dataset() // n = 36, p = 20, m = 1
match met.y {
  Some(y) =>
    match @pls.fit_opls(met.x, y, 2, scaling=AutoScale) {
      Ok(opls) => {
        let _cert = @pls.audit_opls(met.x, y, opls) // verifies exact PLS1(3) parity
        let _svg = @pls.render_opls_splot_svg(opls, met.x_names)
      }
      Err(_) => ()
    }
  None => ()
}
```

### 4.3 `PLS-DA` Classification, FastICA Blind Source Separation & PCA-MSP Monitoring

```moonbit
// 1. PLS-DA from UTF-8 / UTF-16 LE / UTF-16 BE BOM bytes
let _da = @pls.parse_pls_da_csv_bytes(raw_csv_bytes)

// 2. FastICA (Parallel/Deflation x LogCosh/Exp/Cube)
let bundle = @pls.cocktail_party_ica_dataset()
let cfg = @pls.FastIcaConfig::default(3, algorithm=Parallel, contrast=LogCosh(1.0), seed=42UL)
let _ica = @pls.fit_fastica(bundle.mixed.x, cfg)

// 3. PCA-MSP Reactor Monitoring (Phase II Hotelling T^2, Jackson-Mudholkar SPE, Westerhuis contributions)
let reactor = @pls.reactor_msp_dataset()
match @pls.fit_pca_msp(reactor.train.x, 3, scaling=AutoScale) {
  Ok(pca) => {
    let _mon = pca.monitor(reactor.monitor.x, use_phase2_limits=true)
    let _cert = @pls.audit_pca_msp(reactor.train.x, pca)
  }
  Err(_) => ()
}
```

---

## 5. Built-in Benchmarks & 9 Example Fixtures (`examples/`)

| Fixture File | Shape & Domain | Verified Highlights |
| --- | --- | --- |
| `examples/nir_wide_calibration.csv` | $n=28, p=40, m=2$ (`ABS`, `G_L`) | Wide NIR ($p > n$): SIMPLS $A=4$ gives $R^2_Y = 0.9950$, $\text{RMSEC} = 0.2483$, 5-fold $Q^2 = 0.9924$, Eriksson permutation $p_{Q^2} < 0.04$ |
| `examples/nir_multi_analyte_3y.csv` | $n=36, p=32, m=3$ (`ABS`, `G_L`) | Multi-analyte Moisture/Protein/Fat `PLS2`: $R^2_Y = 0.9977$, $\text{RMSEC} = 0.1684$ |
| `examples/nir_unit_twin_mabs_ugl.csv` | $n=24, p=12, m=1$ (`mabs`, `ug/L`) | 1,000× $X$ / 1,000,000× $Y$ unit-scaled twin matching SI `ABS`/`G_L` to `< 1e-12` with identical SHA-256 |
| `examples/spectral_cultivars_plsda.csv` | $n=36, p=18$, 3 classes (`ABS`) | 3-class coffee cultivar `PLS-DA`: `accuracy = 1.0`, `macro_f1 = 1.0`, `macro_ovr_roc_auc = 1.0` |
| `examples/multiblock_biometrics_cca.csv` | $n=48, p=5, m=4$ | Two-block physiological/metabolic `CCA`/`PLSSVD`/`PLSCanonical`: $\rho_1 > 0.94$, $\rho_2 > 0.85$, Wilks $\Lambda_0 < 0.05$, exact `sklearn.CCA` parity `4.61e-15` |
| `examples/metabolomics_opls_drift.csv` | $n=36, p=20, m=1$ | Metabolomics orthogonal batch-drift `OPLS(1+2)`: isolates orthogonal drift, achieves $R^2_Y > 0.98$, matches `PLSRegression(3)` to `3.55e-15`, flags all 4 biomarkers on S-Plot |
| `examples/cocktail_party_mixed.csv` | $n=600, p=3$ (`V`) | Mixed sinusoid + sawtooth + ECG pulse: Parallel `LogCosh` `Amari = 0.00538`, correlations `> 0.999`, `sklearn.FastICA` parity `6.22e-15` |
| `examples/reactor_train.csv` | $n=40, p=8$ sensors | In-control chemical reactor training batches (3 PCs explain `99.89%` variance; Phase II $T^2$ & JM SPE UCLs match SciPy to `5.33e-14`) |
| `examples/reactor_monitor.csv` | $n=12, p=8$ sensors | 6 normal batches + 3 $T^2$ load-shift alarms + 3 SPE sensor faults pinpointing `catalyst_conc` (#5) and `cooling_valve` (#7) |

---

## 6. Node.js CLI Reference (`tools/pls.cjs`)

All 15 JSON/report subcommands emit `"schema": "moonbit.pls.v1"`, enforce a **`16 MiB` (`16,777,216` B)** input ceiling, accept **UTF-8 (optional BOM)**, **UTF-16 LE BOM (`FF FE`)**, and **UTF-16 BE BOM (`FE FF`)**, and support crash-safe `--out <file> --exclusive` atomic publishing.

| Exit Code | Meaning |
| ---: | --- |
| **`0`** | Success / audit certified / permutation validated / snapshot `diff` passed |
| **`2`** | Usage error, file I/O error, input `> 16 MiB`, invalid UTF-8/UTF-16 encoding, `--exclusive` collision, or CSV/parameter validation error |
| **`3`** | Audit certification failed, permutation test failed non-overfit criterion, or snapshot `diff` exceeded tolerance |

### Runnable CLI Commands

```bash
# 1. Wide NIR spectral calibration (SIMPLS & NIPALS) + atomic snapshot export
node tools/pls.cjs pls-simpls -a 4 examples/nir_wide_calibration.csv --out baseline.json --exclusive
node tools/pls.cjs pls-nipals -a 3 --dataset pls1_calib

# 2. Multi-analyte 3-response NIR PLS2 & physical unit twin invariance (mabs + ug/L)
node tools/pls.cjs pls-simpls -a 4 examples/nir_multi_analyte_3y.csv
node tools/pls.cjs pls-simpls -a 3 examples/nir_unit_twin_mabs_ugl.csv

# 3. PLS-DA classification & binary ROC-AUC
node tools/pls.cjs pls-da -a 3 examples/spectral_cultivars_plsda.csv
node tools/pls.cjs pls-da -a 2 --dataset binary_adulteration

# 4. Classic & ridge-regularized CCA, PLSSVD, and OPLS + S-Plot SVG
node tools/pls.cjs cca -a 3 examples/multiblock_biometrics_cca.csv
node tools/pls.cjs cca -a 2 --reg-x 0.25 --reg-y 0.05 examples/nir_wide_calibration.csv
node tools/pls.cjs pls-svd -a 2 --dataset multiblock_cca
node tools/pls.cjs opls --n-ortho 2 examples/metabolomics_opls_drift.csv
node tools/pls.cjs render-svg --svg-mode opls --n-ortho 2 examples/metabolomics_opls_drift.csv --out opls_splot.svg

# 5. ASTM E1655 leverage/SPE outlier diagnostics & Eriksson Y-scrambling permutation test
node tools/pls.cjs pls-diag -a 4 examples/nir_wide_calibration.csv
node tools/pls.cjs perm-test -a 4 --permutations 25 --folds 5 --seed 2026 examples/nir_wide_calibration.csv

# 6. Cross-validation, FastICA, PCA-MSP, CI audit & snapshot diff gates
node tools/pls.cjs cv --algo simpls --max-components 6 --folds 5 --seed 2026 examples/nir_wide_calibration.csv
node tools/pls.cjs fastica --algo parallel --contrast logcosh --seed 42 examples/cocktail_party_mixed.csv
node tools/pls.cjs pca-msp -a 3 --monitor examples/reactor_monitor.csv examples/reactor_train.csv
node tools/pls.cjs audit --mode cca -a 3 --dataset multiblock_cca
node tools/pls.cjs audit --mode opls -a 2 --dataset metabolomics_opls
node tools/pls.cjs diff --tol 1e-4 --tol-vip 1e-4 baseline.json candidate.json
node tools/pls.cjs render-html --out chemometrics_report.html --exclusive
```

---

## 7. Independent Oracle Accuracy & 3-Backend Release Performance

Verified locally on **`moonc v1.0.0-rc3+59b6157b9`**, Node.js `v24.18.0`, Python `3.13.9`, NumPy `2.5.1`, SciPy `1.18.1`, and `scikit-learn 1.10.0` (full breakdown in [VALIDATION.md](VALIDATION.md)):

| Verification Gate | Result |
| --- | --- |
| MoonBit Debug Test Suite (`js` / `wasm-gc` / `native`, `--deny-warn`) | **77 / 77 PASS** on all 3 backends (incl. 8 `README.mbt.md` doc-tests & 6 P0-5 tamper audits) |
| MoonBit `--release` Test Suite (`js` / `wasm-gc` / `native`, `--release --deny-warn`) | **77 / 77 PASS** on all 3 backends (total **462** debug + release test passes) |
| Independent NumPy/SciPy Oracle (`verification/verify_oracle.py`, 18 scenarios) | **18 / 18 PASS** — overall max error **`8.171e-14`** (`1.665e-16` ~ `8.171e-14`) |
| Upstream `scikit-learn` Direct Cross-Verifier (`verification/verify_sklearn.py`, 10 checks) | **10 / 10 PASS** — max abs error **`5.684e-14`** (`PLSRegression`, `PLSCanonical`, `PLSSVD`, `CCA`, `OPLS`, `FastICA`, `sklearn.metrics`) |
| 3-Backend Cross-Parity (`js` vs `wasm-gc` vs `native`, all 18 scenarios) | Max drift **`5.173e-12`** (Bartlett $\chi^2 \approx 304$, relative `1.7e-14`) |
| Node.js CLI Subprocess Contract Suite (`tools/ci-consumers.py`) | **46 / 46 PASS** |
| Mooncakes Package Archive & Mutant Gate (`tools/ci-package.py`) | Real zip verified (excl. `verification/`) + **10 / 10 adversarial mutants rejected** |
| Standalone External Consumer (`tools/ci-public-consumer.py`) | **PASS** across `js`, `wasm-gc`, and `native` (identical SHA-256) |

### 3-Backend Release Benchmark (`tools/bench_perf.py`, 18 scenarios, median of 5 runs)

| Backend | Runtime | Median (ms) | Min (ms) | Max (ms) |
| --- | --- | ---: | ---: | ---: |
| **Native** | Compiled Release executable | **45.27** | 44.27 | 51.53 |
| **Wasm-GC** | `moonrun` Release `.wasm` | **118.26** | 116.94 | 119.27 |
| **JavaScript** | Node.js `v24.18.0` Release `.js` | **216.39** | 212.08 | 230.47 |

---

## 8. Build, Test & Local CI Commands (`moonc >= 1.0.0-rc3`)

```bash
python tools/check-moonc-version.py
moon fmt --check
moon info --target wasm-gc && git diff --exit-code -- '*.mbti'
moon check --target all --deny-warn
moon test --target js --deny-warn
moon test --target wasm-gc --deny-warn
moon test --target native --deny-warn
moon test --target js --release --deny-warn
moon test --target wasm-gc --release --deny-warn
moon test --target native --release --deny-warn
moon build --target js --release --deny-warn
moon build --target wasm-gc --release --deny-warn
moon build --target native --release --deny-warn
moon package --list && python tools/ci-package.py
python tools/ci-consumers.py
python tools/ci-public-consumer.py
python verification/verify_oracle.py
python verification/verify_sklearn.py
python tools/bench_perf.py
```

---

## 9. Scope Boundaries (In-Spec vs. Out-of-Spec Non-Goals)

- **In-Spec Core Scope (100% implemented & verified)**: Pure MoonBit dense linear algebra (SVD, Jacobi eigen, LU, Cholesky, $F$/normal/$\chi^2$ quantiles), scaling & physical unit normalization, NIPALS & SIMPLS (`PLS1`/`PLS2`), VIP, leak-free $K$-fold/LOO CV, `PLS-DA` (binary & multi-class metrics + exact ROC-AUC), `PLSSVD`, symmetric `PLSCanonical`, classic & ridge-regularized `CCA` (Wilks' $\Lambda$, Bartlett $\chi^2$), Trygg & Wold `OPLS` + Wiklund S-Plot, ASTM E1655 leverage/SPE/residual diagnostics, Eriksson $Y$-scrambling permutation validation, Parallel & Deflationary FastICA (`LogCosh`/`Exp`/`Cube`), PCA Hotelling $T^2$ & Jackson-Mudholkar SPE monitoring with Westerhuis fault contributions, UTF-8/UTF-16 LE/BE BOM fail-closed CSV parser, tamper-resistant SHA-256 audit certificates, snapshot diff gate, offline SVG/HTML reporting, and Node CLI.
- **Out-of-Spec Non-Goals**: Deep-learning nonlinear autoencoders, Kernel-PLS/Kernel-PCA, sparse $\ell_1$ SPLS solvers, proprietary binary instrument containers (JCAMP-DX/SPC/OPUS — compose with `zbhzs1/moonjcamp` & `Qjoy127/moonspectralprep`), GPU/CUDA kernels, desktop GUIs, or Python `scikit-learn` estimator wrappers.

---

## 10. Documentation, Provenance & Licensing

- Executable MoonBit API guide (`mbt check`): [README.mbt.md](README.mbt.md)
- Detailed validation, oracle & benchmark report: [VALIDATION.md](VALIDATION.md)
- Concise 1-page hackathon proposal: [PROPOSAL.md](PROPOSAL.md)
- Three-tier legal provenance & fixture classification: [SOURCES.md](SOURCES.md)
- Verbatim OSI Apache-2.0 license (`SHA-256: cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`) and verbatim upstream `scikit-learn` BSD-3-Clause attribution: [LICENSE](LICENSE), [NOTICE](NOTICE)
