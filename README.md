# MoonBit PLS (`sheena325/pls`)

**Clean-room pure MoonBit port & multivariate chemometrics, discriminant analysis, blind-source-separation, and statistical process monitoring library** aligned with **`scikit-learn`** (`cross_decomposition.PLSRegression`, `decomposition.FastICA`, and `sklearn.metrics`, BSD-3-Clause) and peer-reviewed chemometrics literature (de Jong 1993 SIMPLS, Wold et al. 2001 NIPALS, Chong & Jun 2005 VIP, Hyvärinen & Oja 2000 FastICA, Jackson & Mudholkar 1979 SPE/$Q$, Westerhuis et al. 2000 Fault Contributions).

- **100% Pure MoonBit 1.0**: Zero third-party runtime dependencies (only `moonbitlang/core`), zero C/Rust/Python FFI, and **0** `unwrap()` / `panic()` / `abort()` / `todo()` / bare `Err(_) => ()` / `_ => ()` wildcards across all non-test `.mbt` files.
- **3-Backend Native Support**: Tested and release-built across JavaScript (`js`), WebAssembly GC (`wasm-gc`), and Native (`native`) under `moonc >= 1.0.0-rc1` (verified on **`moonc v1.0.0-rc3+59b6157b9`**).
- **Machine-Precision Independent Verification**: **60 / 60** MoonBit tests × 3 backends (`--deny-warn`, incl. 6 executable `README.mbt.md` doc-tests and P0-5 tamper-detection negative-control audits) + **14 / 14** independent Python + NumPy/SciPy oracle scenarios with overall max absolute error **`5.329e-14`** and 3-backend drift **`3.553e-14`**.
- **Production Fail-Closed I/O & Visualization**: Pure-MoonBit UTF-8 / UTF-16 LE BOM / UTF-16 BE BOM bytes decoder (`decode_text_bytes`, `parse_csv_bytes`, `parse_pls_da_csv_bytes`), 1-based line diagnostics, physical unit normalization (`ABS`/`MABS`/`V`/`MV`/`UV` & `G_L`/`MG_L`/`UG_L`/`PPM`/`PCT`), 16 MiB CLI input guard, atomic `--out --exclusive` hard-link publishing, and zero-dependency offline **SVG** & **HTML5** chemometrics audit reporting.

> **Live on `mooncakes.io`**: Install with `moon add sheena325/pls@0.1.0` ([mooncakes.io/docs/sheena325/pls](https://mooncakes.io/docs/sheena325/pls)) · Public repo: [github.com/sheena325/moonbit-pls](https://github.com/sheena325/moonbit-pls) · Verified green CI ([Run `52338695507`](https://github.com/sheena325/moonbit-pls/actions/runs/52338695507), direct `scikit-learn` cross-verification `max_err = 2.132e-14`).

---

## 1. Ecosystem Pipeline & Adjacent-Package Positioning

`sheena325/pls` is designed to compose cleanly with existing laboratory spectroscopy and statistics packages in the MoonBit ecosystem (verified via full 4,936-package `mooncakes.io` + live GitHub `language:MoonBit` concept audit on **2026-12-28**):

```text
Instrument JCAMP-DX spectra (zbhzs1/moonjcamp@0.4.0)
  --> Baseline & scatter correction (Qjoy127/moonspectralprep@0.3.5)
    --> Wide-matrix SIMPLS/NIPALS calibration, VIP band selection,
        PLS-DA classification, K-fold/LOO CV, FastICA unmixing,
        PCA Hotelling T^2 / SPE fault monitoring & offline HTML audit (sheena325/pls)
```

| Adjacent Mooncakes Package | Focus | How `sheena325/pls` Complements It |
| --- | --- | --- |
| `zbhzs1/moonjcamp@0.4.0` | JCAMP-DX spectroscopy container reader | Direct upstream data source feeding raw FT-IR/NIR/NMR spectra into `sheena325/pls` |
| `Qjoy127/moonspectralprep@0.3.5` | Spectral baseline removal & SNV/MSC scatter correction | Direct upstream preprocessor producing clean wide spectra ($p \gg n$) for `sheena325/pls` SIMPLS/NIPALS, `PLS-DA`, and VIP wavelength selection |
| `moonbitstack/moonstat@0.2.4` | Univariate/descriptive statistics & hypothesis testing | Standard OLS fails on singular wide matrices ($p > n$); `sheena325/pls` supplies latent-variable calibration, blind source separation, and multivariate process control |
| `Quietcatalpa/regdiag@0.4.0` | Full-rank OLS/WLS/GLM regression diagnostics | Targets full-rank design matrices ($n > p$); `sheena325/pls` handles rank-deficient collinear wide matrices, multi-response `PLS2`/`PLS-DA`, FastICA, and PCA-MSP |

---

## 2. Repository Architecture & Module Map

| Path | Responsibility |
| --- | --- |
| `types.mbt` | Structured `PlsError` (with 1-based line numbers), validated row-major `Matrix`, enums (`ScalingMode`, `PlsAlgorithm`, `CvStrategy`, `FastIcaAlgorithm`, `FastIcaContrast`), `DatasetTable`, `LabeledDatasetTable`, `format_fixed`, `escape_xml`, clean-room NIST FIPS 180-4 `sha256_hex` |
| `linalg.mbt` | Dense matrix ops, pivoted LU (`LuFactor`, `mat_inverse`), Cholesky (`cholesky_lower`, `cholesky_solve_vec`), symmetric cyclic Jacobi eigendecomposition (`symmetric_eigen`), one-sided Hestenes-Jacobi thin SVD (`thin_svd` for both tall $n \ge p$ and wide $p > n$ without squaring condition numbers), SplitMix64 PRNG, Lanczos `lgamma`, modified Lentz regularized incomplete beta `f_dist_quantile`, and refined Acklam `normal_quantile` (`< 1e-11` vs SciPy) |
| `preprocess.mbt` | `fit_scaler` (`MeanCenter`, `AutoScale` with `ddof=1`, `Pareto`), `transform_matrix`, `inverse_transform_matrix`, and fail-closed physical unit parsers (`parse_x_unit`, `parse_y_unit`) |
| `pls.mbt` | Wold NIPALS (`fit_pls_nipals`, `PLS1` & `PLS2`, regression-mode deflation aligned with `scikit-learn` `PLSRegression`), de Jong (1993) SIMPLS (`fit_pls_simpls`, two-pass MGS orthonormal $X$-scores $T^T T = I$, exact `PLS1` equivalence to NIPALS `< 1e-11`), cancellation-free `PlsModel::predict`, `transform_x`, VIP scores ($\frac{1}{p}\sum \text{VIP}_j^2 = 1$), deterministic leak-free $K$-fold & Leave-One-Out `cross_validate_pls` |
| `pls_da.mbt` | Partial Least Squares Discriminant Analysis (`fit_pls_da`, `predict_pls_da`, `evaluate_pls_da`) over canonical Unicode-lexicographic sorted class labels: $K \times K$ confusion matrix, accuracy, macro-F1, per-class sensitivity/specificity/precision/F1, exact Mann-Whitney binary ROC-AUC with mid-rank tie handling, and macro One-vs-Rest ROC-AUC |
| `fastica.mbt` | SVD/PCA unit-variance whitening ($\frac{1}{n} Z^T Z = I$), symmetric decorrelation $(W W^T)^{-1/2} W$, Parallel & Deflationary schedules, all 3 contrast functions (`LogCosh(alpha)`, `Exp`, `Cube`), deterministic SplitMix64 or custom `w_init`, `transform`, `inverse_transform`, `amari_error`, and `source_recovery_correlations` |
| `pca_msp.mbt` | PCA Multivariate Statistical Process Monitoring (`fit_pca_msp`, `PcaMspModel::monitor`): exact Phase I & Phase II Hotelling $T^2$ 95%/99% UCLs ($F$-distribution), Jackson-Mudholkar (1979) SPE/$Q$-Residual 95%/99% UCLs, 3-state `Normal`/`Warning`/`Alarm` status, and exact non-negative Westerhuis variable fault contributions |
| `parser.mbt` | Pure-MoonBit strict `decode_text_bytes` (UTF-8 + optional BOM, UTF-16 LE BOM `FF FE`, UTF-16 BE BOM `FE FF`, rejecting invalid UTF-8, overlong encodings, odd-length UTF-16, and lone surrogates), fail-closed `parse_dataset_csv`, `parse_csv_bytes`, `parse_pls_da_csv`, `parse_pls_da_csv_bytes`, and round-trip CSV formatters |
| `audit.mbt` | Independent mathematical integrity certificates (`audit_pls`, `audit_fastica`, `audit_pca_msp`) verifying orthogonality, PLS1 equivalence, VIP normalization, whitening, unmixing, reconstruction, Pythagorean variance decomposition, and Westerhuis contribution sums + CI snapshot regression gate (`diff_pls_snapshots`) |
| `datasets.mbt` | 8 deterministic Tier-1 synthetic chemometrics, `PLS-DA`, blind-source-separation, and industrial reactor benchmarks (`nir_wide`, `nir_3y`, `pls1_calib`, `cocktail_ica`, `reactor_train`, `reactor_monitor`, `spectral_cultivars`, `binary_adulteration`) |
| `viz.mbt` | Pure MoonBit XML-escaped offline SVG generators (`render_pls_svg`, `render_pca_msp_svg`, `render_fastica_svg`) and single-file zero-CDN HTML5 audit report (`render_chemometrics_html_report`) |
| `js/` & `tools/pls.cjs` | CommonJS foreign-library export (`#export_name`) and zero-dependency Node.js CLI (`schema: "moonbit.pls.v1"`, 16 MiB size cap, UTF-8/UTF-16 LE/BE BOM, `--stdin`/`-`, atomic `--out --exclusive`, deterministic exit codes `0`/`2`/`3`) |
| `cmd/*` & `examples/` | 4 runnable MoonBit executables (`cmd/main`, `cmd/audit_suite`, `cmd/render_svg`, `cmd/render_html`), 7 real-world CSV fixtures in `examples/`, and standalone external consumer `examples/public_consumer/` |
| `verification/` | Strictly offline independent NumPy/SciPy oracle (`verification/verify_oracle.py`, 14 scenarios + 3-backend parity + LICENSE SHA-256) and direct `scikit-learn` cross-verifier (`verification/verify_sklearn.py`) |

---

## 3. Pure MoonBit API Quickstart

Executable documentation tests covering every workflow below live in [README.mbt.md](README.mbt.md) and are automatically compiled and executed by `moon test` across JS, Wasm-GC, and Native.

### 3.1 Wide NIR Spectral Calibration (`p > n`), VIP Selection & K-Fold CV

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
    // Independently verifies ||T^T T - I||_inf < 1e-11 and |(1/p) sum VIP^2 - 1| < 1e-11
    match (model, cv) {
      (Ok(m), Ok(cv_res)) => {
        let _cert = @pls.audit_pls(ds.x, y, m, cv_opt=Some(cv_res))
      }
      _ => ()
    }
  }
  None => ()
}
```

### 3.2 `PLS-DA` Multi-Class / Binary Classification & UTF-16 LE/BE Bytes Parsing

```moonbit
// Pure-MoonBit strict bytes decoder supports UTF-8 BOM, UTF-16 LE BOM, and UTF-16 BE BOM
let parsed = @pls.parse_pls_da_csv_bytes(raw_csv_bytes)
match parsed {
  Ok(tbl) =>
    match @pls.fit_pls_da(tbl.x, tbl.labels, 3, algorithm=Simpls, scaling=AutoScale) {
      Ok(da_model) => {
        let _pred = @pls.predict_pls_da(da_model, tbl.x)
        let _eval = @pls.evaluate_pls_da(da_model, tbl.x, tbl.labels)
        // Returns confusion_matrix, accuracy, macro_f1, per_class_sensitivity/specificity,
        // binary_roc_auc (K=2), and macro_ovr_roc_auc
      }
      Err(_) => ()
    }
  Err(_) => ()
}
```

### 3.3 FastICA Blind Source Separation (Parallel & Deflation, 3 Contrasts)

```moonbit
let bundle = @pls.cocktail_party_ica_dataset() // n = 600, p = 3 channels
let cfg = @pls.FastIcaConfig::default(
  3,
  algorithm=Parallel,      // or Deflation
  contrast=LogCosh(1.0),   // or Exp, or Cube
  seed=42UL,               // deterministic SplitMix64 across JS / Wasm-GC / Native
)
match @pls.fit_fastica(bundle.mixed.x, cfg) {
  Ok(ica) => {
    let _amari = @pls.amari_error(ica.unmixing, bundle.true_mixing)
    let _cert = @pls.audit_fastica(bundle.mixed.x, ica)
  }
  Err(_) => ()
}
```

### 3.4 PCA Multivariate Statistical Process Monitoring (Hotelling $T^2$ & SPE/Q-Residual)

```moonbit
let reactor = @pls.reactor_msp_dataset() // 40 train batches, 12 monitored batches, 8 sensors
match @pls.fit_pca_msp(reactor.train.x, 3, scaling=AutoScale) {
  Ok(pca) => {
    let _mon = pca.monitor(reactor.monitor.x, use_phase2_limits=true)
    // Exact Phase II T^2 UCLs (scipy.stats.f.ppf), Jackson-Mudholkar SPE UCLs,
    // and non-negative Westerhuis per-sensor fault contributions
    let _cert = @pls.audit_pca_msp(reactor.train.x, pca)
  }
  Err(_) => ()
}
```

---

## 4. Built-in Benchmarks & 7 Example Fixtures (`examples/`)

| Fixture File | Shape & Domain | Verified Highlights |
| --- | --- | --- |
| `examples/nir_wide_calibration.csv` | $n=28, p=40, m=2$ (`ABS`, `G_L`) | Wide NIR ($p > n$): SIMPLS $A=4$ gives $R^2_Y = 0.9950$, $\text{RMSEC} = 0.2483$, $\|T^T T - I\|_\infty = 2.22 \times 10^{-16}$, 5-fold $Q^2 = 0.9924$ |
| `examples/nir_multi_analyte_3y.csv` | $n=36, p=32, m=3$ (`ABS`, `G_L`) | Multi-analyte Moisture/Protein/Fat `PLS2`: $R^2_Y = 0.9977$ (`[0.9979, 0.9979, 0.9969]`), $\text{RMSEC} = 0.1684$ |
| `examples/nir_unit_twin_mabs_ugl.csv` | $n=24, p=12, m=1$ (`mabs`, `ug/L`) | 1,000× $X$ / 1,000,000× $Y$ unit-scaled twin of `pls1_calib`: matches canonical SI `ABS`/`G_L` to `< 1e-12` with identical SHA-256 fingerprint |
| `examples/spectral_cultivars_plsda.csv` | $n=36, p=18$, 3 classes (`ABS`) | 3-class coffee cultivar `PLS-DA` (`Arabica`, `Liberica`, `Robusta`): `accuracy = 1.0`, `macro_f1 = 1.0`, `macro_ovr_roc_auc = 1.0` |
| `examples/cocktail_party_mixed.csv` | $n=600, p=3$ (`V`) | Mixed sinusoid + sawtooth + super-Gaussian ECG pulse: Parallel `LogCosh` converges in 5 iters, `Amari = 0.00538`, correlations `> 0.999` |
| `examples/reactor_train.csv` | $n=40, p=8$ sensors | In-control chemical reactor training batches (3 PCs explain `99.89%` variance; $T^2$ Phase II $\text{UCL}_{95/99} = 9.27 / 14.13$, SPE $\text{UCL}_{95/99} = 0.0200 / 0.0279$) |
| `examples/reactor_monitor.csv` | $n=12, p=8$ sensors | 6 normal batches + 3 $T^2$ load-shift alarms + 3 SPE sensor faults pinpointing `catalyst_conc` (#5) and `cooling_valve` (#7) |

---

## 5. Node.js CLI Reference (`tools/pls.cjs`)

All JSON commands emit `"schema": "moonbit.pls.v1"`. Input reads enforce a strict **`16 MiB` (`16,777,216` B)** ceiling and accept **UTF-8 (optional BOM)**, **UTF-16 LE BOM (`FF FE`)**, and **UTF-16 BE BOM (`FE FF`)**. Use `--out <file> --exclusive` for crash-safe atomic publishing (sibling temp file + `fsync` + `link`, refusing overwrite with exit code `2`).

| Exit Code | Meaning |
| ---: | --- |
| **`0`** | Success / audit certificate `certified = true` / snapshot `diff` passed |
| **`2`** | Usage error, file I/O error, input `> 16 MiB`, invalid UTF-8/UTF-16 encoding, `--exclusive` collision, or CSV/directive validation error |
| **`3`** | Audit certification failed (`certified = false`) or snapshot `diff` exceeded metric/VIP/ranking tolerance |

### Runnable CLI Commands

```bash
# 1. Wide NIR spectral calibration (SIMPLS & NIPALS) + atomic snapshot export
node tools/pls.cjs pls-simpls -a 4 examples/nir_wide_calibration.csv --out baseline.json --exclusive
node tools/pls.cjs pls-nipals -a 3 --dataset pls1_calib

# 2. Multi-analyte 3-response NIR PLS2 & physical unit twin invariance (mabs + ug/L)
node tools/pls.cjs pls-simpls -a 4 examples/nir_multi_analyte_3y.csv
node tools/pls.cjs pls-simpls -a 3 examples/nir_unit_twin_mabs_ugl.csv

# 3. PLS-DA 3-class cultivar classification & binary adulteration ROC-AUC
node tools/pls.cjs pls-da -a 3 examples/spectral_cultivars_plsda.csv
node tools/pls.cjs pls-da -a 2 --dataset binary_adulteration

# 4. Leak-free K-fold and Leave-One-Out cross-validation
node tools/pls.cjs cv --algo simpls --max-components 6 --folds 5 --seed 2026 examples/nir_wide_calibration.csv
node tools/pls.cjs cv --algo nipals --max-components 4 --loo --dataset pls1_calib

# 5. FastICA blind source separation (Parallel/Deflation x LogCosh/Exp/Cube)
node tools/pls.cjs fastica --algo parallel --contrast logcosh --seed 42 examples/cocktail_party_mixed.csv
node tools/pls.cjs fastica --algo deflation --contrast exp --dataset cocktail_ica

# 6. PCA-MSP industrial reactor monitoring & Westerhuis sensor fault localization
node tools/pls.cjs pca-msp -a 3 --monitor examples/reactor_monitor.csv examples/reactor_train.csv

# 7. CI audit & snapshot regression gates (exit 0 pass / exit 3 fail)
node tools/pls.cjs audit --mode pls-simpls -a 4 --min-q2 0.98 examples/nir_wide_calibration.csv
node tools/pls.cjs diff --tol 1e-4 --tol-vip 1e-4 baseline.json candidate.json

# 8. Pure MoonBit offline SVG charts (pls / pca / fastica) & single-file HTML5 report
node tools/pls.cjs render-svg --svg-mode pls -a 4 examples/nir_wide_calibration.csv --out pls_vip.svg
node tools/pls.cjs render-svg --svg-mode pca -a 3 --monitor examples/reactor_monitor.csv examples/reactor_train.csv --out pca_spc.svg
node tools/pls.cjs render-svg --svg-mode fastica examples/cocktail_party_mixed.csv --out fastica.svg
node tools/pls.cjs render-html --out chemometrics_report.html --exclusive
```

---

## 6. Independent Oracle Accuracy & 3-Backend Release Performance

Verified locally on **`moonc v1.0.0-rc3+59b6157b9`**, Node.js `v24.18.0`, Python `3.13.9`, NumPy `2.5.1`, and SciPy `1.18.1` (full per-scenario breakdown in [VALIDATION.md](VALIDATION.md)):

| Verification Gate | Result |
| --- | --- |
| MoonBit Test Suite (`js` / `wasm-gc` / `native`, `--deny-warn`) | **60 / 60 PASS** on all 3 backends (incl. 6 `README.mbt.md` doc-tests & 4 P0-5 tamper audits) |
| Independent NumPy/SciPy Oracle (`verification/verify_oracle.py`, 14 scenarios) | **14 / 14 PASS** — overall max abs error **`5.329e-14`** (`1.665e-16` ~ `5.329e-14`) |
| 3-Backend Cross-Parity (`js` vs `wasm-gc` vs `native`, all 14 scenarios) | Max floating-point drift **`3.553e-14`** |
| Upstream `scikit-learn` Direct Cross-Verifier (`verification/verify_sklearn.py`) | **6 / 6 PASS** in CI Run [`52338695507`](https://github.com/sheena325/moonbit-pls/actions/runs/52338695507) — max abs error **`2.132e-14`** (`PLSRegression`, `FastICA`, `sklearn.metrics`) |
| Node.js CLI Subprocess Contract Suite (`tools/ci-consumers.py`) | **37 / 37 PASS** |
| Mooncakes Package Archive & Mutant Gate (`tools/ci-package.py`) | Real zip verified + **9 / 9 adversarial mutants rejected** |
| Standalone External Consumer (`tools/ci-public-consumer.py`) | **PASS** across `js`, `wasm-gc`, and `native` (identical SHA-256) |

### 3-Backend Release Benchmark (`tools/bench_perf.py`, 14 scenarios, median of 5 runs)

| Backend | Runtime | Median (ms) | Min (ms) | Max (ms) |
| --- | --- | ---: | ---: | ---: |
| **Native** | Compiled Release executable | **22.58** | 21.58 | 23.06 |
| **Wasm-GC** | `moonrun` Release `.wasm` | **77.93** | 77.19 | 79.02 |
| **JavaScript** | Node.js `v24.18.0` Release `.js` | **141.67** | 137.55 | 143.65 |

---

## 7. Build, Test & Local CI Commands

```bash
python tools/check-moonc-version.py
moon fmt --check
moon info --target wasm-gc && git diff --exit-code -- '*.mbti'
moon check --target all --deny-warn
moon test --target js --deny-warn
moon test --target wasm-gc --deny-warn
moon test --target native --deny-warn
moon build --target js --release --deny-warn
moon build --target wasm-gc --release --deny-warn
moon build --target native --release --deny-warn
moon package --list && python tools/ci-package.py
python tools/ci-consumers.py
python tools/ci-public-consumer.py
python verification/verify_oracle.py
python tools/bench_perf.py
```

---

## 8. Scope Boundaries (In-Spec vs. Out-of-Spec Non-Goals)

- **In-Spec Core Scope (100% implemented & verified)**: Pure MoonBit dense linear algebra (SVD, Jacobi eigen, LU, Cholesky, $F$/normal quantiles), scaling & physical unit normalization, NIPALS & SIMPLS (`PLS1`/`PLS2`), VIP, leak-free $K$-fold/LOO CV, `PLS-DA` (binary & multi-class metrics + exact ROC-AUC), Parallel & Deflationary FastICA (`LogCosh`/`Exp`/`Cube`), PCA Hotelling $T^2$ & Jackson-Mudholkar SPE monitoring with Westerhuis fault contributions, UTF-8/UTF-16 LE/BE BOM fail-closed CSV parser, tamper-resistant SHA-256 audit certificates, snapshot diff gate, offline SVG/HTML reporting, and Node CLI.
- **Out-of-Spec Non-Goals**: Deep-learning nonlinear autoencoders, Kernel-PLS/Kernel-PCA, sparse $\ell_1$ SPLS solvers, proprietary binary instrument containers (JCAMP-DX/SPC/OPUS — compose with `zbhzs1/moonjcamp` & `Qjoy127/moonspectralprep`), GPU/CUDA kernels, desktop GUIs, or Python `scikit-learn` estimator wrappers.

---

## 9. Documentation, Provenance & Licensing

- Executable MoonBit API guide (`mbt check`): [README.mbt.md](README.mbt.md)
- Detailed validation, oracle & benchmark report: [VALIDATION.md](VALIDATION.md)
- Complete 8-section hackathon proposal: [PROPOSAL.md](PROPOSAL.md)
- Three-tier legal provenance & fixture classification: [SOURCES.md](SOURCES.md)
- Verbatim OSI Apache-2.0 license (`SHA-256: cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`) and verbatim upstream `scikit-learn` BSD-3-Clause attribution: [LICENSE](LICENSE), [NOTICE](NOTICE)
