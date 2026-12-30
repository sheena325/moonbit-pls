# Validation, Independent Oracle & Benchmark Report (`VALIDATION.md`)

All verification gates below were executed locally on **`moonc v1.0.0-rc3+59b6157b9`** (`moon 0.1.20261218`), Node.js `v24.18.0`, and Python `3.13.9` (`numpy 2.5.1`, `scipy 1.18.1`, `scikit-learn 1.10.0`), and are enforced continuously in [.github/workflows/ci.yml](.github/workflows/ci.yml).

---

## 1. Compiler, Format, Interface & 3-Backend Test Summary

| Check | Command | Measured Result |
| --- | --- | --- |
| Minimum compiler floor (`>= 1.0.0-rc3`) | `python tools/check-moonc-version.py` | **PASS** (`moonc 1.0.0-rc3 >= 1.0.0-rc3`) |
| Code formatting | `moon fmt --check` | **PASS** (0 diffs) |
| Public API snapshot (`.mbti`) | `moon info --target wasm-gc` | **PASS** (`// Generated file, DON'T EDIT IT`) |
| All-target warning-free check | `moon check --target all --deny-warn` | **PASS** (0 warnings, 0 errors) |
| JavaScript debug test suite | `moon test --target js --deny-warn` | **77 / 77 PASS** |
| Wasm-GC debug test suite | `moon test --target wasm-gc --deny-warn` | **77 / 77 PASS** |
| Native debug test suite | `moon test --target native --deny-warn` | **77 / 77 PASS** |
| JavaScript `--release` test suite | `moon test --target js --release --deny-warn` | **77 / 77 PASS** |
| Wasm-GC `--release` test suite | `moon test --target wasm-gc --release --deny-warn` | **77 / 77 PASS** |
| Native `--release` test suite | `moon test --target native --release --deny-warn` | **77 / 77 PASS** |
| Non-test static safety audit | Static regex scan across all non-test `.mbt` files | **0** `unwrap()`, **0** `panic()`, **0** `abort()`, **0** `todo()`, **0** `Err(_)`, **0** wildcard `_ => ()` |

### Test Breakdown (77 Total Tests × 3 Backends × Debug & Release = 462 Test Passes)

- `invariants_wbtest.mbt` (**6 tests**): Pivoted LU + inverse + singular fail-closed, Cholesky SPD + non-SPD fail-closed, symmetric cyclic Jacobi eigendecomposition, one-sided Hestenes-Jacobi thin SVD on tall & wide matrices, exact $F(3, 37)$ and standard normal quantiles vs SciPy, FIPS 180-4 SHA-256 NIST vectors & SplitMix64 determinism.
- `pls_test.mbt` (**9 tests**): PLS1 SIMPLS-vs-NIPALS exact equivalence across `AutoScale`/`MeanCenter`/`Pareto`, wide NIR ($p=40 > n=28$) SIMPLS orthonormal scores, wide NIR NIPALS + VIP active absorption band recovery, multiplicative & full affine `AutoScale` feature invariance, deterministic K-fold CV, Leave-One-Out CV SIMPLS/NIPALS equivalence, `transform_x` & shape fail-closed checks, audit quality-gate rejection, and snapshot `diff_pls_snapshots` regression gate.
- `fastica_test.mbt` (**7 tests**): Parallel `LogCosh` cocktail-party/ECG separation (`Amari = 0.00538`, correlations `> 0.999`), Deflationary `LogCosh`, `Exp` contrast (Parallel & Deflation), `Cube` contrast (Parallel & Deflation), reduced-rank ICA ($c = 2 < p = 3$) `transform`/`inverse_transform`, explicit `w_init` bit-exact reproducibility, and fail-closed collinear/parameter rejection.
- `pca_msp_test.mbt` (**6 tests**): Reactor PCA-MSP calibration & Pythagorean variance decomposition (`2.55e-15`), online 12-batch monitoring (6 normal, 3 Hotelling $T^2$ load shifts, 3 SPE sensor faults), Westerhuis exact additive fault contributions pinpointing `catalyst_conc` (#5) and `cooling_valve` (#7), `AutoScale` engineering-unit invariance, full-rank zero-residual PCA edge case, and fail-closed parameter validation.
- `parser_viz_test.mbt` (**7 tests**): Physical unit invariance (`ABS`/`G_L` LF vs `MABS`/`MG_L` UTF-8 BOM + CRLF -> `8.88e-16` drift, identical SHA-256), Fortran `D`-exponents & `# Y_COLS:`, fail-closed unknown semantic directives (`# MODE:`, `# X_UNIT: PARSEC`, `# UNIT`), fail-closed `NaN`/`Inf`/ragged/empty CSV with 1-based line numbers, offline SVG generators, XML-escaped zero-CDN HTML5 report, and 10-dataset catalog lookup.
- `adversarial_plsda_test.mbt` (**19 tests**): Pure-MoonBit UTF-16 LE BOM + CRLF & UTF-16 BE BOM + CRLF bytes invariance (`< 1e-14`) across PLS, FastICA, and PCA-MSP; UTF-8 BOM multi-byte Unicode & UTF-16 surrogate pair round-trip; fail-closed invalid UTF-8 and truncated/unpaired UTF-16 rejection; physical unit twin invariance (`ABS`/`G_L` vs `mabs`/`mg/L` vs `mabs`/`ug/L`, `< 1e-12`, identical SHA-256); 3-response `PLS2` NIR calibration; 3-class cultivar & binary adulteration `PLS-DA` (confusion matrix, accuracy, macro-F1, sensitivity, specificity, exact binary ROC-AUC, NIPALS/SIMPLS parity, UTF-16 round-trip, fail-closed checks); exhaustive 6-combination FastICA matrix; and **4 P0-5 negative-control tamper-detection audits** for PLS, FastICA, and PCA-MSP.
- `cross_opls_diag_test.mbt` (**15 tests**): `PLSSVD` orthogonality/transforms/fail-closed checks, symmetric `PLSCanonical` rotations/orthogonality/MeanCenter mode, classic Hotelling `CCA` + Wilks' $\Lambda$/Bartlett $\chi^2$ + `audit_cca`, wide $p > n$ ridge-regularized `CCA` (fail-closed unregularized, certified regularized), `CCA` UTF-16 physical unit invariance, Trygg & Wold `OPLS` orthogonal drift filtering + exact `(K+1)`-component PLS1 equivalence + S-Plot biomarker recovery + `render_opls_splot_svg` XML escaping + physical unit invariance, **2 P0-5 negative-control tamper-detection audits** for `CCA` and `OPLS`, ASTM E1655 hat-matrix leverage ($\sum h_i = A + 1$)/SPE/studentized-residual outlier detection, and Eriksson $Y$-scrambling permutation validation (certifying real NIR signal and rejecting random noise).
- `README.mbt.md` (**8 tests**): Executable `mbt check` documentation tests covering wide NIR SIMPLS+CV, PLS1 NIPALS/SIMPLS equivalence, FastICA unmixing, PCA-MSP reactor diagnosis, CSV unit-invariance + SVG rendering, `PLS-DA` cultivar classification via UTF-16 LE BOM `parse_pls_da_csv_bytes`, multi-block `CCA`/`PLSSVD`, and `OPLS` + ASTM E1655 diagnostics.

---

## 2. Independent Python + NumPy/SciPy Oracle Verification (`verification/verify_oracle.py`)

Every scenario emitted by `cmd/audit_suite` across `js`, `wasm-gc`, and `native` is independently recomputed in Python 3.13 + NumPy 2.5.1 + SciPy 1.18.1:

| # | Scenario | Verified Quantities | Max Error vs NumPy/SciPy |
| --- | --- | --- | --- |
| 01 | `pls1_nipals_autoscale` | `coef`, `vip_scores`, `y_pred`, `r2_y`, `rmsec` | **`1.421e-14`** |
| 02 | `pls1_simpls_autoscale` | `coef`, PLS1 SIMPLS==NIPALS parity, `vip_scores`, $\|T^T T - I\|_\infty$ | **`1.998e-15`** |
| 03 | `pls1_meancenter` | MeanCenter NIPALS & SIMPLS `coef` + parity | **`8.882e-16`** |
| 04 | `pls1_pareto` | Pareto SIMPLS `coef`, `vip_scores`, `rmsec` | **`1.027e-15`** |
| 05 | `pls2_nipals_nir_wide` ($p=40>n=28$) | Wide NIR PLS2 NIPALS `coef`, `vip_scores`, `y_pred`, `r2_x`, `r2_y` | **`4.441e-15`** |
| 06 | `pls2_simpls_nir_wide` ($p=40>n=28$) | Wide NIR PLS2 SIMPLS `coef`, `vip_scores`, `y_pred`, $\|T^T T - I\|_\infty$ | **`1.769e-14`** |
| 07 | `pls_cv_kfold_loo` | 5-fold NIR ($A=1..6$) & LOO PLS1 ($A=1..4$) `RMSEP` & `Q^2` | **`1.776e-15`** |
| 08 | `pls_unit_invariance` | `ABS`/`G_L` LF vs `MABS`/`MG_L` UTF-8 BOM + CRLF `coef` & SHA-256 | **`8.882e-16`** |
| 09 | `fastica_parallel_logcosh` | `w_orth`, `unmixing`, `mixing`, Amari (`0.00538`), whitening, recon | **`9.603e-15`** |
| 10 | `fastica_deflation_exp_cube` | Deflation `Exp` & Parallel `Cube` Amari + audit invariants | **`5.205e-15`** |
| 11 | `pca_msp_reactor_monitoring` | 8 eigenvalues, Phase I/II $T^2$ `f.ppf` UCLs, JM SPE `norm.ppf` UCLs, 12-batch $T^2$/SPE & Westerhuis contributions | **`5.329e-14`** |
| 12 | `diff_and_audit_gates` | Snapshot diff pass & deliberate regression $\Delta R^2_Y$ / $\Delta\text{VIP}$ | **`1.665e-16`** |
| 13 | `pls_da_cultivars_and_binary` | 3-class & binary discriminant scores, confusion matrices, accuracy, macro-F1, sensitivity, specificity, exact binary & macro OvR ROC-AUC | **`8.327e-16`** |
| 14 | `nir_3y_and_unit_twin_mabs_ugl` | 3-response `PLS2` SIMPLS/NIPALS `coef`/`vip`/`r2_y`/`rmsec` + `# X_UNIT: mabs` / `# Y_UNIT: ug/L` invariance twin (`coef`/`R^2`/`Q^2`/SHA-256) | **`5.329e-14`** |
| 15 | `plssvd_and_plscanonical` | `PLSSVD` singular values & explained covariance ratios + symmetric `PLSCanonical` predictions | **`5.684e-14`** |
| 16 | `cca_classic_and_ridge` | Classic Hotelling `CCA` canonical correlations, Wilks' $\Lambda$, Bartlett $\chi^2$ (rel.), & wide ridge-regularized `CCA` | **`4.956e-14`** |
| 17 | `opls_metabolomics_drift` | `OPLS(1+2 ortho)` exact PLS1(3) equivalence (`coef`, `y_pred`, `r2_y`) & S-Plot `(p_cov, p_corr)` | **`2.504e-14`** |
| 18 | `astm_e1655_diag_and_perm` | Hat-matrix leverages, score-space Hotelling $T^2$ & `f.ppf` Phase II UCLs, $X$-SPE & Box $g\chi^2_h$ (`chi2.ppf`) limit, Eriksson permutation check | **`8.171e-14`** |

- **Overall maximum error vs NumPy/SciPy (all 18 scenarios)**: **`8.171e-14`** (threshold `< 1e-11`)
- **Cross-backend parity (`js` vs `wasm-gc` vs `native`, all 18 scenarios)**: **`5.173e-12`** (Bartlett $\chi^2 \approx 304$, relative drift `1.7e-14`)
- **Verbatim OSI Apache-2.0 `LICENSE` SHA-256**: **`cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`** (`11,358` bytes, LF)

### Direct Upstream `scikit-learn 1.10.0` Cross-Verification (`verification/verify_sklearn.py`, 10 / 10 PASS)

| # | Upstream `scikit-learn` Reference | Measured Max Abs Error |
| --- | --- | ---: |
| 01 | `PLSRegression(n_components=3, scale=True)` (PLS1 AutoScale) | **`2.132e-14`** |
| 02 | `PLSRegression(n_components=3, scale=False)` (PLS1 MeanCenter) | **`1.421e-14`** |
| 03 | `PLSRegression(n_components=4, scale=True)` (Wide NIR PLS2, $p=40 > n=28$) | **`7.105e-15`** |
| 04 | `PLSRegression(n_components=4, scale=True)` (3-Response NIR PLS2, $m=3$) | **`1.066e-14`** |
| 05 | `FastICA(algorithm="parallel", whiten="unit-variance", fun="logcosh")` (exact `n_iter = 6`) | **`6.217e-15`** |
| 06 | `sklearn.metrics` (`confusion_matrix`, `f1_score(macro)`, `roc_auc_score`) | **`0.000e+00`** |
| 07 | `PLSSVD(n_components=3, scale=True)` (Multi-block biometrics scores) | **`7.300e-15`** |
| 08 | `PLSCanonical(n_components=3, scale=True, algorithm="nipals")` (Predictions) | **`5.684e-14`** |
| 09 | `CCA(n_components=4, scale=True)` (Canonical correlations $\rho_1 \dots \rho_4$) | **`4.607e-15`** |
| 10 | `PLSRegression(n_components=3)` vs `OPLS(1 + 2 ortho)` (Exact Trygg & Wold equivalence) | **`3.553e-15`** |

---

## 3. Release Performance Benchmark (`tools/bench_perf.py`)

Measured end-to-end Release wall-clock runtime of `cmd/audit_suite` (all **18** multivariate statistics, cross-decomposition, chemometrics, `OPLS`, `CCA`, `PLS-DA`, FastICA, PCA-MSP, and 25-permutation $Y$-scrambling scenarios combined; 1 warmup + median of 5 runs on `moonc v1.0.0-rc3+59b6157b9`):

| Backend | Runtime | Median (ms) | Min (ms) | Max (ms) | Scenarios |
| --- | --- | ---: | ---: | ---: | ---: |
| **Native** | Release native executable | **45.27** | 44.27 | 51.53 | 18 |
| **Wasm-GC** | `moonrun` Release `.wasm` | **118.26** | 116.94 | 119.27 | 18 |
| **JavaScript** | Node.js `v24.18.0` Release `.js` | **216.39** | 212.08 | 230.47 | 18 |

---

## 4. Packaging, CLI Contract & Standalone Public Consumer Gates

- **Mooncakes Package Archive & 10 Adversarial Mutants (`tools/ci-package.py`)**: Verified real `moon package --list` ZIP (`sheena325-pls-0.2.2.zip`) containing all 14 core `.mbt` modules (incl. `cross_decomp.mbt`, `opls.mbt`, `pls_diag.mbt`, `pls_da.mbt`), `PROPOSAL.md`, `tools/bench_perf.py`, all 9 `examples/*.csv` fixtures, verbatim OSI Apache-2.0 `LICENSE` SHA-256, and verbatim `scikit-learn` BSD-3-Clause `NOTICE`, strictly excluding `verification/` via `.moonignore`, and rejecting **10 / 10 adversarial mutants** (including a simulated `verification/` leak mutant).
- **Node.js CLI Subprocess Contract Suite (`tools/ci-consumers.py`)**: **46 / 46 PASS** covering all 15 subcommands (incl. `pls-da`, `opls`, `cca`, `pls-svd`, `pls-diag`, `perm-test`, `audit --mode cca|opls`, and `render-svg --svg-mode opls`), versioned `"schema": "moonbit.pls.v1"`, `--stdin` / `-`, UTF-8 BOM + UTF-16 LE BOM + UTF-16 BE BOM + CRLF, fatal invalid UTF-8 & truncated UTF-16 rejection, `> 16 MiB` (`MAX_INPUT_BYTES`) fail-closed rejection, fail-closed semantic directives & `NaN` line diagnostics, physical unit invariance twin (`mabs` + `ug/L`), `--out --exclusive` atomic hard-link creation & collision safety, deterministic exit codes (`0` / `2` / `3`), non-ASCII/space paths, and cross-CWD execution.
- **Standalone Public Consumer (`tools/ci-public-consumer.py`)**: Verified `examples/public_consumer/` inside an isolated `moon work` workspace across `js`, `wasm-gc`, and `native` exercising `fit_pls_simpls`, `cross_validate_pls`, `fit_pca_msp`, `fit_fastica`, `fit_cca`, `fit_opls`, `fit_pls_svd`, `diagnose_pls_samples`, `render_pls_svg`, `render_opls_splot_svg`, and `render_chemometrics_html_report` with identical SHA-256 and `< 1e-11` cross-backend parity.
