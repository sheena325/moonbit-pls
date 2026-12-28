# Validation, Independent Oracle & Benchmark Report (`VALIDATION.md`)

All verification gates below were executed locally on **`moonc v1.0.0-rc3+59b6157b9`** (`moon 0.1.20261218`), Node.js `v24.18.0`, and Python `3.13.9` (`numpy 2.5.1`, `scipy 1.18.1`), and are enforced continuously in [.github/workflows/ci.yml](.github/workflows/ci.yml).

---

## 1. Compiler, Format, Interface & 3-Backend Test Summary

| Check | Command | Measured Result |
| --- | --- | --- |
| Minimum compiler floor (`>= 1.0.0-rc1`) | `python tools/check-moonc-version.py` | **PASS** (`moonc 1.0.0-rc3 >= 1.0.0-rc1`) |
| Code formatting | `moon fmt --check` | **PASS** (0 diffs) |
| Public API snapshot (`.mbti`) | `moon info --target wasm-gc` | **PASS** (`// Generated file, DON'T EDIT IT`) |
| All-target warning-free check | `moon check --target all --deny-warn` | **PASS** (0 warnings, 0 errors) |
| JavaScript test suite | `moon test --target js --deny-warn` | **60 / 60 PASS** |
| Wasm-GC test suite | `moon test --target wasm-gc --deny-warn` | **60 / 60 PASS** |
| Native test suite | `moon test --target native --deny-warn` | **60 / 60 PASS** |
| Non-test static safety audit | Static regex scan across all non-test `.mbt` files | **0** `unwrap()`, **0** `panic()`, **0** `abort()`, **0** `todo()`, **0** `Err(_)`, **0** wildcard `_ => ()` |

### Test Breakdown (60 Total Tests × 3 Backends)

- `invariants_wbtest.mbt` (**6 tests**): Pivoted LU + inverse + singular fail-closed, Cholesky SPD + non-SPD fail-closed, symmetric cyclic Jacobi eigendecomposition, one-sided Hestenes-Jacobi thin SVD on tall & wide matrices, exact $F(3, 37)$ and standard normal quantiles vs SciPy, FIPS 180-4 SHA-256 NIST vectors & SplitMix64 determinism.
- `pls_test.mbt` (**9 tests**): PLS1 SIMPLS-vs-NIPALS exact equivalence across `AutoScale`/`MeanCenter`/`Pareto`, wide NIR ($p=40 > n=28$) SIMPLS orthonormal scores, wide NIR NIPALS + VIP active absorption band recovery, multiplicative & full affine `AutoScale` feature invariance, deterministic K-fold CV, Leave-One-Out CV SIMPLS/NIPALS equivalence, `transform_x` & shape fail-closed checks, audit quality-gate rejection, and snapshot `diff_pls_snapshots` regression gate.
- `fastica_test.mbt` (**7 tests**): Parallel `LogCosh` cocktail-party/ECG separation (`Amari = 0.00538`, correlations `> 0.999`), Deflationary `LogCosh`, `Exp` contrast (Parallel & Deflation), `Cube` contrast (Parallel & Deflation), reduced-rank ICA ($c = 2 < p = 3$) `transform`/`inverse_transform`, explicit `w_init` bit-exact reproducibility, and fail-closed collinear/parameter rejection.
- `pca_msp_test.mbt` (**6 tests**): Reactor PCA-MSP calibration & Pythagorean variance decomposition (`2.55e-15`), online 12-batch monitoring (6 normal, 3 Hotelling $T^2$ load shifts, 3 SPE sensor faults), Westerhuis exact additive fault contributions pinpointing `catalyst_conc` (#5) and `cooling_valve` (#7), `AutoScale` engineering-unit invariance, full-rank zero-residual PCA edge case, and fail-closed parameter validation.
- `parser_viz_test.mbt` (**7 tests**): Physical unit invariance (`ABS`/`G_L` LF vs `MABS`/`MG_L` UTF-8 BOM + CRLF -> `8.88e-16` drift, identical SHA-256), Fortran `D`-exponents & `# Y_COLS:`, fail-closed unknown semantic directives (`# MODE:`, `# X_UNIT: PARSEC`, `# UNIT`), fail-closed `NaN`/`Inf`/ragged/empty CSV with 1-based line numbers, all 3 offline SVG generators, XML-escaped zero-CDN HTML5 report, and 8-dataset catalog lookup.
- `adversarial_plsda_test.mbt` (**19 tests**): Pure-MoonBit UTF-16 LE BOM + CRLF & UTF-16 BE BOM + CRLF bytes invariance (`< 1e-14`) across PLS, FastICA, and PCA-MSP; UTF-8 BOM multi-byte Unicode & UTF-16 surrogate pair round-trip; fail-closed invalid UTF-8 (invalid lead, overlong, lone surrogate, truncated) and truncated/unpaired UTF-16 rejection; physical unit twin invariance (`ABS`/`G_L` vs `mabs`/`mg/L` vs `mabs`/`ug/L`, `< 1e-12` on $R^2$, VIP, $Q^2$, `coef`, identical SHA-256); 3-response `PLS2` NIR calibration; 3-class cultivar & binary adulteration `PLS-DA` (confusion matrix, accuracy, macro-F1, sensitivity, specificity, exact binary ROC-AUC, NIPALS/SIMPLS parity, UTF-16 round-trip, fail-closed checks); exhaustive 6-combination FastICA matrix (`{LogCosh, Exp, Cube} × {Parallel, Deflation}`); and **4 P0-5 negative-control tamper-detection audits** proving corrupted SIMPLS scores, VIP/coef, FastICA whitening/unmixing/mixing/convergence, and PCA loadings/scores/Westerhuis operator all cause `audit()` to return `certified = false`.
- `README.mbt.md` (**6 tests**): Executable `mbt check` documentation tests covering wide NIR SIMPLS+CV, PLS1 NIPALS/SIMPLS equivalence, FastICA unmixing, PCA-MSP reactor diagnosis, CSV unit-invariance + SVG rendering, and `PLS-DA` cultivar classification via UTF-16 LE BOM `parse_pls_da_csv_bytes`.

---

## 2. Independent Python + NumPy/SciPy Oracle Verification (`verification/verify_oracle.py`)

Every scenario emitted by `cmd/audit_suite` across `js`, `wasm-gc`, and `native` is independently recomputed in Python 3.13 + NumPy 2.5.1 + SciPy 1.18.1:

| # | Scenario | Verified Quantities | Max Abs Error vs NumPy/SciPy |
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

- **Overall maximum absolute error vs NumPy/SciPy (all 14 scenarios)**: **`5.329e-14`** (threshold `< 1e-11`)
- **Cross-backend parity (`js` vs `wasm-gc` vs `native`)**: **`3.553e-14`**
- **Verbatim OSI Apache-2.0 `LICENSE` SHA-256**: **`cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`** (`11,358` bytes, LF)
- **Upstream `scikit-learn` direct cross-verification**: Verified **6 / 6 PASS** in [verification/verify_sklearn.py](verification/verify_sklearn.py) and green GitHub Actions CI Run [`52338695507`](https://github.com/sheena325/moonbit-pls/actions/runs/52338695507) against `sklearn.cross_decomposition.PLSRegression` (PLS1 AutoScale `2.132e-14`, MeanCenter `1.421e-14`, Wide NIR PLS2 `7.105e-15`, 3-Response NIR PLS2 `1.066e-14`), `sklearn.decomposition.FastICA` (`6.217e-15`, identical `n_iter = 6`), and `sklearn.metrics` (`confusion_matrix`, `f1_score`, `roc_auc_score` exact `0.000e+00`), overall max error **`2.132e-14`**.

---

## 3. Release Performance Benchmark (`tools/bench_perf.py`)

Measured end-to-end Release wall-clock runtime of `cmd/audit_suite` (all **14** chemometrics, `PLS-DA`, FastICA, and PCA-MSP scenarios combined; 1 warmup + median of 5 runs on `moonc v1.0.0-rc3+59b6157b9`):

| Backend | Runtime | Median (ms) | Min (ms) | Max (ms) | Scenarios |
| --- | --- | ---: | ---: | ---: | ---: |
| **Native** | Release native executable | **22.58** | 21.58 | 23.06 | 14 |
| **Wasm-GC** | `moonrun` Release `.wasm` | **77.93** | 77.19 | 79.02 | 14 |
| **JavaScript** | Node.js `v24.18.0` Release `.js` | **141.67** | 137.55 | 143.65 | 14 |

---

## 4. Packaging, CLI Contract & Standalone Public Consumer Gates

- **Mooncakes Package Archive & 9 Adversarial Mutants (`tools/ci-package.py`)**: Verified real `moon package --list` ZIP (`sheena325-pls-0.1.0.zip`) containing all 11 core `.mbt` modules (incl. `pls_da.mbt`), `PROPOSAL.md`, `tools/bench_perf.py`, all 7 `examples/*.csv` fixtures, verbatim OSI Apache-2.0 `LICENSE` SHA-256, and verbatim `scikit-learn` BSD-3-Clause `NOTICE`, rejecting **9 / 9 adversarial mutants**.
- **Node.js CLI Subprocess Contract Suite (`tools/ci-consumers.py`)**: **37 / 37 PASS** covering all 10 subcommands (incl. `pls-da`), versioned `"schema": "moonbit.pls.v1"`, `--stdin` / `-`, UTF-8 BOM + UTF-16 LE BOM + UTF-16 BE BOM + CRLF, fatal invalid UTF-8 & truncated UTF-16 rejection, `> 16 MiB` (`MAX_INPUT_BYTES`) fail-closed rejection, fail-closed semantic directives & `NaN` line diagnostics, physical unit invariance twin (`mabs` + `ug/L`), `--out --exclusive` atomic hard-link creation & collision safety, deterministic exit codes (`0` / `2` / `3`), non-ASCII/space paths, and cross-CWD execution.
- **Standalone Public Consumer (`tools/ci-public-consumer.py`)**: Verified `examples/public_consumer/` inside an isolated `moon work` workspace across `js`, `wasm-gc`, and `native` with identical certificate SHA-256 (`c65e59604ed6d679...`), `cv_best_q2 = 0.9918`, `ica_amari = 0.00538`, `pca_alarms = 6`, `svg = 10,088 B`, and `html = 44,200 B`.
