# MoonBit PLS (`moonport/pls`)

**Clean-room pure MoonBit port & chemometrics / blind-source-separation library** aligned with **`scikit-learn`** (`cross_decomposition.PLSRegression` & `decomposition.FastICA`, BSD-3-Clause) and classic de Jong (1993) SIMPLS / Wold NIPALS / Hyvärinen & Oja (2000) / Jackson & Mudholkar (1979) formulations.

- **Zero third-party runtime dependencies** (only `moonbitlang/core`), **zero C/Python FFI**, **zero `unwrap()` / `panic()` / `abort()`** in library code.
- **3-Backend Native Support**: JavaScript (`js`), WebAssembly GC (`wasm-gc`), and Native (`native`) under `moonc >= 1.0.0-rc1` (verified on `moonc v1.0.0-rc3+59b6157b9`).
- **Machine-Precision Oracle Verified**: All 12 core chemometrics, FastICA, and PCA-MSP scenarios verified independently against Python + NumPy/SciPy (`verification/verify_oracle.py`) with max absolute error **`5.329e-14`** and 3-backend drift **`3.553e-14`**.

---

## Core Capabilities

| Module | Algorithms & Features |
| --- | --- |
| `linalg.mbt` | One-sided Hestenes-Jacobi thin SVD (tall & wide $p > n$), symmetric cyclic Jacobi eigendecomposition, pivoted LU factorization, Cholesky factorization, regularized incomplete beta $F$-distribution & normal quantiles (`< 1e-11`), SplitMix64 PRNG |
| `preprocess.mbt` | `MeanCenter`, `AutoScale` (`ddof=1`, matching `scikit-learn`), `Pareto` scaling (`sqrt(std)`), affine-unit invariance, physical `# X_UNIT:` & `# Y_UNIT:` normalization |
| `pls.mbt` | **Wold NIPALS** (`PLS1` & `PLS2`) + **de Jong (1993) SIMPLS** (two-pass MGS orthonormal scores $T^T T = I$, exact PLS1 coefficient equivalence `< 1e-11`), **VIP** scores ($\frac{1}{p}\sum \text{VIP}_j^2 = 1$), deterministic leak-free **$K$-fold & Leave-One-Out CV** (PRESS, RMSEP, $Q^2$, auto best $A^*$) |
| `fastica.mbt` | SVD/PCA unit-variance whitening ($\frac{1}{n} Z^T Z = I$), **Symmetric (Parallel)** & **Deflationary** FastICA, all 3 contrasts (`LogCosh`, `Exp`, `Cube`), deterministic SplitMix64 / custom `w_init`, `transform`, `inverse_transform`, `amari_error`, `source_recovery_correlations` |
| `pca_msp.mbt` | PCA Multivariate Statistical Process Monitoring: **Hotelling $T^2$** (exact Phase I & Phase II $F$-distribution 95%/99% UCLs), **SPE / $Q$-Residual** (Jackson-Mudholkar 1979 95%/99% UCLs), and exact non-negative **Westerhuis** variable fault contributions for online root-cause diagnosis |
| `parser.mbt` | Fail-closed CSV/chemometrics table parser with 1-based line diagnostics, UTF-8 BOM, CRLF/LF, Fortran `D` exponents, `# X_UNIT:` / `# Y_UNIT:` / `# TARGETS:` / `# Y_COLS:` (rejects unknown semantic directives, `NaN`/`Inf`, ragged rows) |
| `audit.mbt` | Independent `PlsAuditCertificate`, `FastIcaAuditCertificate`, `PcaMspAuditCertificate` with NIST FIPS 180-4 SHA-256 fingerprints + CI snapshot regression `diff_pls_snapshots` gate |
| `viz.mbt` | Pure MoonBit offline XML-escaped SVG charts (**PLS Predicted-vs-Actual + VIP Bar Chart**, **PCA Hotelling $T^2$ & SPE Control Charts**, **FastICA Mixed-vs-Recovered Waveforms**) and single-file offline **HTML5 Chemometrics Audit Report** |
| `js/` & `tools/pls.cjs` | CommonJS foreign-library export & zero-dependency Node.js CLI (`schema: "moonbit.pls.v1"`, `--stdin`/`-`, `--out --exclusive` atomic hard-link publish, strict UTF-8, exit codes `0`/`2`/`3`) |

---

## Ecosystem Pipeline & Quick Start

`moonport/pls` is designed to plug directly downstream of existing MoonBit laboratory spectroscopy libraries:

```text
JCAMP-DX spectra (zbhzs1/moonjcamp)
  --> Baseline & scatter correction (Qjoy127/moonspectralprep)
    --> SIMPLS / NIPALS wide calibration, VIP band selection, K-fold CV & PCA-MSP (moonport/pls)
```

> **Pre-submission status**: `moonport/pls@0.1.0` is currently a local pre-submission namespace prepared for account binding and live `mooncakes.io` publication (`moon add` will be enabled once bound and published).

### Build, Test & Run Examples

```bash
# Format, interface snapshot, and strict typecheck
moon fmt --check
moon check --target all --deny-warn

# Full 40-test suite (incl. 5 executable README.mbt.md doc-tests) on 3 backends
moon test --target js --deny-warn
moon test --target wasm-gc --deny-warn
moon test --target native --deny-warn

# Release builds across JS, Wasm-GC, and Native
moon build --target js --release --deny-warn
moon build --target wasm-gc --release --deny-warn
moon build --target native --release --deny-warn

# Runnable demos & offline visualizations
moon run cmd/main --target js
moon run cmd/render_svg --target wasm-gc > pls_vip.svg
moon run cmd/render_html --target wasm-gc > chemometrics_report.html
```

### Node.js CLI (`tools/pls.cjs`)

```bash
# Wide NIR spectral calibration (p=40 > n=28, m=2) with SIMPLS + VIP + Audit
node tools/pls.cjs pls-simpls -a 4 examples/nir_wide_calibration.csv

# Deterministic 5-fold cross-validation sweep
node tools/pls.cjs cv --algo simpls --max-components 6 --folds 5 --seed 2026 examples/nir_wide_calibration.csv

# Cocktail-party / ECG FastICA unmixing
node tools/pls.cjs fastica --algo parallel --contrast logcosh --seed 42 examples/cocktail_party_mixed.csv

# Industrial reactor PCA-MSP fault detection & sensor root-cause diagnosis
node tools/pls.cjs pca-msp -a 3 --monitor examples/reactor_monitor.csv examples/reactor_train.csv

# CI audit & snapshot regression gates (exit 0 pass, exit 2 input error, exit 3 gate breach)
node tools/pls.cjs audit --mode pls-simpls -a 4 --min-q2 0.98 --dataset nir_wide
node tools/pls.cjs render-html --out report.html --exclusive
```

---

## Verification & Documentation

- Executable MoonBit API guide (`mbt check`): [README.mbt.md](README.mbt.md)
- Detailed verification, accuracy & 3-backend benchmark report: [VALIDATION.md](VALIDATION.md)
- Full hackathon proposal: [PROPOSAL.md](PROPOSAL.md)
- Legal provenance & 3-tier fixture classification: [SOURCES.md](SOURCES.md)
- Verbatim OSI Apache-2.0 license & upstream BSD-3-Clause `scikit-learn` attribution: [LICENSE](LICENSE), [NOTICE](NOTICE)
