# Sources, Provenance, and Legal Classification (`SOURCES.md`)

Every source file, mathematical algorithm, test fixture, and verification artifact in `moonbit-pls` (`moonport/pls@0.1.0`) is classified below into three explicit legal provenance tiers.

## Summary of License & Isolation Boundaries

- **Published Package License**: Verbatim OSI **Apache License, Version 2.0** (`LICENSE`, 11,358 bytes, LF, SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`, pinned via `.gitattributes`).
- **Runtime Dependencies**: Zero third-party runtime dependencies beyond the MoonBit standard library (`moonbitlang/core`). Zero C, Rust, or Python FFI.
- **Offline Reference Tools (`verification/`)**: Python 3 + NumPy + SciPy (`verification/verify_oracle.py`) and optional `scikit-learn` (`verification/verify_sklearn.py`) execute strictly as offline external verification processes during development and CI. No Python/Cython source code or third-party dataset files from `scikit-learn`, `numpy`, or `scipy` are copied, linked, or redistributed inside the MoonBit package archive.

---

## Three-Tier Provenance Table

| Artifact / Fixture / Algorithm | Tier | Origin & Legal Basis | Notes |
| --- | --- | --- | --- |
| All `.mbt` core modules (`types.mbt`, `linalg.mbt`, `preprocess.mbt`, `pls.mbt`, `fastica.mbt`, `pca_msp.mbt`, `parser.mbt`, `audit.mbt`, `datasets.mbt`, `viz.mbt`), `js/api.mbt`, `cmd/*`, `tools/*`, `examples/public_consumer/*` | **Tier 1 — Original Clean-Room Work** | Authored from scratch in pure MoonBit 1.0 under **Apache-2.0** (`Copyright 2026 moonport contributors`). | Zero copied source code; verified zero `unwrap()`/`panic()`/`abort()`/`todo()` in library code. |
| `nir_wide_calibration_dataset()` & `examples/nir_wide_calibration.csv` ($n=28, p=40, m=2$ wide spectral matrix) | **Tier 1 — Original Synthetic** | Analytically generated synthetic 40-wavelength NIR absorbance spectra ($1100\text{–}2465\,\text{nm}$) with three Gaussian absorption bands, baseline drift, and deterministic PRNG noise under **Apache-2.0**. | Demonstrates wide $p > n$ multicollinearity where OLS fails while SIMPLS/NIPALS + VIP recover the active spectral bands. |
| `pls1_single_response_dataset()` ($n=24, p=12, m=1$) | **Tier 1 — Original Synthetic** | Analytically generated single-response correlated predictor dataset under **Apache-2.0**. | Used for exact PLS1 SIMPLS-vs-NIPALS coefficient equivalence (`< 1e-11`) and physical unit-invariance audits. |
| `cocktail_party_ica_dataset()` & `examples/cocktail_party_mixed.csv` ($n=400, p=3$) | **Tier 1 — Original Synthetic** | Analytically generated 3-channel non-Gaussian waveform mixture (sinusoid, sawtooth, clipped pulse) mixed via an explicit known $3 \times 3$ matrix $A_{\text{true}}$ under **Apache-2.0**. | Enables exact Amari performance index and correlation recovery verification (`> 0.999`) for Parallel & Deflationary FastICA. |
| `reactor_msp_dataset()`, `examples/reactor_train.csv` ($n=40, p=8$), `examples/reactor_monitor.csv` ($n=12, p=8$) | **Tier 1 — Original Synthetic** | Analytically generated 8-sensor batch chemical reactor calibration & fault-injection dataset (normal batches, mean/load shift faults, and sensor correlation faults) under **Apache-2.0**. | Validates PCA Hotelling $T^2$ & SPE/$Q$-residual 95%/99% control charts and Westerhuis variable fault contribution diagnosis. |
| Pure MoonBit SHA-256 fingerprint implementation in `types.mbt` | **Tier 2 — Public Domain Standard** | Clean-room implementation of **NIST FIPS PUB 180-4** (Secure Hash Standard), a U.S. Federal Government specification in the public domain under **17 U.S.C. § 105**. | Used solely for deterministic audit certificate fingerprinting across JS, Wasm-GC, and Native. |
| Mathematical formulations & API conventions for NIPALS `PLSRegression`, SIMPLS, VIP, FastICA (`LogCosh`/`Exp`/`Cube`), Hotelling $T^2$, Jackson-Mudholkar $Q$-residual UCL, and Westerhuis fault contributions | **Tier 3 — Factual Academic Literature & Upstream Permissive Specification Alignment** | Uncopyrightable mathematical equations from peer-reviewed chemometrics & signal-processing literature (de Jong 1993, Wold et al. 2001, Chong & Jun 2005, Hyvärinen & Oja 2000, Jackson & Mudholkar 1979, Westerhuis et al. 2000) and API/convention alignment with **scikit-learn** (`BSD-3-Clause`, verbatim notice preserved in `NOTICE`). | Cross-verified independently offline against Python + NumPy/SciPy (`verification/verify_oracle.py`) and `scikit-learn` (`verification/verify_sklearn.py`). |
