# MoonBit PLS Executable Public API Guide (`README.mbt.md`)

All code blocks below are executable MoonBit documentation tests (`mbt check`) compiled and verified automatically by `moon test` across JavaScript (`js`), WebAssembly GC (`wasm-gc`), and Native (`native`).

## 1. Wide NIR Spectral Calibration (`p > n`) with SIMPLS, VIP Selection & K-Fold CV

```mbt check
///|
test "readme wide nir simpls calibration vip and cv" {
  let ds = @pls.nir_wide_calibration_dataset()
  let y = ds.y.unwrap()
  let cv = @pls.cross_validate_pls(
    ds.x,
    y,
    5,
    algorithm=Simpls,
    scaling=AutoScale,
    strategy=KFold(5, Some(2026UL)),
  ).unwrap()
  assert_true(cv.best_q2 > 0.99)

  let model = @pls.fit_pls_simpls(ds.x, y, cv.best_n_components).unwrap()
  assert_true(model.r2_y > 0.99)
  let cert = @pls.audit_pls(ds.x, y, model, cv_opt=Some(cv)).unwrap()
  assert_true(cert.certified)
  assert_true(cert.score_ortho_err < 1.0e-12)
}
```

## 2. Exact PLS1 Equivalence Between NIPALS (`PLSRegression`) and SIMPLS

```mbt check
///|
test "readme pls1 nipals vs simpls exact equivalence" {
  let ds = @pls.pls1_single_response_dataset()
  let y = ds.y.unwrap()
  let nip = @pls.fit_pls_nipals(ds.x, y, 3, scaling=AutoScale).unwrap()
  let sim = @pls.fit_pls_simpls(ds.x, y, 3, scaling=AutoScale).unwrap()
  assert_true(nip.coef.max_abs_diff(sim.coef).unwrap() < 1.0e-11)
  let cert = @pls.audit_pls(ds.x, y, sim).unwrap()
  assert_true(cert.certified)
  assert_true(cert.pls1_simpls_nipals_coef_diff < 1.0e-11)
}
```

## 3. FastICA Cocktail-Party Blind Source Separation (Parallel & Deflation)

```mbt check
///|
test "readme fastica blind source separation and audit" {
  let bundle = @pls.cocktail_party_ica_dataset()
  let cfg = @pls.FastIcaConfig::default(
    3,
    algorithm=Parallel,
    contrast=LogCosh(1.0),
    seed=42UL,
  )
  let ica = @pls.fit_fastica(bundle.mixed.x, cfg).unwrap()
  assert_true(ica.converged)
  let amari = @pls.amari_error(ica.unmixing, bundle.true_mixing).unwrap()
  assert_true(amari < 0.02)

  let cert = @pls.audit_fastica(bundle.mixed.x, ica).unwrap()
  assert_true(cert.certified)
  assert_true(cert.whitening_cov_err < 1.0e-12)
  assert_true(cert.unmixing_ortho_err < 1.0e-12)
}
```

## 4. PCA Multivariate Statistical Process Monitoring (Hotelling `T^2` & SPE/Q-Residual)

```mbt check
///|
test "readme pca msp reactor fault monitoring and diagnosis" {
  let bundle = @pls.reactor_msp_dataset()
  let pca = @pls.fit_pca_msp(bundle.train.x, 3, scaling=AutoScale).unwrap()
  let mon = pca.monitor(bundle.monitor.x, use_phase2_limits=true).unwrap()
  assert_eq(mon.samples[0].overall_status, @pls.Normal)
  assert_eq(mon.samples[7].t2_status, @pls.Alarm)
  assert_eq(mon.samples[9].spe_status, @pls.Alarm)
  assert_eq(mon.samples[9].top_spe_fault_var, 5)

  let cert = @pls.audit_pca_msp(bundle.train.x, pca).unwrap()
  assert_true(cert.certified)
  assert_true(cert.variance_decomp_err < 1.0e-12)
}
```

## 5. Fail-Closed CSV Unit Normalization & Offline SVG/HTML Audit Report

```mbt check
///|
test "readme csv unit invariance and offline svg/html report" {
  let nir = @pls.nir_wide_calibration_dataset()
  let csv = @pls.format_dataset_csv(
    nir,
    x_unit_out="MABS",
    y_unit_out="MG_L",
    crlf=true,
    utf8_bom=true,
  ).unwrap()
  let parsed = @pls.parse_dataset_csv(csv).unwrap()
  let y = parsed.y.unwrap()
  let pls = @pls.fit_pls_simpls(parsed.x, y, 4).unwrap()
  let pred = pls.predict(parsed.x).unwrap()
  let svg = @pls.render_pls_svg(pls, y, pred, parsed.x_names).unwrap()
  assert_true(svg.has_prefix("<svg "))
  assert_true(svg.contains("VIP = 1.0"))
}
```

## 6. `PLS-DA` Spectral Classification & UTF-16 LE BOM Bytes Decoding

```mbt check
///|
test "readme pls-da cultivar classification and utf16le bytes parsing" {
  let cult = @pls.spectral_cultivars_plsda_dataset()
  let csv = @pls.format_pls_da_csv(cult, x_unit_out="MABS", crlf=true).unwrap()
  // Encode CSV to UTF-16 LE with BOM (FF FE) and decode in pure MoonBit
  let buf : Array[Byte] = [b'\xFF', b'\xFE']
  for ch in csv {
    let cp = ch.to_int()
    buf.push((cp & 0xFF).to_byte())
    buf.push(((cp >> 8) & 0xFF).to_byte())
  }
  let parsed = @pls.parse_pls_da_csv_bytes(Bytes::from_array(buf)).unwrap()
  let model = @pls.fit_pls_da(
    parsed.x,
    parsed.labels,
    3,
    algorithm=Simpls,
    scaling=AutoScale,
  ).unwrap()
  let eval_res = @pls.evaluate_pls_da(model, parsed.x, parsed.labels).unwrap()
  assert_eq(eval_res.n_samples, 36)
  assert_true(eval_res.accuracy >= 0.94)
  assert_true(eval_res.macro_f1 >= 0.94)
}
```

## 7. Multi-Block Canonical Correlation Analysis (`CCA`) & `PLSSVD`

```mbt check
///|
test "readme cca canonical correlation and plssvd cross-decomposition" {
  let ds = @pls.multiblock_biometrics_cca_dataset()
  let y = ds.y.unwrap()
  let cca = @pls.fit_cca(ds.x, y, 3, scaling=AutoScale).unwrap()
  assert_true(cca.canonical_correlations[0] > 0.94)
  assert_true(cca.wilks_lambda[0] < 0.05)
  let cert = @pls.audit_cca(ds.x, y, cca).unwrap()
  assert_true(cert.certified)
  assert_true(cert.cross_corr_err < 1.0e-12)

  let svd_m = @pls.fit_pls_svd(ds.x, y, 2, scaling=AutoScale).unwrap()
  assert_true(
    svd_m.explained_covariance_ratio[0] + svd_m.explained_covariance_ratio[1] >
    0.98,
  )
}
```

## 8. Orthogonal PLS (`OPLS`), S-Plot & ASTM E1655 Outlier Diagnostics

```mbt check
///|
test "readme opls drift filtering and astm e1655 leverage diagnostics" {
  let ds = @pls.metabolomics_opls_drift_dataset()
  let y = ds.y.unwrap()
  let opls = @pls.fit_opls(ds.x, y, 2, scaling=AutoScale).unwrap()
  assert_true(opls.r2_y > 0.98)
  let cert = @pls.audit_opls(ds.x, y, opls).unwrap()
  assert_true(cert.certified)
  assert_true(cert.pls1_equiv_coef_diff < 1.0e-11)

  let nir = @pls.nir_wide_calibration_dataset()
  let yn = nir.y.unwrap()
  let pls = @pls.fit_pls_simpls(nir.x, yn, 4, scaling=AutoScale).unwrap()
  let diag = @pls.diagnose_pls_samples(pls, nir.x, nir.x, y_new_opt=Some(yn)).unwrap()
  assert_eq(diag.n_eval, 28)
}
```
