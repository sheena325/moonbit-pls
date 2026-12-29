///|
test "plssvd cross-covariance singular values, orthogonality, and transform" {
  let ds = @pls.multiblock_biometrics_cca_dataset()
  let y = ds.y.unwrap()
  let svd_m = @pls.fit_pls_svd(ds.x, y, 3, scaling=AutoScale).unwrap()
  assert_eq(svd_m.n_components, 3)
  assert_true(svd_m.singular_values[0] > svd_m.singular_values[1])
  assert_true(svd_m.singular_values[1] > svd_m.singular_values[2])
  // Top 2 shared latent factors should dominate squared cross-covariance
  let top2_ratio = svd_m.explained_covariance_ratio[0] +
    svd_m.explained_covariance_ratio[1]
  assert_true(top2_ratio > 0.98)

  // X and Y weights must be orthonormal: U^T U = I, V^T V = I
  let utu = @pls.mat_t_mul(svd_m.x_weights, svd_m.x_weights).unwrap()
  let vtv = @pls.mat_t_mul(svd_m.y_weights, svd_m.y_weights).unwrap()
  for i in 0..<3 {
    for j in 0..<3 {
      let target = if i == j { 1.0 } else { 0.0 }
      assert_true(@pls.abs_f64(utu.get(i, j).unwrap() - target) < 1.0e-12)
      assert_true(@pls.abs_f64(vtv.get(i, j).unwrap() - target) < 1.0e-12)
    }
  }
  // transform_x / transform_y must reproduce training scores exactly
  let tx = svd_m.transform_x(ds.x).unwrap()
  let ty = svd_m.transform_y(y).unwrap()
  assert_true(tx.max_abs_diff(svd_m.x_scores).unwrap() < 1.0e-13)
  assert_true(ty.max_abs_diff(svd_m.y_scores).unwrap() < 1.0e-13)
}

///|
test "plssvd fail-closed validation on bad dimensions and rank" {
  let ds = @pls.multiblock_biometrics_cca_dataset()
  let y = ds.y.unwrap()
  assert_true(@pls.fit_pls_svd(ds.x, y, 0) is Err(_))
  assert_true(@pls.fit_pls_svd(ds.x, y, 5) is Err(_))
  let bad_x = @pls.Matrix::zeros(10, 5).unwrap()
  assert_true(@pls.fit_pls_svd(bad_x, y, 2) is Err(_))
}

///|
test "pls_canonical symmetric NIPALS scores, rotations, and predictions" {
  let ds = @pls.multiblock_biometrics_cca_dataset()
  let y = ds.y.unwrap()
  let model = @pls.fit_pls_canonical(ds.x, y, 3, scaling=AutoScale).unwrap()
  assert_eq(model.n_components, 3)
  // transform_x / transform_y match training x_scores / y_scores via rotations
  let tx = model.transform_x(ds.x).unwrap()
  let ty = model.transform_y(y).unwrap()
  assert_true(tx.max_abs_diff(model.x_scores).unwrap() < 1.0e-11)
  assert_true(ty.max_abs_diff(model.y_scores).unwrap() < 1.0e-11)
  // Mutually orthogonal X-scores and Y-scores under canonical deflation
  let ttt = @pls.mat_t_mul(model.x_scores, model.x_scores).unwrap()
  let utu = @pls.mat_t_mul(model.y_scores, model.y_scores).unwrap()
  for i in 0..<3 {
    for j in (i + 1)..<3 {
      assert_true(@pls.abs_f64(ttt.get(i, j).unwrap()) < 1.0e-10)
      assert_true(@pls.abs_f64(utu.get(i, j).unwrap()) < 1.0e-10)
    }
  }
  // Physical prediction agrees with scaled prediction
  let pred = model.predict(ds.x).unwrap()
  assert_eq(pred.rows, ds.x.rows)
  assert_eq(pred.cols, y.cols)
  let xb = @pls.mat_mul(ds.x, model.coef).unwrap()
  for i in 0..<ds.x.rows {
    for r in 0..<y.cols {
      let phys = xb.get(i, r).unwrap() + model.intercept[r]
      assert_true(@pls.abs_f64(phys - pred.get(i, r).unwrap()) < 1.0e-10)
    }
  }
}

///|
test "cca classic unregularized biometrics recovery, Wilks Lambda, and audit" {
  let ds = @pls.multiblock_biometrics_cca_dataset()
  let y = ds.y.unwrap()
  let cca = @pls.fit_cca(ds.x, y, 4, scaling=AutoScale).unwrap()
  assert_eq(cca.n_components, 4)
  // 2 genuine shared latent factors -> first two canonical correlations very high (> 0.90)
  assert_true(cca.canonical_correlations[0] > 0.94)
  assert_true(cca.canonical_correlations[1] > 0.85)
  assert_true(cca.canonical_correlations[2] < 0.55)
  // Monotonic Wilks Lambda and positive Bartlett chi-square on significant dimensions
  assert_true(cca.wilks_lambda[0] < 0.05)
  assert_true(cca.wilks_lambda[0] < cca.wilks_lambda[1])
  assert_true(cca.bartlett_chi2[0] > 100.0)
  assert_eq(cca.bartlett_df[0], 20)
  assert_eq(cca.bartlett_df[1], 12)

  let cert = @pls.audit_cca(ds.x, y, cca).unwrap()
  assert_true(cert.certified)
  assert_true(cert.x_variate_ortho_err < 1.0e-12)
  assert_true(cert.y_variate_ortho_err < 1.0e-12)
  assert_true(cert.cross_corr_err < 1.0e-12)
  assert_true(cert.wilks_err < 1.0e-14)
  assert_eq(cert.fingerprint_sha256.length(), 64)

  // transform_x / transform_y match training canonical variates
  let u_new = cca.transform_x(ds.x).unwrap()
  let v_new = cca.transform_y(y).unwrap()
  assert_true(u_new.max_abs_diff(cca.x_scores).unwrap() < 1.0e-12)
  assert_true(v_new.max_abs_diff(cca.y_scores).unwrap() < 1.0e-12)
}

///|
test "cca wide matrix fails closed without ridge and succeeds with ridge regularization" {
  let nir = @pls.nir_wide_calibration_dataset() // n = 28, p = 40 > n, m = 2
  let y = nir.y.unwrap()
  // Unregularized CCA on wide p > n matrix must fail closed with SingularMatrix
  let unreg = @pls.fit_cca(nir.x, y, 2, scaling=AutoScale)
  assert_true(unreg is Err(_))

  // Ridge-regularized CCA succeeds and passes full regularized audit
  let reg = @pls.fit_cca(nir.x, y, 2, scaling=AutoScale, reg_x=0.25, reg_y=0.05).unwrap()
  assert_true(reg.canonical_correlations[0] > 0.70)
  let cert = @pls.audit_cca(nir.x, y, reg).unwrap()
  assert_true(cert.certified)
  assert_true(cert.x_variate_ortho_err < 1.0e-12)
  assert_true(cert.y_variate_ortho_err < 1.0e-12)
  assert_true(cert.cross_corr_err < 1.0e-12)
}

///|
test "cca P0-5 negative-control tamper detection audit" {
  let ds = @pls.multiblock_biometrics_cca_dataset()
  let y = ds.y.unwrap()
  let cca = @pls.fit_cca(ds.x, y, 3, scaling=AutoScale).unwrap()
  // Corrupt canonical weight and canonical correlation
  let bad_wx_data = cca.x_weights.data.copy()
  bad_wx_data[0] = bad_wx_data[0] + 0.08
  let bad_wx : @pls.Matrix = {
    rows: cca.x_weights.rows,
    cols: cca.x_weights.cols,
    data: bad_wx_data,
  }
  let bad_cca : @pls.CcaModel = { ..cca, x_weights: bad_wx, }
  let cert1 = @pls.audit_cca(ds.x, y, bad_cca).unwrap()
  assert_false(cert1.certified)
  assert_true(cert1.findings.length() >= 1)

  let bad_wilks = cca.wilks_lambda.copy()
  bad_wilks[0] = 0.99
  let bad_cca2 : @pls.CcaModel = { ..cca, wilks_lambda: bad_wilks, }
  let cert2 = @pls.audit_cca(ds.x, y, bad_cca2).unwrap()
  assert_false(cert2.certified)
}

///|
test "opls separates orthogonal drift, matches (K+1)-component PLS1, and finds S-Plot biomarkers" {
  let ds = @pls.metabolomics_opls_drift_dataset()
  let y = ds.y.unwrap()
  let opls = @pls.fit_opls(ds.x, y, 2, scaling=AutoScale).unwrap()
  assert_eq(opls.n_ortho, 2)
  // Orthogonal variance should dominate X while predictive model still explains >98% of Y
  assert_true(opls.r2_x_orthogonal > 0.70)
  assert_true(opls.r2_x_predictive > 0.03)
  assert_true(opls.r2_y > 0.98)

  // Trygg & Wold exact theorem: OPLS(1 + 2 ortho) == PLS1(3 components)
  let pls3_sim = @pls.fit_pls_simpls(ds.x, y, 3, scaling=AutoScale).unwrap()
  let pls3_nip = @pls.fit_pls_nipals(ds.x, y, 3, scaling=AutoScale).unwrap()
  assert_true(opls.coef.max_abs_diff(pls3_sim.coef).unwrap() < 1.0e-11)
  assert_true(opls.coef.max_abs_diff(pls3_nip.coef).unwrap() < 1.0e-11)
  let pred_opls = opls.predict(ds.x).unwrap()
  let pred_pls = pls3_sim.predict(ds.x).unwrap()
  assert_true(pred_opls.max_abs_diff(pred_pls).unwrap() < 1.0e-11)

  // Independent audit certificate must pass
  let cert = @pls.audit_opls(ds.x, y, opls).unwrap()
  assert_true(cert.certified)
  assert_true(cert.weight_ortho_err < 1.0e-14)
  assert_true(cert.score_y_ortho_err < 1.0e-13)
  assert_true(cert.pls1_equiv_coef_diff < 1.0e-11)
  assert_true(cert.filter_pred_err < 1.0e-11)

  // True biomarkers (indices 2, 3 positive; 11, 12 negative) must stand out in S-Plot p_corr
  assert_true(opls.s_plot_corr[2] > 0.55)
  assert_true(opls.s_plot_corr[3] > 0.55)
  assert_true(opls.s_plot_corr[11] < -0.50)
  assert_true(opls.s_plot_corr[12] < -0.50)

  // Render offline OPLS S-Plot SVG
  let svg = @pls.render_opls_splot_svg(opls, ds.x_names).unwrap()
  assert_true(svg.has_prefix("<svg "))
  assert_true(svg.contains("OPLS (1 + 2 ortho)"))
  assert_true(svg.contains("</svg>"))
}

///|
test "opls P0-5 negative-control tamper detection audit and fail-closed checks" {
  let ds = @pls.metabolomics_opls_drift_dataset()
  let y = ds.y.unwrap()
  let opls = @pls.fit_opls(ds.x, y, 2, scaling=AutoScale).unwrap()
  // Tamper orthogonal weight -> breaks W_o^T w_p == 0
  let bad_wo_data = opls.w_ortho.data.copy()
  bad_wo_data[0] = bad_wo_data[0] + 0.25
  let bad_opls1 : @pls.OplsModel = {
    ..opls,
    w_ortho: {
      rows: opls.w_ortho.rows,
      cols: opls.w_ortho.cols,
      data: bad_wo_data,
    },
  }
  let c1 = @pls.audit_opls(ds.x, y, bad_opls1).unwrap()
  assert_false(c1.certified)

  // Tamper regression coefficient -> breaks PLS1 equivalence
  let bad_coef_data = opls.coef.data.copy()
  bad_coef_data[0] = bad_coef_data[0] + 0.1
  let bad_opls2 : @pls.OplsModel = {
    ..opls,
    coef: { rows: opls.coef.rows, cols: 1, data: bad_coef_data, },
  }
  let c2 = @pls.audit_opls(ds.x, y, bad_opls2).unwrap()
  assert_false(c2.certified)

  // Fail closed on multi-target Y and invalid n_ortho
  let nir = @pls.nir_wide_calibration_dataset()
  assert_true(@pls.fit_opls(nir.x, nir.y.unwrap(), 2) is Err(_))
  assert_true(@pls.fit_opls(ds.x, y, 0) is Err(_))
}

///|
test "astm e1655 pls diagnostics detects leverage, SPE, and Y-residual outliers" {
  let nir = @pls.nir_wide_calibration_dataset()
  let y = nir.y.unwrap()
  let model = @pls.fit_pls_simpls(nir.x, y, 4, scaling=AutoScale).unwrap()

  // Hat-matrix leverage sum identity on training set: sum_i h_i == A + 1
  let tr_diag = @pls.diagnose_pls_samples(
    model,
    nir.x,
    nir.x,
    y_new_opt=Some(y),
  ).unwrap()
  let mut sum_h = 0.0
  for s in tr_diag.samples {
    sum_h = sum_h + s.leverage
  }
  assert_true(@pls.abs_f64(sum_h - 5.0) < 1.0e-11)

  // Construct 3 test samples: [0] in-domain copy, [1] extreme X-SPE sensor spike, [2] extreme Y-residual outlier
  let p = nir.x.cols
  let m = y.cols
  let test_x_data = Array::make(3 * p, 0.0)
  let test_y_data = Array::make(3 * m, 0.0)
  for j in 0..<p {
    let base_v = nir.x.get(0, j).unwrap()
    test_x_data[0 * p + j] = base_v
    test_x_data[1 * p + j] = base_v
    test_x_data[2 * p + j] = base_v
  }
  // Inject orthogonal spectral spike on channel 0 -> massive X-SPE
  test_x_data[1 * p + 0] = test_x_data[1 * p + 0] + 6.0
  for c in 0..<m {
    let y0 = y.get(0, c).unwrap()
    test_y_data[0 * m + c] = y0
    test_y_data[1 * m + c] = y0
    test_y_data[2 * m + c] = y0 + 25.0
  }
  let x_ev : @pls.Matrix = { rows: 3, cols: p, data: test_x_data, }
  let y_ev : @pls.Matrix = { rows: 3, cols: m, data: test_y_data, }
  let ev_diag = @pls.diagnose_pls_samples(
    model,
    nir.x,
    x_ev,
    y_new_opt=Some(y_ev),
  ).unwrap()
  assert_false(ev_diag.samples[0].is_outlier)
  assert_true(ev_diag.samples[1].spe_exceeded)
  assert_true(ev_diag.samples[1].is_outlier)
  assert_true(ev_diag.samples[2].residual_exceeded)
  assert_true(ev_diag.samples[2].is_outlier)
  assert_eq(ev_diag.n_outliers, 2)
}

///|
test "eriksson Y-scrambling permutation test certifies real NIR signal and rejects pure noise" {
  let nir = @pls.nir_wide_calibration_dataset()
  let y = nir.y.unwrap()
  let perm_real = @pls.permutation_test_pls(
    nir.x,
    y,
    4,
    n_permutations=25,
    algorithm=Simpls,
    scaling=AutoScale,
    cv_folds=5,
    seed=2026UL,
  ).unwrap()
  assert_true(perm_real.true_q2 > 0.98)
  assert_true(perm_real.p_value_q2 < 0.05)
  assert_true(perm_real.q2_intercept < 0.05)
  assert_true(perm_real.validated_non_overfit)

  // Deterministic reproducibility with identical seed
  let perm_real2 = @pls.permutation_test_pls(
    nir.x,
    y,
    4,
    n_permutations=25,
    algorithm=Simpls,
    scaling=AutoScale,
    cv_folds=5,
    seed=2026UL,
  ).unwrap()
  assert_eq(perm_real.q2_intercept, perm_real2.q2_intercept)
  assert_eq(perm_real.p_value_q2, perm_real2.p_value_q2)

  // Pure random noise Y must NOT pass validated_non_overfit
  let rng = @pls.SplitMix64::new(99999UL)
  let noise_y_data = Array::makei(nir.x.rows, fn(_) { rng.next_gaussian() })
  let noise_y : @pls.Matrix = { rows: nir.x.rows, cols: 1, data: noise_y_data, }
  let perm_noise = @pls.permutation_test_pls(
    nir.x,
    noise_y,
    3,
    n_permutations=25,
    algorithm=Simpls,
    scaling=AutoScale,
    cv_folds=5,
    seed=2026UL,
  ).unwrap()
  assert_false(perm_noise.validated_non_overfit)
}

///|
test "opls physical unit invariance (ABS/G_L vs MABS/MG_L UTF-8 BOM CRLF)" {
  let ds = @pls.metabolomics_opls_drift_dataset()
  let csv_si = @pls.format_dataset_csv(
    ds,
    x_unit_out="ABS",
    y_unit_out="G_L",
    crlf=false,
    utf8_bom=false,
  ).unwrap()
  let csv_alt = @pls.format_dataset_csv(
    ds,
    x_unit_out="MABS",
    y_unit_out="MG_L",
    crlf=true,
    utf8_bom=true,
  ).unwrap()
  let t1 = @pls.parse_dataset_csv(csv_si).unwrap()
  let t2 = @pls.parse_dataset_csv(csv_alt).unwrap()
  let m1 = @pls.fit_opls(t1.x, t1.y.unwrap(), 2, scaling=AutoScale).unwrap()
  let m2 = @pls.fit_opls(t2.x, t2.y.unwrap(), 2, scaling=AutoScale).unwrap()
  assert_true(m1.coef.max_abs_diff(m2.coef).unwrap() < 1.0e-12)
  assert_true(@pls.abs_f64(m1.r2_y - m2.r2_y) < 1.0e-12)
  let c1 = @pls.audit_opls(t1.x, t1.y.unwrap(), m1).unwrap()
  let c2 = @pls.audit_opls(t2.x, t2.y.unwrap(), m2).unwrap()
  assert_eq(c1.fingerprint_sha256, c2.fingerprint_sha256)
}

///|
test "cca physical unit invariance (ABS/G_L vs MABS/MG_L UTF-16 LE BOM CRLF)" {
  let ds = @pls.multiblock_biometrics_cca_dataset()
  let csv_si = @pls.format_dataset_csv(
    ds,
    x_unit_out="ABS",
    y_unit_out="G_L",
    crlf=false,
    utf8_bom=false,
  ).unwrap()
  let csv_alt = @pls.format_dataset_csv(
    ds,
    x_unit_out="MABS",
    y_unit_out="MG_L",
    crlf=true,
    utf8_bom=false,
  ).unwrap()
  let u16 : Array[Byte] = [b'\xFF', b'\xFE']
  for ch in csv_alt {
    let cp = ch.to_int()
    u16.push((cp & 0xFF).to_byte())
    u16.push(((cp >> 8) & 0xFF).to_byte())
  }
  let t1 = @pls.parse_dataset_csv(csv_si).unwrap()
  let t2 = @pls.parse_csv_bytes(Bytes::from_array(u16)).unwrap()
  let m1 = @pls.fit_cca(t1.x, t1.y.unwrap(), 3, scaling=AutoScale).unwrap()
  let m2 = @pls.fit_cca(t2.x, t2.y.unwrap(), 3, scaling=AutoScale).unwrap()
  for k in 0..<3 {
    assert_true(
      @pls.abs_f64(m1.canonical_correlations[k] - m2.canonical_correlations[k]) <
      1.0e-12,
    )
  }
  let c1 = @pls.audit_cca(t1.x, t1.y.unwrap(), m1).unwrap()
  let c2 = @pls.audit_cca(t2.x, t2.y.unwrap(), m2).unwrap()
  assert_eq(c1.fingerprint_sha256, c2.fingerprint_sha256)
}

///|
test "pls_canonical meancenter mode and fail-closed checks" {
  let ds = @pls.multiblock_biometrics_cca_dataset()
  let y = ds.y.unwrap()
  let mc = @pls.fit_pls_canonical(ds.x, y, 2, scaling=MeanCenter).unwrap()
  let tx = mc.transform_x(ds.x).unwrap()
  assert_true(tx.max_abs_diff(mc.x_scores).unwrap() < 1.0e-11)
  assert_true(@pls.fit_pls_canonical(ds.x, y, 0) is Err(_))
  assert_true(@pls.fit_pls_canonical(ds.x, y, 5) is Err(_))
}

///|
test "pls diagnostics and permutation test fail-closed validation" {
  let nir = @pls.nir_wide_calibration_dataset()
  let y = nir.y.unwrap()
  let pls = @pls.fit_pls_simpls(nir.x, y, 3, scaling=AutoScale).unwrap()
  let bad_x = @pls.Matrix::zeros(4, 10).unwrap()
  assert_true(@pls.diagnose_pls_samples(pls, nir.x, bad_x) is Err(_))
  assert_true(
    @pls.permutation_test_pls(nir.x, y, 3, n_permutations=2) is Err(_),
  )
  assert_true(
    @pls.permutation_test_pls(nir.x, y, 3, n_permutations=999) is Err(_),
  )
}

///|
test "opls s-plot svg XML escaping and biomarker labels" {
  let ds = @pls.metabolomics_opls_drift_dataset()
  let y = ds.y.unwrap()
  let opls = @pls.fit_opls(ds.x, y, 2, scaling=AutoScale).unwrap()
  let svg = @pls.render_opls_splot_svg(
    opls,
    ds.x_names,
    title="S-Plot <script>alert(1)</script>",
  ).unwrap()
  assert_false(svg.contains("<script>alert(1)</script>"))
  assert_true(svg.contains("&lt;script&gt;"))
  assert_true(svg.contains("metab_3"))
  assert_true(svg.contains("metab_12"))
}
