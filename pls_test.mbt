///|
test "pls1: exact SIMPLS vs NIPALS coefficient equivalence across AutoScale, MeanCenter, Pareto" {
  let ds = @pls.pls1_single_response_dataset()
  let y = ds.y.unwrap()
  let modes : Array[@pls.ScalingMode] = [AutoScale, MeanCenter, Pareto]
  for mode in modes {
    let nip = @pls.fit_pls_nipals(ds.x, y, 3, scaling=mode).unwrap()
    let sim = @pls.fit_pls_simpls(ds.x, y, 3, scaling=mode).unwrap()
    let coef_diff = nip.coef.max_abs_diff(sim.coef).unwrap()
    assert_true(coef_diff < 1.0e-11)
    assert_true(@pls.abs_f64(nip.intercept[0] - sim.intercept[0]) < 1.0e-11)
    let pred_nip = nip.predict(ds.x).unwrap()
    let pred_sim = sim.predict(ds.x).unwrap()
    assert_true(pred_nip.max_abs_diff(pred_sim).unwrap() < 1.0e-11)
    assert_true(sim.r2_y > 0.99)
    let cert_sim = @pls.audit_pls(ds.x, y, sim).unwrap()
    let cert_nip = @pls.audit_pls(ds.x, y, nip).unwrap()
    assert_true(cert_sim.certified)
    assert_true(cert_nip.certified)
    assert_true(cert_sim.score_ortho_err < 1.0e-12)
    assert_true(cert_sim.pls1_simpls_nipals_coef_diff < 1.0e-11)
  }
}

///|
test "pls2: wide NIR spectral calibration (p=40 > n=28) with SIMPLS orthonormal scores" {
  let ds = @pls.nir_wide_calibration_dataset()
  let y = ds.y.unwrap()
  assert_true(ds.x.cols > ds.x.rows)
  let sim = @pls.fit_pls_simpls(ds.x, y, 4, scaling=AutoScale).unwrap()
  assert_true(sim.r2_y > 0.99)
  assert_true(sim.r2_x > 0.85)
  let ttt = @pls.mat_t_mul(sim.x_scores, sim.x_scores).unwrap()
  let eye = @pls.Matrix::identity(4).unwrap()
  assert_true(ttt.max_abs_diff(eye).unwrap() < 1.0e-12)
  let cert = @pls.audit_pls(ds.x, y, sim).unwrap()
  assert_true(cert.certified)
  assert_true(cert.score_ortho_err < 1.0e-12)
  assert_true(cert.vip_mean_sq_err < 1.0e-12)
}

///|
test "pls2: wide NIR calibration with NIPALS and VIP active wavelength recovery" {
  let ds = @pls.nir_wide_calibration_dataset()
  let y = ds.y.unwrap()
  let nip = @pls.fit_pls_nipals(ds.x, y, 4, scaling=AutoScale).unwrap()
  assert_true(nip.r2_y > 0.99)
  // VIP mean-square normalization: (1/p) * sum VIP_j^2 == 1.0
  let mut sum_sq = 0.0
  let mut active_cnt = 0
  for v in nip.vip_scores {
    sum_sq = sum_sq + v * v
    if v >= 1.0 {
      active_cnt = active_cnt + 1
    }
  }
  assert_true(@pls.abs_f64(sum_sq / ds.x.cols.to_double() - 1.0) < 1.0e-12)
  assert_true(active_cnt >= 10 && active_cnt <= 28)
  // Moisture peak around 1940 nm (index 24: 1100 + 24*35 = 1940 nm) & Protein peak ~2180 nm (index 31: 2185 nm)
  assert_true(nip.vip_scores[24] > 1.0)
  assert_true(nip.vip_scores[31] > 1.0)
  let cert = @pls.audit_pls(ds.x, y, nip).unwrap()
  assert_true(cert.certified)
}

///|
test "pls: feature-scale and affine invariance under AutoScale" {
  let ds = @pls.pls1_single_response_dataset()
  let y = ds.y.unwrap()
  let m1 = @pls.fit_pls_simpls(ds.x, y, 3, scaling=AutoScale).unwrap()
  let pred1 = m1.predict(ds.x).unwrap()

  // 1. Pure multiplicative column unit rescaling (< 1e-12)
  let p = ds.x.cols
  let mul_data = ds.x.data.copy()
  for j in 0..<p {
    let mult = 0.01 * (j + 1).to_double() * (j + 1).to_double()
    for i in 0..<ds.x.rows {
      mul_data[i * p + j] = mul_data[i * p + j] * mult
    }
  }
  let x_mul = @pls.Matrix::new(ds.x.rows, p, mul_data).unwrap()
  let m_mul = @pls.fit_pls_simpls(x_mul, y, 3, scaling=AutoScale).unwrap()
  let pred_mul = m_mul.predict(x_mul).unwrap()
  assert_true(pred1.max_abs_diff(pred_mul).unwrap() < 1.0e-12)
  for j in 0..<p {
    assert_true(@pls.abs_f64(m1.vip_scores[j] - m_mul.vip_scores[j]) < 1.0e-12)
  }

  // 2. Full affine column rescaling + large offsets (< 1e-11)
  let aff_data = ds.x.data.copy()
  for j in 0..<p {
    let mult = 0.01 * (j + 1).to_double() * (j + 1).to_double()
    let offset = -50.0 + 17.3 * j.to_double()
    for i in 0..<ds.x.rows {
      aff_data[i * p + j] = aff_data[i * p + j] * mult + offset
    }
  }
  let x_aff = @pls.Matrix::new(ds.x.rows, p, aff_data).unwrap()
  let m2 = @pls.fit_pls_simpls(x_aff, y, 3, scaling=AutoScale).unwrap()
  let pred2 = m2.predict(x_aff).unwrap()
  assert_true(pred1.max_abs_diff(pred2).unwrap() < 1.0e-11)
  assert_true(@pls.abs_f64(m1.r2_y - m2.r2_y) < 1.0e-12)
  assert_true(@pls.abs_f64(m1.rmsec - m2.rmsec) < 1.0e-12)
  for j in 0..<p {
    assert_true(@pls.abs_f64(m1.vip_scores[j] - m2.vip_scores[j]) < 1.0e-12)
  }
}

///|
test "pls cv: deterministic K-fold cross-validation selects optimal NIR component count" {
  let ds = @pls.nir_wide_calibration_dataset()
  let y = ds.y.unwrap()
  let cv1 = @pls.cross_validate_pls(
    ds.x,
    y,
    8,
    algorithm=Simpls,
    scaling=AutoScale,
    strategy=KFold(5, Some(2026UL)),
  ).unwrap()
  let cv2 = @pls.cross_validate_pls(
    ds.x,
    y,
    8,
    algorithm=Simpls,
    scaling=AutoScale,
    strategy=KFold(5, Some(2026UL)),
  ).unwrap()
  assert_eq(cv1.best_n_components, cv2.best_n_components)
  assert_true(cv1.best_n_components >= 3 && cv1.best_n_components <= 8)
  assert_true(cv1.best_q2 > 0.98)
  assert_true(cv1.best_rmsep < 0.5)
  assert_eq(cv1.metrics.length(), 8)
  assert_true(cv1.best_rmsep < cv1.metrics[0].rmsep)
}

///|
test "pls cv: LeaveOneOut CV equivalence between SIMPLS and NIPALS on PLS1" {
  let ds = @pls.pls1_single_response_dataset()
  let y = ds.y.unwrap()
  let cv_sim = @pls.cross_validate_pls(
    ds.x,
    y,
    4,
    algorithm=Simpls,
    scaling=AutoScale,
    strategy=LeaveOneOut,
  ).unwrap()
  let cv_nip = @pls.cross_validate_pls(
    ds.x,
    y,
    4,
    algorithm=Nipals,
    scaling=AutoScale,
    strategy=LeaveOneOut,
  ).unwrap()
  assert_eq(cv_sim.best_n_components, cv_nip.best_n_components)
  for i in 0..<4 {
    assert_true(
      @pls.abs_f64(cv_sim.metrics[i].rmsep - cv_nip.metrics[i].rmsep) < 1.0e-11,
    )
    assert_true(
      @pls.abs_f64(cv_sim.metrics[i].q2 - cv_nip.metrics[i].q2) < 1.0e-11,
    )
  }
}

///|
test "pls: transform_x matches training scores and rejects shape mismatch" {
  let ds = @pls.pls1_single_response_dataset()
  let y = ds.y.unwrap()
  let m = @pls.fit_pls_simpls(ds.x, y, 3).unwrap()
  let t_proj = m.transform_x(ds.x).unwrap()
  assert_true(t_proj.max_abs_diff(m.x_scores).unwrap() < 1.0e-12)

  let bad_x = @pls.Matrix::zeros(4, ds.x.cols + 1).unwrap()
  match m.predict(bad_x) {
    Err(InvalidDimension(_)) => ()
    _ => fail("Expected InvalidDimension on feature mismatch")
  }
}

///|
test "pls audit: quality gate failure sets certified=false with concrete finding" {
  let ds = @pls.pls1_single_response_dataset()
  let y = ds.y.unwrap()
  let m = @pls.fit_pls_simpls(ds.x, y, 2).unwrap()
  let cert_fail = @pls.audit_pls(
    ds.x,
    y,
    m,
    min_q2=Some(0.999999),
    max_rmsep=Some(1.0e-6),
  ).unwrap()
  assert_false(cert_fail.certified)
  assert_true(cert_fail.findings.length() >= 2)
}

///|
test "pls diff: snapshot diff gate passes matching models and flags regression drift" {
  let ds = @pls.nir_wide_calibration_dataset()
  let y = ds.y.unwrap()
  let m4 = @pls.fit_pls_simpls(ds.x, y, 4).unwrap()
  let cv = @pls.cross_validate_pls(ds.x, y, 4, algorithm=Simpls).unwrap()
  let snap_base = @pls.snapshot_from_pls(m4, ds.x_names, cv_opt=Some(cv))
  let rep_ok = @pls.diff_pls_snapshots(snap_base, snap_base).unwrap()
  assert_true(rep_ok.passed)
  assert_eq(rep_ok.top_vip_rank_changes, 0)

  let m2 = @pls.fit_pls_simpls(ds.x, y, 2).unwrap()
  let snap_reg = @pls.snapshot_from_pls(m2, ds.x_names, cv_opt=Some(cv))
  let rep_fail = @pls.diff_pls_snapshots(
    snap_base,
    snap_reg,
    tol_metric=1.0e-3,
    tol_vip=1.0e-3,
  ).unwrap()
  assert_false(rep_fail.passed)
  assert_true(rep_fail.findings.length() >= 1)
}
