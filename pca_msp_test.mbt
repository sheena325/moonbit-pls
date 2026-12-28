///|
test "pca-msp: reactor calibration variance decomposition, loadings, and UCL certification" {
  let bundle = @pls.reactor_msp_dataset()
  let model = @pls.fit_pca_msp(bundle.train.x, 3, scaling=AutoScale).unwrap()
  assert_true(model.cumulative_explained_variance > 0.98)
  assert_true(model.t2_ucl_95 > 0.0 && model.t2_ucl_99 > model.t2_ucl_95)
  assert_true(model.t2_phase2_ucl_95 > model.t2_ucl_95)
  assert_true(model.spe_ucl_95 > 0.0 && model.spe_ucl_99 > model.spe_ucl_95)

  let cert = @pls.audit_pca_msp(bundle.train.x, model).unwrap()
  assert_true(cert.certified)
  assert_true(cert.loading_ortho_err < 1.0e-12)
  assert_true(cert.variance_decomp_err < 1.0e-12)
  assert_true(cert.t2_contrib_sum_err < 1.0e-12)
  assert_true(cert.spe_contrib_sum_err < 1.0e-12)
}

///|
test "pca-msp: industrial reactor fault detection distinguishes Normal, T^2 load shift, and SPE sensor fault" {
  let bundle = @pls.reactor_msp_dataset()
  let model = @pls.fit_pca_msp(bundle.train.x, 3, scaling=AutoScale).unwrap()
  let mon = model.monitor(bundle.monitor.x, use_phase2_limits=true).unwrap()
  assert_eq(mon.samples.length(), 12)
  // Batches 0..5: Normal
  for i in 0..<6 {
    assert_eq(mon.samples[i].overall_status, @pls.Normal)
  }
  // Batches 6..8: Load shifts along normal subspace -> Hotelling T^2 Alarm
  for i in 6..<9 {
    assert_eq(mon.samples[i].t2_status, @pls.Alarm)
  }
  // Batches 9..11: Sensor correlation faults -> SPE Alarm
  for i in 9..<12 {
    assert_eq(mon.samples[i].spe_status, @pls.Alarm)
  }
}

///|
test "pca-msp: Westerhuis fault contributions pinpoint exact faulty reactor sensors" {
  let bundle = @pls.reactor_msp_dataset()
  let model = @pls.fit_pca_msp(bundle.train.x, 3, scaling=AutoScale).unwrap()
  let mon = model.monitor(bundle.monitor.x, use_phase2_limits=true).unwrap()
  // Batch 9 (index 9): fault injected on sensor 5 (catalyst_conc)
  assert_eq(mon.samples[9].top_spe_fault_var, 5)
  // Batch 10 (index 10): fault injected on sensor 7 (cooling_valve)
  assert_eq(mon.samples[10].top_spe_fault_var, 7)
  // Batch 11 (index 11): negative fault injected on sensor 5 (catalyst_conc)
  assert_eq(mon.samples[11].top_spe_fault_var, 5)

  // Verify exact additive decomposition across every monitored batch
  for s in mon.samples {
    let mut t2_s = 0.0
    for v in s.t2_contributions {
      t2_s = t2_s + v
    }
    let mut spe_s = 0.0
    for v in s.spe_contributions {
      spe_s = spe_s + v
    }
    assert_true(@pls.abs_f64(t2_s - s.t2) < 1.0e-12)
    assert_true(@pls.abs_f64(spe_s - s.spe) < 1.0e-12)
  }
}

///|
test "pca-msp: AutoScale sensor unit invariance (< 1e-12)" {
  let bundle = @pls.reactor_msp_dataset()
  let m1 = @pls.fit_pca_msp(bundle.train.x, 3, scaling=AutoScale).unwrap()
  let mon1 = m1.monitor(bundle.monitor.x).unwrap()

  // Rescale each sensor channel to completely different engineering units
  let scales = [1.8, 1.8, 100.0, 0.01667, 10.0, 1000.0, 1.0, 0.01]
  let offsets = [32.0, 32.0, 0.0, 5.0, -10.0, 0.0, 0.0, 0.0]
  let tr_d = bundle.train.x.data.copy()
  let mo_d = bundle.monitor.x.data.copy()
  let p = bundle.train.x.cols
  for i in 0..<bundle.train.x.rows {
    for j in 0..<p {
      tr_d[i * p + j] = tr_d[i * p + j] * scales[j] + offsets[j]
    }
  }
  for i in 0..<bundle.monitor.x.rows {
    for j in 0..<p {
      mo_d[i * p + j] = mo_d[i * p + j] * scales[j] + offsets[j]
    }
  }
  let x_tr2 = @pls.Matrix::new(bundle.train.x.rows, p, tr_d).unwrap()
  let x_mo2 = @pls.Matrix::new(bundle.monitor.x.rows, p, mo_d).unwrap()
  let m2 = @pls.fit_pca_msp(x_tr2, 3, scaling=AutoScale).unwrap()
  let mon2 = m2.monitor(x_mo2).unwrap()

  assert_true(@pls.abs_f64(m1.t2_ucl_99 - m2.t2_ucl_99) < 1.0e-12)
  assert_true(@pls.abs_f64(m1.spe_ucl_99 - m2.spe_ucl_99) < 1.0e-12)
  for i in 0..<mon1.samples.length() {
    assert_true(@pls.abs_f64(mon1.samples[i].t2 - mon2.samples[i].t2) < 1.0e-11)
    assert_true(
      @pls.abs_f64(mon1.samples[i].spe - mon2.samples[i].spe) < 1.0e-11,
    )
  }
}

///|
test "pca-msp: full-rank PCA (zero residual variance) stays finite and certified" {
  let bundle = @pls.reactor_msp_dataset()
  let model = @pls.fit_pca_msp(bundle.train.x, 8, scaling=AutoScale).unwrap()
  assert_true(@pls.abs_f64(model.cumulative_explained_variance - 1.0) < 1.0e-12)
  assert_eq(model.spe_ucl_95, 0.0)
  assert_eq(model.spe_ucl_99, 0.0)
  let cert = @pls.audit_pca_msp(bundle.train.x, model).unwrap()
  assert_true(cert.certified)
}

///|
test "pca-msp: fail-closed parameter and dimension validation" {
  let bundle = @pls.reactor_msp_dataset()
  match @pls.fit_pca_msp(bundle.train.x, 0) {
    Err(InvalidParameters(_)) => ()
    _ => fail("Expected InvalidParameters for n_components=0")
  }
  match @pls.fit_pca_msp(bundle.train.x, 3, alpha_warn=0.01, alpha_alarm=0.05) {
    Err(InvalidParameters(_)) => ()
    _ => fail("Expected InvalidParameters when alpha_warn <= alpha_alarm")
  }
}
