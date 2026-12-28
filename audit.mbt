///|
/// Independent mathematical integrity certificate for a fitted PLS (`PLS1`/`PLS2`) model.
#derive(Debug, Eq, ToJson)
pub(all) struct PlsAuditCertificate {
  certified : Bool
  algorithm : PlsAlgorithm
  n_samples : Int32
  n_features : Int32
  n_targets : Int32
  n_components : Int32
  /// For SIMPLS: `||T^T T - I_A||_inf`. For NIPALS: max off-diagonal normalized cosine `|t_a^T t_b| / (||t_a|| ||t_b||)`.
  score_ortho_err : Double
  /// For PLS1 (`m == 1`): `||B_SIMPLS - B_NIPALS||_inf`. For PLS2 (`m > 1`): `0.0`.
  pls1_simpls_nipals_coef_diff : Double
  /// Normalization identity error `|(1/p) * sum_j VIP_j^2 - 1.0|`.
  vip_mean_sq_err : Double
  /// Consistency between physical `X * B + 1 * b_0^T` and scaled `(X_0 * B_std) * s_y + mean_y`.
  prediction_consistency_err : Double
  r2_x : Double
  r2_y : Double
  rmsec : Double
  cv_q2 : Double?
  cv_rmsep : Double?
  fingerprint_sha256 : String
  findings : Array[String]
}

///|
/// Independent mathematical integrity certificate for a fitted FastICA model.
#derive(Debug, Eq, ToJson)
pub(all) struct FastIcaAuditCertificate {
  certified : Bool
  algorithm : FastIcaAlgorithm
  contrast : FastIcaContrast
  n_samples : Int32
  n_features : Int32
  n_components : Int32
  /// `||(1/n) * Z^T Z - I_c||_inf`.
  whitening_cov_err : Double
  /// `||W * W^T - I_c||_inf`.
  unmixing_ortho_err : Double
  /// `||(1/n) * S^T S - I_c||_inf`.
  source_cov_err : Double
  /// `||X_c_proj - S * A^T||_inf` (equals `||X_c - S * A^T||_inf` when `c == p`).
  reconstruction_err : Double
  n_iter : Int32
  converged : Bool
  fingerprint_sha256 : String
  findings : Array[String]
}

///|
/// Independent mathematical integrity certificate for a fitted PCA-MSP model.
#derive(Debug, Eq, ToJson)
pub(all) struct PcaMspAuditCertificate {
  certified : Bool
  n_samples : Int32
  n_features : Int32
  n_components : Int32
  /// `||P^T P - I_a||_inf`.
  loading_ortho_err : Double
  /// Relative Pythagorean variance decomposition error `| ||X_0||_F^2 - (||T P^T||_F^2 + sum SPE_i) | / max(1, ||X_0||_F^2)`.
  variance_decomp_err : Double
  /// Maximum error across samples between `sum_j c_T2[i, j]` and `T^2_i`.
  t2_contrib_sum_err : Double
  /// Maximum error across samples between `sum_j c_SPE[i, j]` and `SPE_i`.
  spe_contrib_sum_err : Double
  t2_ucl_95 : Double
  t2_ucl_99 : Double
  spe_ucl_95 : Double
  spe_ucl_99 : Double
  cumulative_explained_variance : Double
  fingerprint_sha256 : String
  findings : Array[String]
}

///|
/// Compact calibration snapshot used by the CI regression `diff` gate.
#derive(Debug, Eq, ToJson)
pub(all) struct PlsCalibrationSnapshot {
  algorithm : String
  n_components : Int32
  r2_x : Double
  r2_y : Double
  rmsec : Double
  cv_q2 : Double
  cv_rmsep : Double
  feature_names : Array[String]
  vip_scores : Array[Double]
}

///|
/// Result of comparing a candidate PLS calibration snapshot against an approved baseline.
#derive(Debug, Eq, ToJson)
pub(all) struct PlsDiffReport {
  passed : Bool
  delta_r2_y : Double
  delta_rmsec : Double
  delta_cv_q2 : Double
  delta_cv_rmsep : Double
  max_vip_delta : Double
  baseline_top_vip : Array[String]
  candidate_top_vip : Array[String]
  top_vip_rank_changes : Int32
  findings : Array[String]
}

///|
fn max_identity_err(m : Matrix) -> Result[Double, PlsError] {
  if m.rows != m.cols {
    return Err(InvalidDimension("max_identity_err requires a square matrix"))
  }
  let n = m.rows
  let mut max_err = 0.0
  for i in 0..<n {
    for j in 0..<n {
      let target = if i == j { 1.0 } else { 0.0 }
      let e = abs_f64(m.data[i * n + j] - target)
      if e > max_err {
        max_err = e
      }
    }
  }
  Ok(max_err)
}

///|
/// Independently audit a fitted `PlsModel` against its training matrices `(x, y)` and optional
/// cross-validation summary `cv_opt`. Never swallows errors; sets `certified = false` and populates
/// concrete diagnostic `findings` whenever any mathematical invariant or quality threshold fails.
pub fn audit_pls(
  x : Matrix,
  y : Matrix,
  model : PlsModel,
  cv_opt~ : PlsCvResult? = None,
  min_q2~ : Double? = None,
  max_rmsep~ : Double? = None,
  tol~ : Double = 1.0e-11,
) -> Result[PlsAuditCertificate, PlsError] {
  if x.rows != model.n_samples ||
    x.cols != model.n_features ||
    y.rows != model.n_samples ||
    y.cols != model.n_targets {
    return Err(
      InvalidDimension("audit_pls input matrices do not match model shape"),
    )
  }
  let findings : Array[String] = []

  // 1. Score orthogonality / orthonormality check
  let ttt = match mat_t_mul(model.x_scores, model.x_scores) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let score_ortho_err = match model.algorithm {
    Simpls =>
      match max_identity_err(ttt) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
    Nipals => {
      let a = model.n_components
      let mut max_cos = 0.0
      for i in 0..<a {
        let di = ttt.data[i * a + i].sqrt()
        for j in (i + 1)..<a {
          let dj = ttt.data[j * a + j].sqrt()
          if di > 1.0e-30 && dj > 1.0e-30 {
            let cos_ij = abs_f64(ttt.data[i * a + j]) / (di * dj)
            if cos_ij > max_cos {
              max_cos = cos_ij
            }
          }
        }
      }
      max_cos
    }
  }
  if !is_finite(score_ortho_err) || score_ortho_err >= tol {
    findings.push(
      "PLS score orthogonality/orthonormality check failed: err=" +
      score_ortho_err.to_string() +
      " >= tol=" +
      tol.to_string(),
    )
  }

  // 2. PLS1 exact SIMPLS-vs-NIPALS coefficient equivalence check
  let mut coef_diff = 0.0
  if model.n_targets == 1 {
    let counterpart_res = match model.algorithm {
      Simpls =>
        fit_pls_nipals(x, y, model.n_components, scaling=model.x_scaler.mode)
      Nipals =>
        fit_pls_simpls(x, y, model.n_components, scaling=model.x_scaler.mode)
    }
    match counterpart_res {
      Ok(other) =>
        match model.coef.max_abs_diff(other.coef) {
          Ok(d) => coef_diff = d
          Err(e) => return Err(e)
        }
      Err(e) =>
        findings.push(
          "PLS1 counterpart algorithm verification failed: " + e.to_string(),
        )
    }
    if !is_finite(coef_diff) || coef_diff >= tol {
      findings.push(
        "PLS1 SIMPLS-vs-NIPALS coefficient mismatch: max_diff=" +
        coef_diff.to_string() +
        " >= tol=" +
        tol.to_string(),
      )
    }
  }

  // 3. VIP mean-squared normalization identity: (1/p) * sum VIP_j^2 == 1.0
  let mut vip_sq_sum = 0.0
  for v in model.vip_scores {
    if !is_finite(v) || v < 0.0 {
      findings.push("Non-finite or negative VIP score detected")
    }
    vip_sq_sum = vip_sq_sum + v * v
  }
  let vip_mean_sq_err = if model.n_features > 0 {
    abs_f64(vip_sq_sum / model.n_features.to_double() - 1.0)
  } else {
    1.0
  }
  if !is_finite(vip_mean_sq_err) || vip_mean_sq_err >= tol {
    findings.push(
      "VIP mean-square identity |(1/p) sum VIP^2 - 1| = " +
      vip_mean_sq_err.to_string() +
      " >= tol=" +
      tol.to_string(),
    )
  }

  // 4. Prediction consistency: physical (X B + b0) vs scaled ((X - mean_x)/s_x B_std * s_y + mean_y)
  let y_pred_scaled = match model.predict(x) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let xb = match mat_mul(x, model.coef) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let phys_data = xb.data.copy()
  for i in 0..<x.rows {
    let base = i * model.n_targets
    for r in 0..<model.n_targets {
      phys_data[base + r] = phys_data[base + r] + model.intercept[r]
    }
  }
  let y_pred_phys : Matrix = {
    rows: x.rows,
    cols: model.n_targets,
    data: phys_data,
  }
  let pred_err = match y_pred_phys.max_abs_diff(y_pred_scaled) {
    Ok(d) => d
    Err(e) => return Err(e)
  }
  if !is_finite(pred_err) || pred_err >= tol * max_f64(1.0, y.frobenius_norm()) {
    findings.push(
      "Physical vs scaled PLS prediction mismatch: err=" + pred_err.to_string(),
    )
  }

  // 5. Optional CV quality thresholds
  let mut cv_q2_opt : Double? = None
  let mut cv_rmsep_opt : Double? = None
  match cv_opt {
    Some(cv) => {
      let mut found = false
      for m_entry in cv.metrics {
        if m_entry.n_components == model.n_components {
          cv_q2_opt = Some(m_entry.q2)
          cv_rmsep_opt = Some(m_entry.rmsep)
          found = true
          break
        }
      }
      if !found {
        cv_q2_opt = Some(cv.best_q2)
        cv_rmsep_opt = Some(cv.best_rmsep)
      }
    }
    None => ()
  }
  match min_q2 {
    Some(req_q2) => {
      let observed = match cv_q2_opt {
        Some(q) => q
        None => model.r2_y
      }
      if observed < req_q2 {
        findings.push(
          "Quality gate failed: Q^2/R^2_Y=" +
          format_fixed(observed, 6) +
          " < min_q2=" +
          format_fixed(req_q2, 6),
        )
      }
    }
    None => ()
  }
  match max_rmsep {
    Some(req_rmsep) => {
      let observed = match cv_rmsep_opt {
        Some(r) => r
        None => model.rmsec
      }
      if observed > req_rmsep {
        findings.push(
          "Quality gate failed: RMSEP/RMSEC=" +
          format_fixed(observed, 6) +
          " > max_rmsep=" +
          format_fixed(req_rmsep, 6),
        )
      }
    }
    None => ()
  }

  let certified = findings.length() == 0
  let fp_src = "PLS|" +
    model.algorithm.to_string() +
    "|" +
    model.n_samples.to_string() +
    "x" +
    model.n_features.to_string() +
    "->" +
    model.n_targets.to_string() +
    "|A=" +
    model.n_components.to_string() +
    "|r2y=" +
    format_fixed(model.r2_y, 8) +
    "|rmsec=" +
    format_fixed(model.rmsec, 8) +
    "|vip0=" +
    format_fixed(model.vip_scores[0], 8)
  Ok({
    certified,
    algorithm: model.algorithm,
    n_samples: model.n_samples,
    n_features: model.n_features,
    n_targets: model.n_targets,
    n_components: model.n_components,
    score_ortho_err,
    pls1_simpls_nipals_coef_diff: coef_diff,
    vip_mean_sq_err,
    prediction_consistency_err: pred_err,
    r2_x: model.r2_x,
    r2_y: model.r2_y,
    rmsec: model.rmsec,
    cv_q2: cv_q2_opt,
    cv_rmsep: cv_rmsep_opt,
    fingerprint_sha256: sha256_hex(fp_src),
    findings,
  })
}

///|
/// Independently audit a fitted `FastIcaModel`: verifies whitening identity `Cov(Z) = I`,
/// orthogonal unmixing `W W^T = I`, unit-variance independent sources `Cov(S) = I`,
/// exact reconstruction `X_c_proj = S A^T`, and fixed-point convergence.
pub fn audit_fastica(
  x : Matrix,
  model : FastIcaModel,
  tol~ : Double = 1.0e-11,
) -> Result[FastIcaAuditCertificate, PlsError] {
  if x.rows != model.n_samples || x.cols != model.n_features {
    return Err(
      InvalidDimension("audit_fastica input matrix does not match model shape"),
    )
  }
  let findings : Array[String] = []
  let inv_n = 1.0 / model.n_samples.to_double()

  // 1. Whitening covariance: (1/n) Z^T Z == I_c
  let ztz = match mat_t_mul(model.whitened, model.whitened) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let z_cov = match mat_scale(ztz, inv_n) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let whitening_cov_err = match max_identity_err(z_cov) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  if !is_finite(whitening_cov_err) || whitening_cov_err >= tol {
    findings.push(
      "FastICA whitening covariance error " +
      whitening_cov_err.to_string() +
      " >= tol=" +
      tol.to_string(),
    )
  }

  // 2. Unmixing orthogonality: W * W^T == I_c
  let wwt = match mat_mul_t(model.w_orth, model.w_orth) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let unmixing_ortho_err = match max_identity_err(wwt) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  if !is_finite(unmixing_ortho_err) || unmixing_ortho_err >= tol {
    findings.push(
      "FastICA unmixing orthogonality error " +
      unmixing_ortho_err.to_string() +
      " >= tol=" +
      tol.to_string(),
    )
  }

  // 3. Source covariance: (1/n) S^T S == I_c
  let sts = match mat_t_mul(model.sources, model.sources) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let s_cov = match mat_scale(sts, inv_n) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let source_cov_err = match max_identity_err(s_cov) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  if !is_finite(source_cov_err) || source_cov_err >= tol {
    findings.push(
      "FastICA source covariance error " +
      source_cov_err.to_string() +
      " >= tol=" +
      tol.to_string(),
    )
  }

  // 4. Reconstruction identity: S * A^T == X_c (when c == p) or Z * (K^+)^T (when c < p)
  let sat = match mat_mul_t(model.sources, model.mixing) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let target_xc = if model.n_components == model.n_features {
    let xc_data = Array::make(x.rows * x.cols, 0.0)
    for i in 0..<x.rows {
      let base = i * x.cols
      for j in 0..<x.cols {
        xc_data[base + j] = x.data[base + j] - model.mean[j]
      }
    }
    { rows: x.rows, cols: x.cols, data: xc_data, }
  } else {
    match mat_mul_t(model.whitened, model.whitening_pinv) {
      Ok(m) => m
      Err(e) => return Err(e)
    }
  }
  let reconstruction_err = match target_xc.max_abs_diff(sat) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let recon_tol = tol * max_f64(1.0, target_xc.frobenius_norm())
  if !is_finite(reconstruction_err) || reconstruction_err >= recon_tol {
    findings.push(
      "FastICA reconstruction error ||X_c - S A^T||_inf = " +
      reconstruction_err.to_string() +
      " >= tol=" +
      recon_tol.to_string(),
    )
  }

  if !model.converged {
    findings.push(
      "FastICA did not converge within " +
      model.n_iter.to_string() +
      " iterations",
    )
  }

  let certified = findings.length() == 0
  let fp_src = "FASTICA|" +
    model.algorithm.to_string() +
    "|" +
    model.contrast.to_string() +
    "|" +
    model.n_samples.to_string() +
    "x" +
    model.n_features.to_string() +
    "|c=" +
    model.n_components.to_string() +
    "|iter=" +
    model.n_iter.to_string() +
    "|w00=" +
    format_fixed(model.w_orth.data[0], 8)
  Ok({
    certified,
    algorithm: model.algorithm,
    contrast: model.contrast,
    n_samples: model.n_samples,
    n_features: model.n_features,
    n_components: model.n_components,
    whitening_cov_err,
    unmixing_ortho_err,
    source_cov_err,
    reconstruction_err,
    n_iter: model.n_iter,
    converged: model.converged,
    fingerprint_sha256: sha256_hex(fp_src),
    findings,
  })
}

///|
/// Independently audit a fitted `PcaMspModel`: verifies loading orthonormality `P^T P = I`,
/// Pythagorean variance decomposition `||X_0||_F^2 = ||T P^T||_F^2 + sum SPE_i`,
/// exact Westerhuis variable fault contribution summation, and valid control limits.
pub fn audit_pca_msp(
  x : Matrix,
  model : PcaMspModel,
  tol~ : Double = 1.0e-11,
) -> Result[PcaMspAuditCertificate, PlsError] {
  if x.rows != model.n_samples || x.cols != model.n_features {
    return Err(
      InvalidDimension("audit_pca_msp input matrix does not match model shape"),
    )
  }
  let findings : Array[String] = []

  // 1. Loading orthonormality P^T P == I_a
  let ptp = match mat_t_mul(model.loadings, model.loadings) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let loading_ortho_err = match max_identity_err(ptp) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  if !is_finite(loading_ortho_err) || loading_ortho_err >= tol {
    findings.push(
      "PCA loading orthonormality error " +
      loading_ortho_err.to_string() +
      " >= tol=" +
      tol.to_string(),
    )
  }

  // 2. Pythagorean variance decomposition: ||X_0||_F^2 == ||T P^T||_F^2 + sum_i SPE_i
  let x0 = match transform_matrix(x, model.scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let x0_ss = x0.frobenius_norm_sq()
  let tpt = match mat_mul_t(model.scores, model.loadings) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let tpt_ss = tpt.frobenius_norm_sq()
  let mon = match model.monitor(x, use_phase2_limits=false) {
    Ok(r) => r
    Err(e) => return Err(e)
  }
  let mut spe_sum = 0.0
  let mut max_t2_contrib_err = 0.0
  let mut max_spe_contrib_err = 0.0
  for s in mon.samples {
    spe_sum = spe_sum + s.spe
    let mut c_t2_sum = 0.0
    for c in s.t2_contributions {
      if c < -1.0e-15 {
        findings.push("Negative Westerhuis T^2 variable contribution detected")
      }
      c_t2_sum = c_t2_sum + c
    }
    let e_t2 = abs_f64(c_t2_sum - s.t2)
    if e_t2 > max_t2_contrib_err {
      max_t2_contrib_err = e_t2
    }
    let mut c_spe_sum = 0.0
    for c in s.spe_contributions {
      if c < -1.0e-15 {
        findings.push("Negative SPE variable contribution detected")
      }
      c_spe_sum = c_spe_sum + c
    }
    let e_spe = abs_f64(c_spe_sum - s.spe)
    if e_spe > max_spe_contrib_err {
      max_spe_contrib_err = e_spe
    }
  }
  let variance_decomp_err = abs_f64(x0_ss - (tpt_ss + spe_sum)) /
    max_f64(1.0, x0_ss)
  if !is_finite(variance_decomp_err) || variance_decomp_err >= tol {
    findings.push(
      "PCA Pythagorean variance decomposition error " +
      variance_decomp_err.to_string() +
      " >= tol=" +
      tol.to_string(),
    )
  }
  if !is_finite(max_t2_contrib_err) ||
    max_t2_contrib_err >= tol * max_f64(1.0, model.t2_ucl_99) {
    findings.push(
      "Westerhuis T^2 variable contribution sum error " +
      max_t2_contrib_err.to_string(),
    )
  }
  if !is_finite(max_spe_contrib_err) ||
    max_spe_contrib_err >= tol * max_f64(1.0, model.spe_ucl_99) {
    findings.push(
      "SPE variable contribution sum error " + max_spe_contrib_err.to_string(),
    )
  }

  // 3. Monotonic positive control limits
  if !is_finite(model.t2_ucl_95) ||
    !is_finite(model.t2_ucl_99) ||
    model.t2_ucl_95 <= 0.0 ||
    model.t2_ucl_99 <= model.t2_ucl_95 {
    findings.push("Invalid or non-monotonic Hotelling T^2 control limits")
  }
  if !is_finite(model.spe_ucl_95) ||
    !is_finite(model.spe_ucl_99) ||
    model.spe_ucl_95 < 0.0 ||
    model.spe_ucl_99 < model.spe_ucl_95 {
    findings.push(
      "Invalid or non-monotonic Jackson-Mudholkar SPE control limits",
    )
  }

  let certified = findings.length() == 0
  let fp_src = "PCA_MSP|" +
    model.n_samples.to_string() +
    "x" +
    model.n_features.to_string() +
    "|a=" +
    model.n_components.to_string() +
    "|t2_95=" +
    format_fixed(model.t2_ucl_95, 8) +
    "|spe_95=" +
    format_fixed(model.spe_ucl_95, 8) +
    "|evr=" +
    format_fixed(model.cumulative_explained_variance, 8)
  Ok({
    certified,
    n_samples: model.n_samples,
    n_features: model.n_features,
    n_components: model.n_components,
    loading_ortho_err,
    variance_decomp_err,
    t2_contrib_sum_err: max_t2_contrib_err,
    spe_contrib_sum_err: max_spe_contrib_err,
    t2_ucl_95: model.t2_ucl_95,
    t2_ucl_99: model.t2_ucl_99,
    spe_ucl_95: model.spe_ucl_95,
    spe_ucl_99: model.spe_ucl_99,
    cumulative_explained_variance: model.cumulative_explained_variance,
    fingerprint_sha256: sha256_hex(fp_src),
    findings,
  })
}

///|
fn top_vip_feature_names(
  names : Array[String],
  vips : Array[Double],
  top_k : Int32,
) -> Array[String] {
  let p = vips.length()
  let k = if top_k < p { top_k } else { p }
  let order = Array::makei(p, fn(i) { i })
  for i in 1..<p {
    let key = order[i]
    let key_v = vips[key]
    let mut j = i - 1
    while j >= 0 && vips[order[j]] < key_v {
      order[j + 1] = order[j]
      j = j - 1
    }
    order[j + 1] = key
  }
  let out : Array[String] = []
  for i in 0..<k {
    let idx = order[i]
    if idx < names.length() {
      out.push(names[idx])
    } else {
      out.push("x_" + (idx + 1).to_string())
    }
  }
  out
}

///|
/// Build a `PlsCalibrationSnapshot` from a fitted `PlsModel`, feature names, and optional CV summary.
pub fn snapshot_from_pls(
  model : PlsModel,
  feature_names : Array[String],
  cv_opt~ : PlsCvResult? = None,
) -> PlsCalibrationSnapshot {
  let (cv_q2, cv_rmsep) = match cv_opt {
    Some(cv) => {
      let mut q = cv.best_q2
      let mut r = cv.best_rmsep
      for entry in cv.metrics {
        if entry.n_components == model.n_components {
          q = entry.q2
          r = entry.rmsep
          break
        }
      }
      (q, r)
    }
    None => (model.r2_y, model.rmsec)
  }
  {
    algorithm: model.algorithm.to_string(),
    n_components: model.n_components,
    r2_x: model.r2_x,
    r2_y: model.r2_y,
    rmsec: model.rmsec,
    cv_q2,
    cv_rmsep,
    feature_names: feature_names.copy(),
    vip_scores: model.vip_scores.copy(),
  }
}

///|
/// Compare two PLS calibration snapshots (`baseline` vs `candidate`) for CI regression gating.
/// Checks metric shifts (`R^2_Y`, `RMSEC`, `Q^2`, `RMSEP`), entrywise VIP drift, and top-k VIP ranking stability.
pub fn diff_pls_snapshots(
  baseline : PlsCalibrationSnapshot,
  candidate : PlsCalibrationSnapshot,
  tol_metric~ : Double = 1.0e-6,
  tol_vip~ : Double = 1.0e-4,
  top_k~ : Int32 = 5,
  max_rank_changes~ : Int32 = 0,
) -> Result[PlsDiffReport, PlsError] {
  if baseline.vip_scores.length() != candidate.vip_scores.length() {
    return Err(
      InvalidDimension(
        "diff_pls_snapshots feature count mismatch: " +
        baseline.vip_scores.length().to_string() +
        " vs " +
        candidate.vip_scores.length().to_string(),
      ),
    )
  }
  if !is_finite(tol_metric) ||
    tol_metric < 0.0 ||
    !is_finite(tol_vip) ||
    tol_vip < 0.0 ||
    top_k < 1 ||
    max_rank_changes < 0 {
    return Err(
      InvalidParameters("Invalid tolerance parameters in diff_pls_snapshots"),
    )
  }

  let delta_r2_y = abs_f64(candidate.r2_y - baseline.r2_y)
  let delta_rmsec = abs_f64(candidate.rmsec - baseline.rmsec)
  let delta_cv_q2 = abs_f64(candidate.cv_q2 - baseline.cv_q2)
  let delta_cv_rmsep = abs_f64(candidate.cv_rmsep - baseline.cv_rmsep)
  let mut max_vip_delta = 0.0
  for i in 0..<baseline.vip_scores.length() {
    let d = abs_f64(candidate.vip_scores[i] - baseline.vip_scores[i])
    if d > max_vip_delta {
      max_vip_delta = d
    }
  }
  let base_top = top_vip_feature_names(
    baseline.feature_names,
    baseline.vip_scores,
    top_k,
  )
  let cand_top = top_vip_feature_names(
    candidate.feature_names,
    candidate.vip_scores,
    top_k,
  )
  let mut rank_changes = 0
  let k = if base_top.length() < cand_top.length() {
    base_top.length()
  } else {
    cand_top.length()
  }
  for i in 0..<k {
    if base_top[i] != cand_top[i] {
      rank_changes = rank_changes + 1
    }
  }

  let findings : Array[String] = []
  if delta_r2_y > tol_metric {
    findings.push(
      "R^2_Y shifted by " +
      format_fixed(delta_r2_y, 6) +
      " > tol_metric=" +
      tol_metric.to_string(),
    )
  }
  if delta_rmsec > tol_metric {
    findings.push(
      "RMSEC shifted by " +
      format_fixed(delta_rmsec, 6) +
      " > tol_metric=" +
      tol_metric.to_string(),
    )
  }
  if delta_cv_q2 > tol_metric {
    findings.push(
      "CV Q^2 shifted by " +
      format_fixed(delta_cv_q2, 6) +
      " > tol_metric=" +
      tol_metric.to_string(),
    )
  }
  if delta_cv_rmsep > tol_metric {
    findings.push(
      "CV RMSEP shifted by " +
      format_fixed(delta_cv_rmsep, 6) +
      " > tol_metric=" +
      tol_metric.to_string(),
    )
  }
  if max_vip_delta > tol_vip {
    findings.push(
      "Max VIP drift " +
      format_fixed(max_vip_delta, 6) +
      " > tol_vip=" +
      tol_vip.to_string(),
    )
  }
  if rank_changes > max_rank_changes {
    findings.push(
      "Top-" +
      k.to_string() +
      " VIP ranking changed at " +
      rank_changes.to_string() +
      " position(s) (allowed: " +
      max_rank_changes.to_string() +
      ")",
    )
  }

  Ok({
    passed: findings.length() == 0,
    delta_r2_y,
    delta_rmsec,
    delta_cv_q2,
    delta_cv_rmsep,
    max_vip_delta,
    baseline_top_vip: base_top,
    candidate_top_vip: cand_top,
    top_vip_rank_changes: rank_changes,
    findings,
  })
}
