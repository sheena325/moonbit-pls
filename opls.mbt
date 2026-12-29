///|
/// Fitted Orthogonal Partial Least Squares (`OPLS`, Trygg & Wold 2002) model for
/// single-response calibration (`Y` is `n x 1`). Separates `X_0` into one predictive
/// latent component `(t_p, p_p, w_p, q_p)` and `n_ortho` orthogonal systematic-variation
/// components `(T_o, P_o, W_o)` strictly orthogonal to `y`, while preserving exact
/// prediction equivalence to `(n_ortho + 1)`-component PLS1.
#derive(Debug, Eq, ToJson)
pub(all) struct OplsModel {
  n_samples : Int32
  n_features : Int32
  n_ortho : Int32
  x_scaler : ScalerParams
  y_scaler : ScalerParams
  /// Predictive X-weight `w_p (p)` (unit norm).
  w_pred : Array[Double]
  /// Predictive X-score `t_p (n)` on orthogonally filtered `X_filt`.
  t_pred : Array[Double]
  /// Predictive X-loading `p_p (p)`.
  p_pred : Array[Double]
  /// Predictive Y-loading scalar `q_p`.
  q_pred : Double
  /// Orthogonal X-weights `W_o (p x K)` with `W_o^T w_p = 0`.
  w_ortho : Matrix
  /// Orthogonal X-scores `T_o (n x K)` with `T_o^T y_0 = 0`.
  t_ortho : Matrix
  /// Orthogonal X-loadings `P_o (p x K)`.
  p_ortho : Matrix
  /// Orthogonally filtered scaled predictor matrix `X_filt = X_0 - T_o P_o^T (n x p)`.
  x_filtered : Matrix
  /// S-Plot covariance coordinates `p_cov[j] = cov(X_0[:, j], t_p)` (length `p`, Wiklund et al. 2008).
  s_plot_cov : Array[Double]
  /// S-Plot correlation coordinates `p_corr[j] = corr(X_0[:, j], t_p)` in `[-1, 1]` (length `p`).
  s_plot_corr : Array[Double]
  /// Regression coefficients `B_scaled (p x 1)` in scaled coordinates.
  coef_scaled : Matrix
  /// Regression coefficients `B (p x 1)` in original physical `(X -> Y)` units.
  coef : Matrix
  /// Intercept `b_0` in original physical `Y` units.
  intercept : Double
  /// Fraction of scaled `X_0` variance explained by the predictive component.
  r2_x_predictive : Double
  /// Fraction of scaled `X_0` variance explained by the orthogonal components.
  r2_x_orthogonal : Double
  /// Total fraction of scaled `X_0` variance explained (`1 - ||E||_F^2 / ||X_0||_F^2`).
  r2_x_total : Double
  /// Fraction of `Y` variance explained (`R^2_Y`).
  r2_y : Double
  /// Root Mean Squared Error of Calibration (`RMSEC`).
  rmsec : Double
}

///|
/// Independent mathematical integrity certificate for a fitted `OplsModel`.
#derive(Debug, Eq, ToJson)
pub(all) struct OplsAuditCertificate {
  certified : Bool
  n_samples : Int32
  n_features : Int32
  n_ortho : Int32
  /// Maximum `|w_o,k^T w_p|` across all orthogonal components.
  weight_ortho_err : Double
  /// Maximum normalized cosine `|t_o,k^T y_0| / (||t_o,k|| ||y_0||)` across orthogonal scores.
  score_y_ortho_err : Double
  /// Exact Trygg & Wold prediction equivalence `||B_OPLS - B_PLS1(K+1)||_inf` against SIMPLS PLS1.
  pls1_equiv_coef_diff : Double
  /// Consistency between orthogonal-filter prediction and physical `X * B + b_0`.
  filter_pred_err : Double
  /// Maximum violation of `|s_plot_corr[j]| <= 1.0`.
  s_plot_corr_bound_err : Double
  r2_x_predictive : Double
  r2_x_orthogonal : Double
  r2_y : Double
  rmsec : Double
  fingerprint_sha256 : String
  findings : Array[String]
}

///|
/// Fit Orthogonal Partial Least Squares (`OPLS`, Trygg & Wold 2002) for single-response
/// `y (n x 1)` with `n_ortho >= 1` orthogonal components (total latent rank `n_ortho + 1`).
pub fn fit_opls(
  x : Matrix,
  y : Matrix,
  n_ortho : Int32,
  scaling~ : ScalingMode = AutoScale,
) -> Result[OplsModel, PlsError] {
  if x.rows != y.rows {
    return Err(
      InvalidDimension(
        "fit_opls sample count mismatch: X has " +
        x.rows.to_string() +
        " rows, Y has " +
        y.rows.to_string() +
        " rows",
      ),
    )
  }
  if y.cols != 1 {
    return Err(
      InvalidDimension(
        "fit_opls requires single-response Y (n x 1), got " +
        y.cols.to_string() +
        " target columns",
      ),
    )
  }
  if x.rows < 3 {
    return Err(InvalidDimension("fit_opls requires at least 3 samples"))
  }
  let max_rank = if x.rows - 1 < x.cols { x.rows - 1 } else { x.cols }
  if n_ortho < 1 || n_ortho + 1 > max_rank {
    return Err(
      InvalidParameters(
        "fit_opls n_ortho (" +
        n_ortho.to_string() +
        ") must satisfy 1 <= n_ortho <= min(n - 1, p) - 1 = " +
        (max_rank - 1).to_string(),
      ),
    )
  }

  let x_scaler = match fit_scaler(x, scaling, ddof=1) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let y_scaler = match fit_scaler(y, scaling, ddof=1) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let x0 = match transform_matrix(x, x_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let y0_mat = match transform_matrix(y, y_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }

  let n = x.rows
  let p = x.cols
  let y0 = match y0_mat.col(0) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let y0_ss = match vec_dot(y0, y0) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  if y0_ss <= 1.0e-30 {
    return Err(SingularMatrix("Zero variance response vector Y in fit_opls"))
  }

  // Predictive weight w_p = X_0^T y_0 / ||X_0^T y_0|| (invariant across orthogonal deflations)
  let w_raw = match mat_t_vec_mul(x0, y0) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let w_norm = vec_norm2(w_raw)
  if w_norm <= 1.0e-15 {
    return Err(SingularMatrix("Zero X^T y covariance in fit_opls"))
  }
  let w_pred = Array::makei(p, fn(j) { w_raw[j] / w_norm })

  let x_filt : Matrix = { rows: n, cols: p, data: x0.data.copy(), }
  let w_o_cols : Array[Array[Double]] = []
  let t_o_cols : Array[Array[Double]] = []
  let p_o_cols : Array[Array[Double]] = []

  for comp in 0..<n_ortho {
    let t_tmp = match mat_vec_mul(x_filt, w_pred) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let t_ss = match vec_dot(t_tmp, t_tmp) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    if t_ss <= 1.0e-30 {
      return Err(
        SingularMatrix(
          "Zero predictive score variance during OPLS orthogonal deflation " +
          (comp + 1).to_string(),
        ),
      )
    }
    let xt_t = match mat_t_vec_mul(x_filt, t_tmp) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let p_tmp = Array::makei(p, fn(j) { xt_t[j] / t_ss })

    // Orthogonal weight w_o = p_tmp - (w_pred^T p_tmp) * w_pred (two-pass MGS against w_pred)
    let w_o = p_tmp.copy()
    for _ in 0..<2 {
      let proj = match vec_dot(w_pred, w_o) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      for j in 0..<p {
        w_o[j] = w_o[j] - proj * w_pred[j]
      }
    }
    let wo_norm = vec_norm2(w_o)
    if wo_norm <= 1.0e-14 {
      return Err(
        SingularMatrix(
          "No remaining orthogonal systematic variation at OPLS component " +
          (comp + 1).to_string() +
          "; reduce n_ortho",
        ),
      )
    }
    for j in 0..<p {
      w_o[j] = w_o[j] / wo_norm
    }
    let sgn = canonical_sign_of_vec(w_o)
    if sgn < 0.0 {
      for j in 0..<p {
        w_o[j] = -w_o[j]
      }
    }

    let t_o = match mat_vec_mul(x_filt, w_o) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let to_ss = match vec_dot(t_o, t_o) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    if to_ss <= 1.0e-30 {
      return Err(
        SingularMatrix(
          "Zero orthogonal score variance at OPLS component " +
          (comp + 1).to_string(),
        ),
      )
    }
    let xt_to = match mat_t_vec_mul(x_filt, t_o) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let p_o = Array::makei(p, fn(j) { xt_to[j] / to_ss })

    // Deflate orthogonal variation from X_filt
    for i in 0..<n {
      let toi = t_o[i]
      let base = i * p
      for j in 0..<p {
        x_filt.data[base + j] = x_filt.data[base + j] - toi * p_o[j]
      }
    }

    w_o_cols.push(w_o)
    t_o_cols.push(t_o)
    p_o_cols.push(p_o)
  }

  // Fit 1-component predictive PLS on orthogonally filtered X_filt
  let t_pred = match mat_vec_mul(x_filt, w_pred) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let tp_ss = match vec_dot(t_pred, t_pred) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  if tp_ss <= 1.0e-30 {
    return Err(SingularMatrix("Zero predictive score variance in fit_opls"))
  }
  let xf_tp = match mat_t_vec_mul(x_filt, t_pred) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let p_pred = Array::makei(p, fn(j) { xf_tp[j] / tp_ss })
  let y0_tp = match vec_dot(y0, t_pred) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let q_pred = y0_tp / tp_ss

  // Exact back-propagated regression coefficient vector in scaled coordinates:
  // y0_hat = x_filt * (q_pred * w_pred) = x0 * (prod_k (I - w_{o,k} p_{o,k}^T)) * (q_pred * w_pred)
  let b_std = Array::makei(p, fn(j) { q_pred * w_pred[j] })
  for rev in 0..<n_ortho {
    let k = n_ortho - 1 - rev
    let proj = match vec_dot(p_o_cols[k], b_std) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let wo = w_o_cols[k]
    for j in 0..<p {
      b_std[j] = b_std[j] - proj * wo[j]
    }
  }
  let coef_scaled : Matrix = { rows: p, cols: 1, data: b_std, }

  let sy = y_scaler.scale[0]
  let coef_data = Array::makei(p, fn(j) { b_std[j] * sy / x_scaler.scale[j] })
  let coef : Matrix = { rows: p, cols: 1, data: coef_data, }
  let mut dot_xb = 0.0
  for j in 0..<p {
    dot_xb = dot_xb + x_scaler.mean[j] * coef_data[j]
  }
  let intercept = y_scaler.mean[0] - dot_xb

  // S-Plot coordinates (Wiklund et al. 2008): cov(X_0[:, j], t_p) and corr(X_0[:, j], t_p)
  let dof = (n - 1).to_double()
  let mut tp_mean = 0.0
  for v in t_pred {
    tp_mean = tp_mean + v
  }
  tp_mean = tp_mean / n.to_double()
  let mut tp_var_ss = 0.0
  for v in t_pred {
    let d = v - tp_mean
    tp_var_ss = tp_var_ss + d * d
  }
  let tp_std = (tp_var_ss / dof).sqrt()
  let s_plot_cov = Array::make(p, 0.0)
  let s_plot_corr = Array::make(p, 0.0)
  for j in 0..<p {
    let mut xj_mean = 0.0
    for i in 0..<n {
      xj_mean = xj_mean + x0.data[i * p + j]
    }
    xj_mean = xj_mean / n.to_double()
    let mut cov_ss = 0.0
    let mut xj_ss = 0.0
    for i in 0..<n {
      let dx = x0.data[i * p + j] - xj_mean
      let dt = t_pred[i] - tp_mean
      cov_ss = cov_ss + dx * dt
      xj_ss = xj_ss + dx * dx
    }
    let cov_val = cov_ss / dof
    let xj_std = (xj_ss / dof).sqrt()
    s_plot_cov[j] = cov_val
    s_plot_corr[j] = if xj_std > 1.0e-15 && tp_std > 1.0e-15 {
      clamp_f64(cov_val / (xj_std * tp_std), -1.0, 1.0)
    } else {
      0.0
    }
  }

  // Variance explained breakdown: X_0 = t_p p_p^T + T_o P_o^T + E
  let w_ortho = pack_columns(w_o_cols, p)
  let t_ortho = pack_columns(t_o_cols, n)
  let p_ortho = pack_columns(p_o_cols, p)

  let x0_ss = x0.frobenius_norm_sq()
  let mut pred_ss = 0.0
  let mut ortho_ss = 0.0
  let mut resid_ss = 0.0
  let to_po = match mat_mul_t(t_ortho, p_ortho) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  for i in 0..<n {
    let tpi = t_pred[i]
    let base = i * p
    for j in 0..<p {
      let x_pred_ij = tpi * p_pred[j]
      let x_ortho_ij = to_po.data[base + j]
      let e_ij = x0.data[base + j] - x_pred_ij - x_ortho_ij
      pred_ss = pred_ss + x_pred_ij * x_pred_ij
      ortho_ss = ortho_ss + x_ortho_ij * x_ortho_ij
      resid_ss = resid_ss + e_ij * e_ij
    }
  }
  let r2_x_predictive = if x0_ss > 1.0e-30 { pred_ss / x0_ss } else { 0.0 }
  let r2_x_orthogonal = if x0_ss > 1.0e-30 { ortho_ss / x0_ss } else { 0.0 }
  let r2_x_total = if x0_ss > 1.0e-30 { 1.0 - resid_ss / x0_ss } else { 1.0 }

  // Calibration Y fit metrics (cancellation-free via scaled x_filt)
  let y_pred_data = Array::makei(n, fn(i) {
    t_pred[i] * q_pred * sy + y_scaler.mean[0]
  })
  let y_pred_mat : Matrix = { rows: n, cols: 1, data: y_pred_data, }
  let (r2_y, _r2_per, rmsec, _rmsec_per) = compute_y_fit_metrics(y, y_pred_mat)

  Ok({
    n_samples: n,
    n_features: p,
    n_ortho,
    x_scaler,
    y_scaler,
    w_pred,
    t_pred,
    p_pred,
    q_pred,
    w_ortho,
    t_ortho,
    p_ortho,
    x_filtered: x_filt,
    s_plot_cov,
    s_plot_corr,
    coef_scaled,
    coef,
    intercept,
    r2_x_predictive,
    r2_x_orthogonal,
    r2_x_total,
    r2_y,
    rmsec,
  })
}

///|
/// Remove the `n_ortho` orthogonal systematic-variation components from new samples `x_new`,
/// returning `(x_filtered_scaled, t_ortho_new)`.
pub fn OplsModel::filter_orthogonal(
  self : OplsModel,
  x_new : Matrix,
) -> Result[(Matrix, Matrix), PlsError] {
  if x_new.cols != self.n_features {
    return Err(
      InvalidDimension(
        "OplsModel::filter_orthogonal expects " +
        self.n_features.to_string() +
        " features, got " +
        x_new.cols.to_string(),
      ),
    )
  }
  let e_mat = match transform_matrix(x_new, self.x_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let n = x_new.rows
  let p = self.n_features
  let k_cnt = self.n_ortho
  let to_cols : Array[Array[Double]] = []
  for k in 0..<k_cnt {
    let wo = match self.w_ortho.col(k) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let po = match self.p_ortho.col(k) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let to = match mat_vec_mul(e_mat, wo) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    for i in 0..<n {
      let toi = to[i]
      let base = i * p
      for j in 0..<p {
        e_mat.data[base + j] = e_mat.data[base + j] - toi * po[j]
      }
    }
    to_cols.push(to)
  }
  Ok((e_mat, pack_columns(to_cols, n)))
}

///|
/// Predict response values `Y_hat (n_new x 1)` for `x_new` via orthogonal filtering + predictive projection.
pub fn OplsModel::predict(
  self : OplsModel,
  x_new : Matrix,
) -> Result[Matrix, PlsError] {
  let (x_filt, _to) = match self.filter_orthogonal(x_new) {
    Ok(pair) => pair
    Err(e) => return Err(e)
  }
  let tp = match mat_vec_mul(x_filt, self.w_pred) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let sy = self.y_scaler.scale[0]
  let ym = self.y_scaler.mean[0]
  let data = Array::makei(x_new.rows, fn(i) { tp[i] * self.q_pred * sy + ym })
  Ok({ rows: x_new.rows, cols: 1, data, })
}

///|
/// Independently audit a fitted `OplsModel` against `(x, y)`.
/// Verifies weight orthogonality `W_o^T w_p = 0`, orthogonal-score zero-covariance `T_o^T y_0 = 0`,
/// exact Trygg & Wold coefficient equivalence to `(n_ortho + 1)`-component SIMPLS PLS1,
/// filter-vs-physical prediction consistency, and S-Plot correlation bounds.
pub fn audit_opls(
  x : Matrix,
  y : Matrix,
  model : OplsModel,
  tol~ : Double = 1.0e-11,
) -> Result[OplsAuditCertificate, PlsError] {
  if x.rows != model.n_samples ||
    x.cols != model.n_features ||
    y.rows != model.n_samples ||
    y.cols != 1 {
    return Err(InvalidDimension("audit_opls input matrices do not match model"))
  }
  let findings : Array[String] = []
  let k_cnt = model.n_ortho

  // 1. W_o^T w_p == 0
  let mut weight_ortho_err = 0.0
  for k in 0..<k_cnt {
    let wo = match model.w_ortho.col(k) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let d = match vec_dot(wo, model.w_pred) {
      Ok(v) => abs_f64(v)
      Err(e) => return Err(e)
    }
    if d > weight_ortho_err {
      weight_ortho_err = d
    }
  }
  if !is_finite(weight_ortho_err) || weight_ortho_err >= tol {
    findings.push(
      "OPLS orthogonal weight check |W_o^T w_p|=" +
      weight_ortho_err.to_string() +
      " >= tol=" +
      tol.to_string(),
    )
  }

  // 2. T_o^T y_0 == 0
  let y0_mat = match transform_matrix(y, model.y_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let y0 = match y0_mat.col(0) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let y0_norm = vec_norm2(y0)
  let mut score_y_ortho_err = 0.0
  for k in 0..<k_cnt {
    let to = match model.t_ortho.col(k) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let to_norm = vec_norm2(to)
    let dot_val = match vec_dot(to, y0) {
      Ok(v) => abs_f64(v)
      Err(e) => return Err(e)
    }
    let cos_err = if to_norm > 1.0e-30 && y0_norm > 1.0e-30 {
      dot_val / (to_norm * y0_norm)
    } else {
      1.0
    }
    if cos_err > score_y_ortho_err {
      score_y_ortho_err = cos_err
    }
  }
  if !is_finite(score_y_ortho_err) || score_y_ortho_err >= tol {
    findings.push(
      "OPLS orthogonal score Y-orthogonality error " +
      score_y_ortho_err.to_string() +
      " >= tol=" +
      tol.to_string(),
    )
  }

  // 3. Exact equivalence to (n_ortho + 1)-component SIMPLS PLS1
  let mut pls1_equiv_coef_diff = 0.0
  match fit_pls_simpls(x, y, k_cnt + 1, scaling=model.x_scaler.mode) {
    Ok(pls_ref) =>
      match model.coef.max_abs_diff(pls_ref.coef) {
        Ok(d) => pls1_equiv_coef_diff = d
        Err(e) => return Err(e)
      }
    Err(e) =>
      findings.push("OPLS reference PLS1 verification failed: " + e.to_string())
  }
  if !is_finite(pls1_equiv_coef_diff) || pls1_equiv_coef_diff >= tol {
    findings.push(
      "OPLS vs PLS1(K+1) coefficient mismatch: max_diff=" +
      pls1_equiv_coef_diff.to_string() +
      " >= tol=" +
      tol.to_string(),
    )
  }

  // 4. Filter-based prediction vs physical X * B + b_0
  let y_pred_filt = match model.predict(x) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let xb = match mat_mul(x, model.coef) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let phys_data = Array::makei(x.rows, fn(i) { xb.data[i] + model.intercept })
  let y_pred_phys : Matrix = { rows: x.rows, cols: 1, data: phys_data, }
  let filter_pred_err = match y_pred_filt.max_abs_diff(y_pred_phys) {
    Ok(d) => d
    Err(e) => return Err(e)
  }
  if !is_finite(filter_pred_err) ||
    filter_pred_err >= tol * max_f64(1.0, y.frobenius_norm()) {
    findings.push(
      "OPLS filter vs physical prediction mismatch: err=" +
      filter_pred_err.to_string(),
    )
  }

  // 5. S-Plot correlation bounds [-1, 1]
  let mut s_plot_corr_bound_err = 0.0
  for r in model.s_plot_corr {
    if !is_finite(r) {
      findings.push("Non-finite S-Plot correlation detected")
      s_plot_corr_bound_err = 1.0
    } else if abs_f64(r) > 1.0 {
      let ex = abs_f64(r) - 1.0
      if ex > s_plot_corr_bound_err {
        s_plot_corr_bound_err = ex
      }
    }
  }
  if s_plot_corr_bound_err >= tol {
    findings.push(
      "OPLS S-Plot correlation exceeded [-1, 1] by " +
      s_plot_corr_bound_err.to_string(),
    )
  }

  let certified = findings.length() == 0
  let fp_src = "OPLS|" +
    model.n_samples.to_string() +
    "x" +
    model.n_features.to_string() +
    "|K=" +
    k_cnt.to_string() +
    "|r2xp=" +
    format_fixed(model.r2_x_predictive, 8) +
    "|r2xo=" +
    format_fixed(model.r2_x_orthogonal, 8) +
    "|r2y=" +
    format_fixed(model.r2_y, 8)
  Ok({
    certified,
    n_samples: model.n_samples,
    n_features: model.n_features,
    n_ortho: k_cnt,
    weight_ortho_err,
    score_y_ortho_err,
    pls1_equiv_coef_diff,
    filter_pred_err,
    s_plot_corr_bound_err,
    r2_x_predictive: model.r2_x_predictive,
    r2_x_orthogonal: model.r2_x_orthogonal,
    r2_y: model.r2_y,
    rmsec: model.rmsec,
    fingerprint_sha256: sha256_hex(fp_src),
    findings,
  })
}
