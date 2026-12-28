///|
/// Configuration for Partial Least Squares (`PLS1` / `PLS2`) calibration.
#derive(Debug, Eq, ToJson)
pub(all) struct PlsConfig {
  n_components : Int32
  algorithm : PlsAlgorithm
  scaling : ScalingMode
  max_iter : Int32
  tol : Double
}

///|
/// Default PLS configuration (`Simpls` or `Nipals`, `AutoScale`, `max_iter = 500`, `tol = 1e-12`).
pub fn PlsConfig::default(
  n_components : Int32,
  algorithm~ : PlsAlgorithm = Nipals,
  scaling~ : ScalingMode = AutoScale,
) -> PlsConfig {
  { n_components, algorithm, scaling, max_iter: 500, tol: 1.0e-12, }
}

///|
/// Fitted Partial Least Squares regression model (`PLS1` when `n_targets == 1`, `PLS2` when `n_targets > 1`).
#derive(Debug, Eq, ToJson)
pub(all) struct PlsModel {
  algorithm : PlsAlgorithm
  n_samples : Int32
  n_features : Int32
  n_targets : Int32
  n_components : Int32
  x_scaler : ScalerParams
  y_scaler : ScalerParams
  /// X-scores `T (n x A)`. Orthonormal (`T^T T = I`) under `Simpls`, mutually orthogonal under `Nipals`.
  x_scores : Matrix
  /// Y-scores `U (n x A)`.
  y_scores : Matrix
  /// X-loadings `P (p x A)`.
  x_loadings : Matrix
  /// Y-loadings `Q (m x A)`.
  y_loadings : Matrix
  /// Unit-normalized X-weights `W (p x A)`.
  x_weights : Matrix
  /// Y-weights `C (m x A)` (equals `y_loadings` in regression mode).
  y_weights : Matrix
  /// X-rotations `W* (p x A)` mapping scaled `X_0` directly to X-scores `T = X_0 * W*`.
  x_rotations : Matrix
  /// Regression coefficient matrix `B_scaled (p x m)` in scaled `(X_0 -> Y_0)` coordinates.
  coef_scaled : Matrix
  /// Regression coefficient matrix `B (p x m)` in original physical `(X -> Y)` coordinates: `Y_hat = X * B + 1 * intercept^T`.
  coef : Matrix
  /// Intercept vector `b_0 (m)` in original physical `Y` coordinates.
  intercept : Array[Double]
  /// Variable Importance in Projection (`VIP`) scores of length `p` (mean of squared VIP equals 1.0).
  vip_scores : Array[Double]
  /// Cumulative fraction of scaled `X` variance explained (`R^2_X`).
  r2_x : Double
  /// Cumulative fraction of `Y` variance explained (`R^2_Y`).
  r2_y : Double
  /// Per-target `R^2_Y` values of length `m`.
  r2_y_per_target : Array[Double]
  /// Overall calibration Root Mean Squared Error (`RMSEC`) across all samples and targets.
  rmsec : Double
  /// Per-target `RMSEC` values of length `m`.
  rmsec_per_target : Array[Double]
  /// Number of NIPALS iterations per component (`1` for SIMPLS).
  n_iter : Array[Int32]
}

///|
/// Cross-validation summary for a single candidate latent component count `n_components`.
#derive(Debug, Eq, ToJson)
pub(all) struct PlsCvFoldMetric {
  n_components : Int32
  press : Double
  rmsep : Double
  q2 : Double
  rmsep_per_target : Array[Double]
  q2_per_target : Array[Double]
}

///|
/// Full cross-validation sweep across `1 .. max_components`, selecting the optimal latent dimensionality.
#derive(Debug, Eq, ToJson)
pub(all) struct PlsCvResult {
  algorithm : PlsAlgorithm
  scaling : ScalingMode
  strategy : CvStrategy
  n_samples : Int32
  n_features : Int32
  n_targets : Int32
  max_components : Int32
  metrics : Array[PlsCvFoldMetric]
  best_n_components : Int32
  best_rmsep : Double
  best_q2 : Double
}

///|
fn validate_pls_inputs(
  x : Matrix,
  y : Matrix,
  cfg : PlsConfig,
) -> Result[Unit, PlsError] {
  if x.rows != y.rows {
    return Err(
      InvalidDimension(
        "PLS sample count mismatch: X has " +
        x.rows.to_string() +
        " rows, Y has " +
        y.rows.to_string() +
        " rows",
      ),
    )
  }
  if x.rows < 2 {
    return Err(
      InvalidDimension(
        "PLS requires at least 2 samples (got " + x.rows.to_string() + ")",
      ),
    )
  }
  let max_rank = if x.rows - 1 < x.cols { x.rows - 1 } else { x.cols }
  if cfg.n_components < 1 || cfg.n_components > max_rank {
    return Err(
      InvalidParameters(
        "n_components (" +
        cfg.n_components.to_string() +
        ") must be in [1, min(n - 1, p) = " +
        max_rank.to_string() +
        "]",
      ),
    )
  }
  if cfg.max_iter < 1 || !is_finite(cfg.tol) || cfg.tol <= 0.0 {
    return Err(
      InvalidParameters("PLS requires max_iter >= 1 and finite tol > 0"),
    )
  }
  Ok(())
}

///|
fn canonical_sign_of_vec(v : Array[Double]) -> Double {
  let mut max_abs = 0.0
  let mut sgn = 1.0
  for x in v {
    let ax = abs_f64(x)
    if ax > max_abs + 1.0e-15 {
      max_abs = ax
      sgn = if x < 0.0 { -1.0 } else { 1.0 }
    }
  }
  sgn
}

///|
fn pack_columns(cols : Array[Array[Double]], nrows : Int32) -> Matrix {
  let ncols = cols.length()
  let data = Array::make(nrows * ncols, 0.0)
  for j in 0..<ncols {
    let col = cols[j]
    for i in 0..<nrows {
      data[i * ncols + j] = col[i]
    }
  }
  { rows: nrows, cols: ncols, data, }
}

///|
fn compute_vip_scores(
  p : Int32,
  t_cols : Array[Array[Double]],
  q_cols : Array[Array[Double]],
  w_cols : Array[Array[Double]],
) -> Array[Double] {
  let a_cnt = t_cols.length()
  let ssy = Array::make(a_cnt, 0.0)
  let mut total_ssy = 0.0
  for a in 0..<a_cnt {
    let tn = vec_norm2(t_cols[a])
    let qn = vec_norm2(q_cols[a])
    let s = tn * tn * qn * qn
    ssy[a] = s
    total_ssy = total_ssy + s
  }
  if total_ssy <= 1.0e-30 {
    return Array::make(p, 0.0)
  }
  let vip = Array::make(p, 0.0)
  let p_f = p.to_double()
  for j in 0..<p {
    let mut num = 0.0
    for a in 0..<a_cnt {
      let w_norm = vec_norm2(w_cols[a])
      if w_norm > 1.0e-30 {
        let wn = w_cols[a][j] / w_norm
        num = num + ssy[a] * wn * wn
      }
    }
    vip[j] = (p_f * num / total_ssy).sqrt()
  }
  vip
}

///|
fn compute_y_fit_metrics(
  y_true : Matrix,
  y_pred : Matrix,
) -> (Double, Array[Double], Double, Array[Double]) {
  let n = y_true.rows
  let m = y_true.cols
  let r2_per = Array::make(m, 0.0)
  let rmse_per = Array::make(m, 0.0)
  let mut total_sse = 0.0
  let mut total_tss = 0.0
  let n_f = n.to_double()
  for col in 0..<m {
    let mut mean_y = 0.0
    for i in 0..<n {
      mean_y = mean_y + y_true.data[i * m + col]
    }
    mean_y = mean_y / n_f
    let mut sse = 0.0
    let mut tss = 0.0
    for i in 0..<n {
      let yt = y_true.data[i * m + col]
      let yp = y_pred.data[i * m + col]
      let err = yt - yp
      sse = sse + err * err
      let dev = yt - mean_y
      tss = tss + dev * dev
    }
    total_sse = total_sse + sse
    total_tss = total_tss + tss
    rmse_per[col] = (sse / n_f).sqrt()
    r2_per[col] = if tss > 1.0e-30 { 1.0 - sse / tss } else { 1.0 }
  }
  let rmsec = (total_sse / (n * m).to_double()).sqrt()
  let r2_y = if total_tss > 1.0e-30 { 1.0 - total_sse / total_tss } else { 1.0 }
  (r2_y, r2_per, rmsec, rmse_per)
}

///|
fn finalize_pls_model(
  algorithm : PlsAlgorithm,
  x : Matrix,
  y : Matrix,
  x0 : Matrix,
  x_scaler : ScalerParams,
  y_scaler : ScalerParams,
  t_cols : Array[Array[Double]],
  u_cols : Array[Array[Double]],
  p_cols : Array[Array[Double]],
  q_cols : Array[Array[Double]],
  w_cols : Array[Array[Double]],
  x_rotations : Matrix,
  n_iter : Array[Int32],
) -> Result[PlsModel, PlsError] {
  let n = x.rows
  let p = x.cols
  let m = y.cols
  let a_cnt = t_cols.length()
  let x_scores = pack_columns(t_cols, n)
  let y_scores = pack_columns(u_cols, n)
  let x_loadings = pack_columns(p_cols, p)
  let y_loadings = pack_columns(q_cols, m)
  let x_weights = pack_columns(w_cols, p)
  let y_weights = y_loadings

  let coef_scaled = match mat_mul_t(x_rotations, y_loadings) {
    Ok(b) => b
    Err(e) => return Err(e)
  }

  let coef_data = Array::make(p * m, 0.0)
  for j in 0..<p {
    let sx = x_scaler.scale[j]
    for r in 0..<m {
      let sy = y_scaler.scale[r]
      coef_data[j * m + r] = coef_scaled.data[j * m + r] * sy / sx
    }
  }
  let coef : Matrix = { rows: p, cols: m, data: coef_data, }

  let intercept = Array::make(m, 0.0)
  for r in 0..<m {
    let mut dot_xb = 0.0
    for j in 0..<p {
      dot_xb = dot_xb + x_scaler.mean[j] * coef.data[j * m + r]
    }
    intercept[r] = y_scaler.mean[r] - dot_xb
  }

  // R^2_X = 1 - ||X_0 - T P^T||_F^2 / ||X_0||_F^2
  let x_hat = match mat_mul_t(x_scores, x_loadings) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let x_resid = match mat_sub(x0, x_hat) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let x0_ss = x0.frobenius_norm_sq()
  let r2_x = if x0_ss > 1.0e-30 {
    1.0 - x_resid.frobenius_norm_sq() / x0_ss
  } else {
    1.0
  }

  // Cancellation-free predictions on training X to compute R^2_Y and RMSEC
  let y0_hat = match mat_mul(x0, coef_scaled) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let y_pred = match inverse_transform_matrix(y0_hat, y_scaler) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let (r2_y, r2_y_per_target, rmsec, rmsec_per_target) = compute_y_fit_metrics(
    y, y_pred,
  )
  let vip_scores = compute_vip_scores(p, t_cols, q_cols, w_cols)

  Ok({
    algorithm,
    n_samples: n,
    n_features: p,
    n_targets: m,
    n_components: a_cnt,
    x_scaler,
    y_scaler,
    x_scores,
    y_scores,
    x_loadings,
    y_loadings,
    x_weights,
    y_weights,
    x_rotations,
    coef_scaled,
    coef,
    intercept,
    vip_scores,
    r2_x,
    r2_y,
    r2_y_per_target,
    rmsec,
    rmsec_per_target,
    n_iter,
  })
}

///|
/// Fit Partial Least Squares regression via Wold NIPALS (regression-mode deflation,
/// aligned with `scikit-learn` `PLSRegression`). Supports both `PLS1` (`m == 1`) and `PLS2` (`m > 1`).
pub fn fit_pls_nipals(
  x : Matrix,
  y : Matrix,
  n_components : Int32,
  scaling~ : ScalingMode = AutoScale,
  max_iter~ : Int32 = 500,
  tol~ : Double = 1.0e-12,
) -> Result[PlsModel, PlsError] {
  let cfg : PlsConfig = {
    n_components,
    algorithm: Nipals,
    scaling,
    max_iter,
    tol,
  }
  match validate_pls_inputs(x, y, cfg) {
    Ok(_) => ()
    Err(e) => return Err(e)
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
  let y0 = match transform_matrix(y, y_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }

  let n = x.rows
  let p = x.cols
  let m = y.cols
  let mut xk : Matrix = { rows: n, cols: p, data: x0.data.copy(), }
  let mut yk : Matrix = { rows: n, cols: m, data: y0.data.copy(), }

  let t_cols : Array[Array[Double]] = []
  let u_cols : Array[Array[Double]] = []
  let p_cols : Array[Array[Double]] = []
  let q_cols : Array[Array[Double]] = []
  let w_cols : Array[Array[Double]] = []
  let n_iter_arr : Array[Int32] = []

  for comp in 0..<n_components {
    // Select first non-zero column of Y_k as initial y_score (matching scikit-learn)
    let mut init_col = -1
    for col in 0..<m {
      let mut ss = 0.0
      for i in 0..<n {
        let v = yk.data[i * m + col]
        ss = ss + v * v
      }
      if ss > 1.0e-28 {
        init_col = col
        break
      }
    }
    if init_col < 0 {
      return Err(
        SingularMatrix(
          "Deflated Y_k vanished at NIPALS component " +
          (comp + 1).to_string() +
          "; reduce n_components",
        ),
      )
    }
    let mut u = match yk.col(init_col) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let mut w = Array::make(p, 0.0)
    let mut t = Array::make(n, 0.0)
    let mut c = Array::make(m, 0.0)
    let mut iters = 0
    let mut converged = false

    for it in 1..<=max_iter {
      iters = it
      let u_ss = match vec_dot(u, u) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      if u_ss <= 1.0e-30 {
        return Err(SingularMatrix("Zero y_score norm during NIPALS iteration"))
      }
      let w_raw = match mat_t_vec_mul(xk, u) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      let w_norm = vec_norm2(w_raw)
      if w_norm <= 1.0e-15 {
        return Err(
          SingularMatrix(
            "Zero X-weight norm at NIPALS component " + (comp + 1).to_string(),
          ),
        )
      }
      let w_new = Array::makei(p, fn(j) { w_raw[j] / w_norm })
      let t_new = match mat_vec_mul(xk, w_new) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      let t_ss = match vec_dot(t_new, t_new) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      if t_ss <= 1.0e-30 {
        return Err(
          SingularMatrix(
            "Zero X-score variance at NIPALS component " +
            (comp + 1).to_string(),
          ),
        )
      }
      let yt_t = match mat_t_vec_mul(yk, t_new) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      let c_new = Array::makei(m, fn(r) { yt_t[r] / t_ss })
      let c_ss = match vec_dot(c_new, c_new) {
        Ok(v) => v
        Err(e) => return Err(e)
      }

      if m == 1 {
        w = w_new
        t = t_new
        c = c_new
        converged = true
        break
      }

      let mut diff_sq = 0.0
      for j in 0..<p {
        let d = w_new[j] - w[j]
        diff_sq = diff_sq + d * d
      }
      w = w_new
      t = t_new
      c = c_new
      if c_ss > 1.0e-30 {
        let y_c = match mat_vec_mul(yk, c) {
          Ok(v) => v
          Err(e) => return Err(e)
        }
        u = Array::makei(n, fn(i) { y_c[i] / c_ss })
      }
      if it > 1 && diff_sq.sqrt() < tol {
        converged = true
        break
      }
    }
    if !converged {
      return Err(
        ConvergenceFailure(
          "NIPALS failed to converge at component " +
          (comp + 1).to_string() +
          " within " +
          max_iter.to_string() +
          " iterations",
        ),
      )
    }

    // Deterministic sign canonicalization on w
    let sgn = canonical_sign_of_vec(w)
    if sgn < 0.0 {
      for j in 0..<p {
        w[j] = -w[j]
      }
      for i in 0..<n {
        t[i] = -t[i]
        u[i] = -u[i]
      }
      for r in 0..<m {
        c[r] = -c[r]
      }
    }

    let t_ss = match vec_dot(t, t) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let xt_t = match mat_t_vec_mul(xk, t) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let p_vec = Array::makei(p, fn(j) { xt_t[j] / t_ss })
    let yt_t = match mat_t_vec_mul(yk, t) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let q_vec = Array::makei(m, fn(r) { yt_t[r] / t_ss })

    // Regression-mode deflation: X_{k+1} = X_k - t p^T, Y_{k+1} = Y_k - t q^T
    let x_next = xk.data.copy()
    for i in 0..<n {
      let ti = t[i]
      let base = i * p
      for j in 0..<p {
        x_next[base + j] = x_next[base + j] - ti * p_vec[j]
      }
    }
    xk = { rows: n, cols: p, data: x_next, }

    let y_next = yk.data.copy()
    for i in 0..<n {
      let ti = t[i]
      let base = i * m
      for r in 0..<m {
        y_next[base + r] = y_next[base + r] - ti * q_vec[r]
      }
    }
    yk = { rows: n, cols: m, data: y_next, }

    t_cols.push(t)
    u_cols.push(u)
    p_cols.push(p_vec)
    q_cols.push(q_vec)
    w_cols.push(w)
    n_iter_arr.push(iters)
  }

  // Rotation matrix W* = W * (P^T * W)^{-1}
  let p_mat = pack_columns(p_cols, p)
  let w_mat = pack_columns(w_cols, p)
  let ptw = match mat_t_mul(p_mat, w_mat) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let ptw_inv = match mat_inverse(ptw) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let x_rotations = match mat_mul(w_mat, ptw_inv) {
    Ok(v) => v
    Err(e) => return Err(e)
  }

  finalize_pls_model(
    Nipals,
    x,
    y,
    x0,
    x_scaler,
    y_scaler,
    t_cols,
    u_cols,
    p_cols,
    q_cols,
    w_cols,
    x_rotations,
    n_iter_arr,
  )
}

///|
/// Fit Partial Least Squares regression via de Jong (1993) SIMPLS with two-pass
/// Modified Gram-Schmidt orthonormal basis deflation (`T^T T = I`).
/// Fast on wide spectral matrices (`p >> n`), and mathematically identical to NIPALS
/// regression coefficients on `PLS1` (`m == 1`) to machine precision (`< 1e-11`).
pub fn fit_pls_simpls(
  x : Matrix,
  y : Matrix,
  n_components : Int32,
  scaling~ : ScalingMode = AutoScale,
) -> Result[PlsModel, PlsError] {
  let cfg : PlsConfig = {
    n_components,
    algorithm: Simpls,
    scaling,
    max_iter: 1,
    tol: 1.0e-12,
  }
  match validate_pls_inputs(x, y, cfg) {
    Ok(_) => ()
    Err(e) => return Err(e)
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
  let y0 = match transform_matrix(y, y_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }

  let n = x.rows
  let p = x.cols
  let m = y.cols

  // Cross-product matrix S = X_0^T * Y_0 (p x m)
  let mut s_mat = match mat_t_mul(x0, y0) {
    Ok(v) => v
    Err(e) => return Err(e)
  }

  let v_basis : Array[Array[Double]] = []
  let r_cols : Array[Array[Double]] = []
  let w_cols : Array[Array[Double]] = []
  let t_cols : Array[Array[Double]] = []
  let u_cols : Array[Array[Double]] = []
  let p_cols : Array[Array[Double]] = []
  let q_cols : Array[Array[Double]] = []
  let n_iter_arr : Array[Int32] = []

  for comp in 0..<n_components {
    // Dominant left singular direction r of S (p x m)
    let r_vec = if m == 1 {
      match s_mat.col(0) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
    } else {
      // Dominant eigenvector of S^T * S (m x m) -> r = S * q_dom
      let sts = match mat_t_mul(s_mat, s_mat) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      let eig = match symmetric_eigen(sts) {
        Ok(e) => e
        Err(e) => return Err(e)
      }
      let q_dom = match eig.eigenvectors.col(0) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      match mat_vec_mul(s_mat, q_dom) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
    }

    // Two-pass Gram-Schmidt re-orthogonalization of r against V guarantees T^T T = I to ~1e-15
    for _ in 0..<2 {
      for vk in v_basis {
        let dot = match vec_dot(vk, r_vec) {
          Ok(v) => v
          Err(e) => return Err(e)
        }
        for j in 0..<p {
          r_vec[j] = r_vec[j] - dot * vk[j]
        }
      }
    }

    let r_norm0 = vec_norm2(r_vec)
    if r_norm0 <= 1.0e-15 {
      return Err(
        SingularMatrix(
          "SIMPLS cross-product covariance vanished at component " +
          (comp + 1).to_string() +
          "; reduce n_components",
        ),
      )
    }

    // Deterministic sign canonicalization
    let sgn = canonical_sign_of_vec(r_vec)
    if sgn < 0.0 {
      for j in 0..<p {
        r_vec[j] = -r_vec[j]
      }
    }

    let t = match mat_vec_mul(x0, r_vec) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    // Remove numerical floating-point mean drift from t
    let mut t_mean = 0.0
    for ti in t {
      t_mean = t_mean + ti
    }
    t_mean = t_mean / n.to_double()
    for i in 0..<n {
      t[i] = t[i] - t_mean
    }

    let t_norm = vec_norm2(t)
    if t_norm <= 1.0e-14 {
      return Err(
        SingularMatrix(
          "Zero SIMPLS X-score norm at component " + (comp + 1).to_string(),
        ),
      )
    }
    for i in 0..<n {
      t[i] = t[i] / t_norm
    }
    for j in 0..<p {
      r_vec[j] = r_vec[j] / t_norm
    }

    // Normalized weight vector for VIP calculation
    let rn = vec_norm2(r_vec)
    let w_unit = Array::makei(p, fn(j) { r_vec[j] / rn })

    // Loadings p = X_0^T t, q = Y_0^T t, y-score u = Y_0 q orthogonalized against previous T
    let p_vec = match mat_t_vec_mul(x0, t) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let q_vec = match mat_t_vec_mul(y0, t) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let u_vec = match mat_vec_mul(y0, q_vec) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    for tk in t_cols {
      let dot = match vec_dot(tk, u_vec) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      for i in 0..<n {
        u_vec[i] = u_vec[i] - dot * tk[i]
      }
    }

    // Two-pass Modified Gram-Schmidt on v = p against previous V columns
    let v_vec = p_vec.copy()
    for _ in 0..<2 {
      for vk in v_basis {
        let dot = match vec_dot(vk, v_vec) {
          Ok(v) => v
          Err(e) => return Err(e)
        }
        for j in 0..<p {
          v_vec[j] = v_vec[j] - dot * vk[j]
        }
      }
    }
    let v_norm = vec_norm2(v_vec)
    if v_norm <= 1.0e-15 {
      return Err(
        SingularMatrix(
          "Linearly dependent SIMPLS loading basis at component " +
          (comp + 1).to_string(),
        ),
      )
    }
    for j in 0..<p {
      v_vec[j] = v_vec[j] / v_norm
    }

    // Deflate S <- S - v (v^T S)
    let vt_s = match mat_t_vec_mul(s_mat, v_vec) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let s_next = s_mat.data.copy()
    for j in 0..<p {
      let vj = v_vec[j]
      let base = j * m
      for r in 0..<m {
        s_next[base + r] = s_next[base + r] - vj * vt_s[r]
      }
    }
    s_mat = { rows: p, cols: m, data: s_next, }

    v_basis.push(v_vec)
    r_cols.push(r_vec)
    w_cols.push(w_unit)
    t_cols.push(t)
    u_cols.push(u_vec)
    p_cols.push(p_vec)
    q_cols.push(q_vec)
    n_iter_arr.push(1)
  }

  let x_rotations = pack_columns(r_cols, p)
  finalize_pls_model(
    Simpls,
    x,
    y,
    x0,
    x_scaler,
    y_scaler,
    t_cols,
    u_cols,
    p_cols,
    q_cols,
    w_cols,
    x_rotations,
    n_iter_arr,
  )
}

///|
/// Unified entry point dispatching `fit_pls_nipals` or `fit_pls_simpls` from `PlsConfig`.
pub fn fit_pls(
  x : Matrix,
  y : Matrix,
  cfg : PlsConfig,
) -> Result[PlsModel, PlsError] {
  match cfg.algorithm {
    Nipals =>
      fit_pls_nipals(
        x,
        y,
        cfg.n_components,
        scaling=cfg.scaling,
        max_iter=cfg.max_iter,
        tol=cfg.tol,
      )
    Simpls => fit_pls_simpls(x, y, cfg.n_components, scaling=cfg.scaling)
  }
}

///|
/// Project new predictor matrix `x_new` into the PLS latent X-score space `T_new = X_new_scaled * W*`.
pub fn PlsModel::transform_x(
  self : PlsModel,
  x_new : Matrix,
) -> Result[Matrix, PlsError] {
  if x_new.cols != self.n_features {
    return Err(
      InvalidDimension(
        "PlsModel::transform_x feature count " +
        x_new.cols.to_string() +
        " != fitted " +
        self.n_features.to_string(),
      ),
    )
  }
  let x0 = match transform_matrix(x_new, self.x_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  mat_mul(x0, self.x_rotations)
}

///|
/// Predict target responses `Y_hat` in original physical units using the cancellation-free
/// centered/scaled formulation `((X_new - x_mean) / x_scale) * B_scaled * y_scale + y_mean`
/// (mathematically identical to `X_new * B + 1 * intercept^T` without offset cancellation).
pub fn PlsModel::predict(
  self : PlsModel,
  x_new : Matrix,
) -> Result[Matrix, PlsError] {
  if x_new.cols != self.n_features {
    return Err(
      InvalidDimension(
        "PlsModel::predict feature count " +
        x_new.cols.to_string() +
        " != fitted " +
        self.n_features.to_string(),
      ),
    )
  }
  let x0 = match transform_matrix(x_new, self.x_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let y0_hat = match mat_mul(x0, self.coef_scaled) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  inverse_transform_matrix(y0_hat, self.y_scaler)
}

///|
/// Build deterministic fold assignments (`0 .. k-1`) for `n` samples.
fn build_cv_folds(
  n : Int32,
  strategy : CvStrategy,
) -> Result[(Int32, Array[Int32]), PlsError] {
  match strategy {
    LeaveOneOut => {
      if n < 3 {
        return Err(
          InvalidDimension("LeaveOneOut CV requires at least 3 samples"),
        )
      }
      Ok((n, Array::makei(n, fn(i) { i })))
    }
    KFold(k, seed_opt) => {
      if k < 2 || k > n {
        return Err(
          InvalidParameters(
            "KFold requires 2 <= k <= n (got k=" +
            k.to_string() +
            ", n=" +
            n.to_string() +
            ")",
          ),
        )
      }
      let order = Array::makei(n, fn(i) { i })
      match seed_opt {
        None => ()
        Some(seed) => {
          let rng = SplitMix64::new(seed)
          // Fisher-Yates shuffle using deterministic SplitMix64
          for idx in 0..<(n - 1) {
            let i = n - 1 - idx
            let j = (rng.next_u64() % (i + 1).to_uint64()).to_int()
            let tmp = order[i]
            order[i] = order[j]
            order[j] = tmp
          }
        }
      }
      let folds = Array::make(n, 0)
      for pos in 0..<n {
        folds[order[pos]] = pos % k
      }
      Ok((k, folds))
    }
  }
}

///|
/// Deterministic leak-free K-fold or Leave-One-Out cross-validation for PLS component selection.
/// Inside every fold, preprocessing scalers and the PLS model are fit strictly on training rows.
/// Returns per-component PRESS, RMSEP, and `Q^2` together with the parsimonious optimal component count.
pub fn cross_validate_pls(
  x : Matrix,
  y : Matrix,
  max_components : Int32,
  algorithm~ : PlsAlgorithm = Simpls,
  scaling~ : ScalingMode = AutoScale,
  strategy~ : CvStrategy = KFold(5, None),
) -> Result[PlsCvResult, PlsError] {
  if x.rows != y.rows {
    return Err(InvalidDimension("cross_validate_pls X/Y row mismatch"))
  }
  let n = x.rows
  let p = x.cols
  let m = y.cols
  let (k, fold_id) = match build_cv_folds(n, strategy) {
    Ok(pair) => pair
    Err(e) => return Err(e)
  }

  // Compute minimum training fold size to bound max_components safely
  let mut min_train = n
  for f in 0..<k {
    let mut train_cnt = 0
    for i in 0..<n {
      if fold_id[i] != f {
        train_cnt = train_cnt + 1
      }
    }
    if train_cnt < min_train {
      min_train = train_cnt
    }
  }
  let max_allowed = if min_train - 1 < p { min_train - 1 } else { p }
  if max_components < 1 || max_components > max_allowed {
    return Err(
      InvalidParameters(
        "max_components (" +
        max_components.to_string() +
        ") must be in [1, " +
        max_allowed.to_string() +
        "] for the smallest CV training fold (" +
        min_train.to_string() +
        " rows)",
      ),
    )
  }

  // Total sum of squares TSS per target and overall
  let y_means = Array::make(m, 0.0)
  for i in 0..<n {
    for r in 0..<m {
      y_means[r] = y_means[r] + y.data[i * m + r]
    }
  }
  for r in 0..<m {
    y_means[r] = y_means[r] / n.to_double()
  }
  let tss_per = Array::make(m, 0.0)
  let mut total_tss = 0.0
  for i in 0..<n {
    for r in 0..<m {
      let dev = y.data[i * m + r] - y_means[r]
      tss_per[r] = tss_per[r] + dev * dev
      total_tss = total_tss + dev * dev
    }
  }

  let metrics : Array[PlsCvFoldMetric] = []
  let mut best_a = 1
  let mut best_rmsep = 1.0e300
  let mut best_q2 = -1.0e300

  for a in 1..<=max_components {
    let press_per = Array::make(m, 0.0)
    let mut total_press = 0.0

    for f in 0..<k {
      let train_idx : Array[Int32] = []
      let val_idx : Array[Int32] = []
      for i in 0..<n {
        if fold_id[i] == f {
          val_idx.push(i)
        } else {
          train_idx.push(i)
        }
      }
      if val_idx.length() == 0 {
        continue
      }
      let x_tr = match x.select_rows(train_idx) {
        Ok(mat) => mat
        Err(e) => return Err(e)
      }
      let y_tr = match y.select_rows(train_idx) {
        Ok(mat) => mat
        Err(e) => return Err(e)
      }
      let x_va = match x.select_rows(val_idx) {
        Ok(mat) => mat
        Err(e) => return Err(e)
      }
      let y_va = match y.select_rows(val_idx) {
        Ok(mat) => mat
        Err(e) => return Err(e)
      }
      let cfg = PlsConfig::default(a, algorithm~, scaling~)
      let model = match fit_pls(x_tr, y_tr, cfg) {
        Ok(mod) => mod
        Err(e) => return Err(e)
      }
      let y_hat = match model.predict(x_va) {
        Ok(pred) => pred
        Err(e) => return Err(e)
      }
      for i in 0..<val_idx.length() {
        let base = i * m
        for r in 0..<m {
          let err = y_va.data[base + r] - y_hat.data[base + r]
          let e2 = err * err
          press_per[r] = press_per[r] + e2
          total_press = total_press + e2
        }
      }
    }

    let rmsep = (total_press / (n * m).to_double()).sqrt()
    let q2 = if total_tss > 1.0e-30 {
      1.0 - total_press / total_tss
    } else {
      1.0
    }
    let rmsep_per = Array::makei(m, fn(r) {
      (press_per[r] / n.to_double()).sqrt()
    })
    let q2_per = Array::makei(m, fn(r) {
      if tss_per[r] > 1.0e-30 {
        1.0 - press_per[r] / tss_per[r]
      } else {
        1.0
      }
    })
    metrics.push({
      n_components: a,
      press: total_press,
      rmsep,
      q2,
      rmsep_per_target: rmsep_per,
      q2_per_target: q2_per,
    })
    if rmsep < best_rmsep - 1.0e-12 {
      best_rmsep = rmsep
      best_q2 = q2
      best_a = a
    }
  }

  Ok({
    algorithm,
    scaling,
    strategy,
    n_samples: n,
    n_features: p,
    n_targets: m,
    max_components,
    metrics,
    best_n_components: best_a,
    best_rmsep,
    best_q2,
  })
}
