///|
/// Fitted `PLSSVD` cross-covariance singular value decomposition model aligned with
/// `scikit-learn` (`sklearn.cross_decomposition.PLSSVD`): projects two blocks `(X, Y)`
/// onto the top `n_components` maximum-covariance latent directions via thin SVD of `X_0^T Y_0`.
#derive(Debug, Eq, ToJson)
pub(all) struct PlsSvdModel {
  n_samples : Int32
  n_features : Int32
  n_targets : Int32
  n_components : Int32
  x_scaler : ScalerParams
  y_scaler : ScalerParams
  /// Left singular vectors `U_A (p x A)` for `X_0`.
  x_weights : Matrix
  /// Right singular vectors `V_A (m x A)` for `Y_0`.
  y_weights : Matrix
  /// Top `A` cross-covariance singular values `sigma_1 >= ... >= sigma_A`.
  singular_values : Array[Double]
  /// Fraction of total squared cross-covariance `sigma_k^2 / sum_j sigma_j^2` explained by each component.
  explained_covariance_ratio : Array[Double]
  /// Projected X-scores `T = X_0 * U_A (n x A)`.
  x_scores : Matrix
  /// Projected Y-scores `U = Y_0 * V_A (n x A)`.
  y_scores : Matrix
}

///|
/// Fitted symmetric `PLSCanonical` model aligned with `scikit-learn`
/// (`sklearn.cross_decomposition.PLSCanonical`, canonical-mode NIPALS where `Y_k`
/// is deflated symmetrically on `u_k` rather than `t_k`).
#derive(Debug, Eq, ToJson)
pub(all) struct PlsCanonicalModel {
  n_samples : Int32
  n_features : Int32
  n_targets : Int32
  n_components : Int32
  x_scaler : ScalerParams
  y_scaler : ScalerParams
  x_scores : Matrix
  y_scores : Matrix
  x_loadings : Matrix
  y_loadings : Matrix
  x_weights : Matrix
  y_weights : Matrix
  /// Direct projection `W* = W (P^T W)^{-1}` mapping `X_0` to `T`.
  x_rotations : Matrix
  /// Direct projection `C* = C (Q^T C)^{-1}` mapping `Y_0` to `U`.
  y_rotations : Matrix
  /// Regression coefficient matrix `B (p x m)` in original `(X -> Y)` physical units.
  coef : Matrix
  /// Intercept vector `b_0 (m)` in original `Y` physical units.
  intercept : Array[Double]
  /// Number of NIPALS iterations per canonical component.
  n_iter : Array[Int32]
}

///|
/// Fitted Canonical Correlation Analysis (`CCA`) model with optional L2 ridge
/// regularization (`reg_x >= 0`, `reg_y >= 0`) supporting both classic full-rank
/// Hotelling CCA and wide high-dimensional blocks (`p > n` or `m > n`).
#derive(Debug, Eq, ToJson)
pub(all) struct CcaModel {
  n_samples : Int32
  n_features : Int32
  n_targets : Int32
  n_components : Int32
  reg_x : Double
  reg_y : Double
  x_scaler : ScalerParams
  y_scaler : ScalerParams
  /// Canonical correlations `rho_1 >= ... >= rho_A` in `[0, 1]`.
  canonical_correlations : Array[Double]
  /// Canonical weight matrix `W_x (p x A)` for scaled `X_0`.
  x_weights : Matrix
  /// Canonical weight matrix `W_y (m x A)` for scaled `Y_0`.
  y_weights : Matrix
  /// Canonical variates `U = X_0 * W_x (n x A)` (unit sample variance when unregularized).
  x_scores : Matrix
  /// Canonical variates `V = Y_0 * W_y (n x A)` (unit sample variance when unregularized).
  y_scores : Matrix
  /// Sequential Wilks' Lambda `Lambda_k = prod_{j=k}^{A-1} (1 - rho_j^2)` for `k = 0 .. A-1`.
  wilks_lambda : Array[Double]
  /// Bartlett's chi-square approximation `-(n - 1 - (p + m + 1)/2) * ln(Lambda_k)` for each dimension `k`.
  bartlett_chi2 : Array[Double]
  /// Degrees of freedom `(p - k) * (m - k)` for each Bartlett chi-square statistic.
  bartlett_df : Array[Int32]
  /// Reduced-rank CCA regression coefficients `B (p x m)` in original physical `(X -> Y)` coordinates.
  coef : Matrix
  /// Intercept vector `b_0 (m)` in original `Y` physical coordinates.
  intercept : Array[Double]
}

///|
/// Independent mathematical integrity certificate for a fitted `CcaModel`.
#derive(Debug, Eq, ToJson)
pub(all) struct CcaAuditCertificate {
  certified : Bool
  n_samples : Int32
  n_features : Int32
  n_targets : Int32
  n_components : Int32
  reg_x : Double
  reg_y : Double
  /// Regularized canonical variate orthonormality error `||W_x^T S_xx W_x - I_A||_inf`.
  x_variate_ortho_err : Double
  /// Regularized canonical variate orthonormality error `||W_y^T S_yy W_y - I_A||_inf`.
  y_variate_ortho_err : Double
  /// Cross-covariance diagonalization error `||W_x^T S_xy W_y - diag(rho)||_inf`.
  cross_corr_err : Double
  /// Wilks' Lambda exact product error `max_k |Lambda_k - prod_{j>=k} (1 - rho_j^2)|`.
  wilks_err : Double
  canonical_correlations : Array[Double]
  fingerprint_sha256 : String
  findings : Array[String]
}

///|
fn extract_leading_cols(m : Matrix, k : Int32) -> Matrix {
  let data = Array::make(m.rows * k, 0.0)
  for i in 0..<m.rows {
    let src_base = i * m.cols
    let dst_base = i * k
    for j in 0..<k {
      data[dst_base + j] = m.data[src_base + j]
    }
  }
  { rows: m.rows, cols: k, data, }
}

///|
fn extract_leading_rows_transposed(vt : Matrix, k : Int32) -> Matrix {
  // vt is (r x cols), return V_k (cols x k) where column j is row j of vt
  let cols = vt.cols
  let data = Array::make(cols * k, 0.0)
  for j in 0..<k {
    let row_base = j * cols
    for i in 0..<cols {
      data[i * k + j] = vt.data[row_base + i]
    }
  }
  { rows: cols, cols: k, data, }
}

///|
fn sym_inv_sqrt_and_sqrt(
  sym : Matrix,
  label : String,
) -> Result[(Matrix, Matrix), PlsError] {
  let n = sym.rows
  let eig = match symmetric_eigen(sym) {
    Ok(r) => r
    Err(e) => return Err(e)
  }
  let max_ev = if n > 0 { eig.eigenvalues[0] } else { 0.0 }
  if !is_finite(max_ev) || max_ev <= 1.0e-15 {
    return Err(
      SingularMatrix(
        "Zero or non-finite covariance matrix in CCA (" + label + ")",
      ),
    )
  }
  let min_ev = eig.eigenvalues[n - 1]
  if !is_finite(min_ev) || min_ev <= 1.0e-12 * max_ev {
    return Err(
      SingularMatrix(
        "Rank-deficient or non-SPD covariance matrix in CCA (" +
        label +
        ", min_eig=" +
        min_ev.to_string() +
        "); supply positive ridge regularization reg_x/reg_y",
      ),
    )
  }
  let e_mat = eig.eigenvectors
  let inv_sqrt_data = Array::make(n * n, 0.0)
  let sqrt_data = Array::make(n * n, 0.0)
  for k in 0..<n {
    let s_k = eig.eigenvalues[k].sqrt()
    let inv_s = 1.0 / s_k
    for i in 0..<n {
      let eik = e_mat.data[i * n + k]
      let base = i * n
      for j in 0..<n {
        let prod = eik * e_mat.data[j * n + k]
        inv_sqrt_data[base + j] = inv_sqrt_data[base + j] + prod * inv_s
        sqrt_data[base + j] = sqrt_data[base + j] + prod * s_k
      }
    }
  }
  Ok(
    (
      { rows: n, cols: n, data: inv_sqrt_data, },
      { rows: n, cols: n, data: sqrt_data, },
    ),
  )
}

///|
/// Fit `PLSSVD` (singular value decomposition of the cross-covariance matrix `X_0^T Y_0`),
/// aligned with `scikit-learn` `sklearn.cross_decomposition.PLSSVD`.
pub fn fit_pls_svd(
  x : Matrix,
  y : Matrix,
  n_components : Int32,
  scaling~ : ScalingMode = AutoScale,
) -> Result[PlsSvdModel, PlsError] {
  if x.rows != y.rows {
    return Err(
      InvalidDimension(
        "fit_pls_svd sample count mismatch: X has " +
        x.rows.to_string() +
        " rows, Y has " +
        y.rows.to_string() +
        " rows",
      ),
    )
  }
  if x.rows < 2 {
    return Err(InvalidDimension("fit_pls_svd requires at least 2 samples"))
  }
  let max_rank = if x.cols < y.cols { x.cols } else { y.cols }
  if n_components < 1 || n_components > max_rank {
    return Err(
      InvalidParameters(
        "fit_pls_svd n_components (" +
        n_components.to_string() +
        ") must be in [1, min(p, m) = " +
        max_rank.to_string() +
        "]",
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
  let y0 = match transform_matrix(y, y_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let cross = match mat_t_mul(x0, y0) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let svd = match thin_svd(cross) {
    Ok(r) => r
    Err(e) => return Err(e)
  }
  let x_weights = extract_leading_cols(svd.u, n_components)
  let y_weights = extract_leading_rows_transposed(svd.vt, n_components)
  let singular_values = Array::makei(n_components, fn(k) { svd.s[k] })
  let mut total_sq = 0.0
  for sv in svd.s {
    total_sq = total_sq + sv * sv
  }
  let explained_covariance_ratio = Array::makei(n_components, fn(k) {
    if total_sq > 1.0e-30 {
      singular_values[k] * singular_values[k] / total_sq
    } else {
      0.0
    }
  })
  let x_scores = match mat_mul(x0, x_weights) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let y_scores = match mat_mul(y0, y_weights) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  Ok({
    n_samples: x.rows,
    n_features: x.cols,
    n_targets: y.cols,
    n_components,
    x_scaler,
    y_scaler,
    x_weights,
    y_weights,
    singular_values,
    explained_covariance_ratio,
    x_scores,
    y_scores,
  })
}

///|
/// Project new predictor matrix `x_new` into `PLSSVD` latent space.
pub fn PlsSvdModel::transform_x(
  self : PlsSvdModel,
  x_new : Matrix,
) -> Result[Matrix, PlsError] {
  if x_new.cols != self.n_features {
    return Err(
      InvalidDimension(
        "PlsSvdModel::transform_x expects " +
        self.n_features.to_string() +
        " features, got " +
        x_new.cols.to_string(),
      ),
    )
  }
  let x0 = match transform_matrix(x_new, self.x_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  mat_mul(x0, self.x_weights)
}

///|
/// Project new response matrix `y_new` into `PLSSVD` latent space.
pub fn PlsSvdModel::transform_y(
  self : PlsSvdModel,
  y_new : Matrix,
) -> Result[Matrix, PlsError] {
  if y_new.cols != self.n_targets {
    return Err(
      InvalidDimension(
        "PlsSvdModel::transform_y expects " +
        self.n_targets.to_string() +
        " targets, got " +
        y_new.cols.to_string(),
      ),
    )
  }
  let y0 = match transform_matrix(y_new, self.y_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  mat_mul(y0, self.y_weights)
}

///|
/// Fit symmetric `PLSCanonical` via canonical-mode NIPALS (`deflation_mode="canonical"`,
/// `norm_y_weights=true`), aligned with `scikit-learn` `sklearn.cross_decomposition.PLSCanonical`.
pub fn fit_pls_canonical(
  x : Matrix,
  y : Matrix,
  n_components : Int32,
  scaling~ : ScalingMode = AutoScale,
  max_iter~ : Int32 = 500,
  tol~ : Double = 1.0e-12,
) -> Result[PlsCanonicalModel, PlsError] {
  if x.rows != y.rows {
    return Err(
      InvalidDimension(
        "fit_pls_canonical sample count mismatch between X and Y",
      ),
    )
  }
  if x.rows < 2 {
    return Err(
      InvalidDimension("fit_pls_canonical requires at least 2 samples"),
    )
  }
  let min_pm = if x.cols < y.cols { x.cols } else { y.cols }
  let max_rank = if x.rows - 1 < min_pm { x.rows - 1 } else { min_pm }
  if n_components < 1 || n_components > max_rank {
    return Err(
      InvalidParameters(
        "fit_pls_canonical n_components (" +
        n_components.to_string() +
        ") must be in [1, min(n - 1, p, m) = " +
        max_rank.to_string() +
        "]",
      ),
    )
  }
  if max_iter < 1 || !is_finite(tol) || tol <= 0.0 {
    return Err(
      InvalidParameters(
        "fit_pls_canonical requires max_iter >= 1 and finite tol > 0",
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
  let y0 = match transform_matrix(y, y_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }

  let n = x.rows
  let p = x.cols
  let m = y.cols
  let xk : Matrix = { rows: n, cols: p, data: x0.data.copy(), }
  let yk : Matrix = { rows: n, cols: m, data: y0.data.copy(), }

  let t_cols : Array[Array[Double]] = []
  let u_cols : Array[Array[Double]] = []
  let p_cols : Array[Array[Double]] = []
  let q_cols : Array[Array[Double]] = []
  let w_cols : Array[Array[Double]] = []
  let c_cols : Array[Array[Double]] = []
  let n_iter_arr : Array[Int32] = []

  for comp in 0..<n_components {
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
          "Deflated Y_k vanished at PLSCanonical component " +
          (comp + 1).to_string(),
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
        return Err(
          SingularMatrix("Zero y_score norm during PLSCanonical iteration"),
        )
      }
      let w_raw = match mat_t_vec_mul(xk, u) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      let w_norm = vec_norm2(w_raw)
      if w_norm <= 1.0e-15 {
        return Err(
          SingularMatrix(
            "Zero X-weight norm at PLSCanonical component " +
            (comp + 1).to_string(),
          ),
        )
      }
      let w_new = Array::makei(p, fn(j) { w_raw[j] / w_norm })
      let t_new = match mat_vec_mul(xk, w_new) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      let c_raw = match mat_t_vec_mul(yk, t_new) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      let c_norm = vec_norm2(c_raw)
      if c_norm <= 1.0e-15 {
        return Err(
          SingularMatrix(
            "Zero Y-weight norm at PLSCanonical component " +
            (comp + 1).to_string(),
          ),
        )
      }
      let c_new = Array::makei(m, fn(r) { c_raw[r] / c_norm })
      let u_new = match mat_vec_mul(yk, c_new) {
        Ok(v) => v
        Err(e) => return Err(e)
      }

      if m == 1 {
        w = w_new
        t = t_new
        c = c_new
        u = u_new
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
      u = u_new
      if it > 1 && diff_sq.sqrt() < tol {
        converged = true
        break
      }
    }
    if !converged {
      return Err(
        ConvergenceFailure(
          "PLSCanonical failed to converge at component " +
          (comp + 1).to_string(),
        ),
      )
    }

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
    let u_ss = match vec_dot(u, u) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    if t_ss <= 1.0e-30 || u_ss <= 1.0e-30 {
      return Err(
        SingularMatrix(
          "Degenerate score variance in PLSCanonical component " +
          (comp + 1).to_string(),
        ),
      )
    }
    let xt_t = match mat_t_vec_mul(xk, t) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let yt_u = match mat_t_vec_mul(yk, u) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let p_vec = Array::makei(p, fn(j) { xt_t[j] / t_ss })
    let q_vec = Array::makei(m, fn(r) { yt_u[r] / u_ss })

    // Symmetric canonical deflation: deflate X on t and Y on u
    for i in 0..<n {
      let ti = t[i]
      let x_base = i * p
      for j in 0..<p {
        xk.data[x_base + j] = xk.data[x_base + j] - ti * p_vec[j]
      }
      let ui = u[i]
      let y_base = i * m
      for r in 0..<m {
        yk.data[y_base + r] = yk.data[y_base + r] - ui * q_vec[r]
      }
    }

    t_cols.push(t)
    u_cols.push(u)
    p_cols.push(p_vec)
    q_cols.push(q_vec)
    w_cols.push(w)
    c_cols.push(c)
    n_iter_arr.push(iters)
  }

  let x_scores = pack_columns(t_cols, n)
  let y_scores = pack_columns(u_cols, n)
  let x_loadings = pack_columns(p_cols, p)
  let y_loadings = pack_columns(q_cols, m)
  let x_weights = pack_columns(w_cols, p)
  let y_weights = pack_columns(c_cols, m)

  let ptw = match mat_t_mul(x_loadings, x_weights) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let ptw_inv = match mat_inverse(ptw) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let x_rotations = match mat_mul(x_weights, ptw_inv) {
    Ok(v) => v
    Err(e) => return Err(e)
  }

  let qtc = match mat_t_mul(y_loadings, y_weights) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let qtc_inv = match mat_inverse(qtc) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let y_rotations = match mat_mul(y_weights, qtc_inv) {
    Ok(v) => v
    Err(e) => return Err(e)
  }

  // Coefficient matrix aligned with sklearn PLSCanonical: B_std = x_rotations * y_loadings^T
  let coef_scaled = match mat_mul_t(x_rotations, y_loadings) {
    Ok(v) => v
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

  Ok({
    n_samples: n,
    n_features: p,
    n_targets: m,
    n_components,
    x_scaler,
    y_scaler,
    x_scores,
    y_scores,
    x_loadings,
    y_loadings,
    x_weights,
    y_weights,
    x_rotations,
    y_rotations,
    coef,
    intercept,
    n_iter: n_iter_arr,
  })
}

///|
/// Project new predictor matrix `x_new` into `PLSCanonical` X-score space.
pub fn PlsCanonicalModel::transform_x(
  self : PlsCanonicalModel,
  x_new : Matrix,
) -> Result[Matrix, PlsError] {
  if x_new.cols != self.n_features {
    return Err(
      InvalidDimension("PlsCanonicalModel::transform_x column mismatch"),
    )
  }
  let x0 = match transform_matrix(x_new, self.x_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  mat_mul(x0, self.x_rotations)
}

///|
/// Project new response matrix `y_new` into `PLSCanonical` Y-score space.
pub fn PlsCanonicalModel::transform_y(
  self : PlsCanonicalModel,
  y_new : Matrix,
) -> Result[Matrix, PlsError] {
  if y_new.cols != self.n_targets {
    return Err(
      InvalidDimension("PlsCanonicalModel::transform_y column mismatch"),
    )
  }
  let y0 = match transform_matrix(y_new, self.y_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  mat_mul(y0, self.y_rotations)
}

///|
/// Predict responses `Y_hat` for `x_new` from a fitted `PlsCanonicalModel`.
pub fn PlsCanonicalModel::predict(
  self : PlsCanonicalModel,
  x_new : Matrix,
) -> Result[Matrix, PlsError] {
  if x_new.cols != self.n_features {
    return Err(InvalidDimension("PlsCanonicalModel::predict column mismatch"))
  }
  let x0 = match transform_matrix(x_new, self.x_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let t_new = match mat_mul(x0, self.x_rotations) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let y0_hat = match mat_mul_t(t_new, self.y_loadings) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  inverse_transform_matrix(y0_hat, self.y_scaler)
}

///|
/// Fit Hotelling Canonical Correlation Analysis (`CCA`) with optional L2 ridge
/// regularization (`reg_x >= 0.0`, `reg_y >= 0.0`).
/// Computes exact canonical correlations `rho`, unit-variance canonical variates `(U, V)`,
/// sequential Wilks' Lambda, Bartlett chi-square statistics, and reduced-rank CCA regression.
pub fn fit_cca(
  x : Matrix,
  y : Matrix,
  n_components : Int32,
  scaling~ : ScalingMode = AutoScale,
  reg_x~ : Double = 0.0,
  reg_y~ : Double = 0.0,
) -> Result[CcaModel, PlsError] {
  if x.rows != y.rows {
    return Err(
      InvalidDimension(
        "fit_cca sample count mismatch: X has " +
        x.rows.to_string() +
        " rows, Y has " +
        y.rows.to_string() +
        " rows",
      ),
    )
  }
  if x.rows < 3 {
    return Err(InvalidDimension("fit_cca requires at least 3 samples"))
  }
  if !is_finite(reg_x) || reg_x < 0.0 || !is_finite(reg_y) || reg_y < 0.0 {
    return Err(
      InvalidParameters("fit_cca requires finite reg_x >= 0 and reg_y >= 0"),
    )
  }
  let min_pm = if x.cols < y.cols { x.cols } else { y.cols }
  let max_rank = if x.rows - 1 < min_pm { x.rows - 1 } else { min_pm }
  if n_components < 1 || n_components > max_rank {
    return Err(
      InvalidParameters(
        "fit_cca n_components (" +
        n_components.to_string() +
        ") must be in [1, min(n - 1, p, m) = " +
        max_rank.to_string() +
        "]",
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
  let y0 = match transform_matrix(y, y_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }

  let n = x.rows
  let p = x.cols
  let m = y.cols
  let inv_dof = 1.0 / (n - 1).to_double()

  let xtx = match mat_t_mul(x0, x0) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let yty = match mat_t_mul(y0, y0) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let xty = match mat_t_mul(x0, y0) {
    Ok(v) => v
    Err(e) => return Err(e)
  }

  let sxx_data = Array::makei(p * p, fn(idx) { xtx.data[idx] * inv_dof })
  for i in 0..<p {
    sxx_data[i * p + i] = sxx_data[i * p + i] + reg_x
  }
  let sxx : Matrix = { rows: p, cols: p, data: sxx_data, }

  let syy_data = Array::makei(m * m, fn(idx) { yty.data[idx] * inv_dof })
  for i in 0..<m {
    syy_data[i * m + i] = syy_data[i * m + i] + reg_y
  }
  let syy : Matrix = { rows: m, cols: m, data: syy_data, }

  let sxy = match mat_scale(xty, inv_dof) {
    Ok(v) => v
    Err(e) => return Err(e)
  }

  let (sxx_inv_sqrt, _sxx_sqrt) = match sym_inv_sqrt_and_sqrt(sxx, "S_xx") {
    Ok(pair) => pair
    Err(e) => return Err(e)
  }
  let (syy_inv_sqrt, syy_sqrt) = match sym_inv_sqrt_and_sqrt(syy, "S_yy") {
    Ok(pair) => pair
    Err(e) => return Err(e)
  }

  let tmp_m = match mat_mul(sxx_inv_sqrt, sxy) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let m_mat = match mat_mul(tmp_m, syy_inv_sqrt) {
    Ok(v) => v
    Err(e) => return Err(e)
  }

  let svd = match thin_svd(m_mat) {
    Ok(r) => r
    Err(e) => return Err(e)
  }
  let u_a = extract_leading_cols(svd.u, n_components)
  let v_a = extract_leading_rows_transposed(svd.vt, n_components)
  let canonical_correlations = Array::makei(n_components, fn(k) {
    clamp_f64(svd.s[k], 0.0, 1.0)
  })

  let x_weights = match mat_mul(sxx_inv_sqrt, u_a) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let y_weights = match mat_mul(syy_inv_sqrt, v_a) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let x_scores = match mat_mul(x0, x_weights) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let y_scores = match mat_mul(y0, y_weights) {
    Ok(v) => v
    Err(e) => return Err(e)
  }

  // Sequential Wilks' Lambda and Bartlett chi-square approximation
  let wilks_lambda = Array::make(n_components, 1.0)
  let bartlett_chi2 = Array::make(n_components, 0.0)
  let bartlett_df = Array::make(n_components, 0)
  let bartlett_scale = (n - 1).to_double() - 0.5 * (p + m + 1).to_double()
  for k in 0..<n_components {
    let mut lam = 1.0
    let mut log_lam = 0.0
    let mut has_zero = false
    for j in k..<n_components {
      let r = canonical_correlations[j]
      // Factored (1 - r)(1 + r) avoids cancellation near r -> 1
      let one_minus_r2 = max_f64(0.0, (1.0 - r) * (1.0 + r))
      lam = lam * one_minus_r2
      if one_minus_r2 > 1.0e-300 {
        log_lam = log_lam + @math.ln(one_minus_r2)
      } else {
        has_zero = true
      }
    }
    wilks_lambda[k] = lam
    bartlett_df[k] = (p - k) * (m - k)
    bartlett_chi2[k] = if !has_zero && bartlett_scale > 0.0 {
      -bartlett_scale * log_lam
    } else {
      0.0
    }
  }

  // Reduced-rank CCA regression: B_std = W_x * diag(rho) * V_A^T * S_yy^{1/2}
  let w_rho_data = Array::make(p * n_components, 0.0)
  for i in 0..<p {
    for k in 0..<n_components {
      w_rho_data[i * n_components + k] = x_weights.data[i * n_components + k] *
        canonical_correlations[k]
    }
  }
  let w_rho : Matrix = { rows: p, cols: n_components, data: w_rho_data, }
  let w_rho_vt = match mat_mul_t(w_rho, v_a) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let coef_scaled = match mat_mul(w_rho_vt, syy_sqrt) {
    Ok(v) => v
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

  Ok({
    n_samples: n,
    n_features: p,
    n_targets: m,
    n_components,
    reg_x,
    reg_y,
    x_scaler,
    y_scaler,
    canonical_correlations,
    x_weights,
    y_weights,
    x_scores,
    y_scores,
    wilks_lambda,
    bartlett_chi2,
    bartlett_df,
    coef,
    intercept,
  })
}

///|
/// Project new predictor matrix `x_new` into `CCA` canonical variate space `U`.
pub fn CcaModel::transform_x(
  self : CcaModel,
  x_new : Matrix,
) -> Result[Matrix, PlsError] {
  if x_new.cols != self.n_features {
    return Err(InvalidDimension("CcaModel::transform_x column mismatch"))
  }
  let x0 = match transform_matrix(x_new, self.x_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  mat_mul(x0, self.x_weights)
}

///|
/// Project new response matrix `y_new` into `CCA` canonical variate space `V`.
pub fn CcaModel::transform_y(
  self : CcaModel,
  y_new : Matrix,
) -> Result[Matrix, PlsError] {
  if y_new.cols != self.n_targets {
    return Err(InvalidDimension("CcaModel::transform_y column mismatch"))
  }
  let y0 = match transform_matrix(y_new, self.y_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  mat_mul(y0, self.y_weights)
}

///|
/// Predict responses `Y_hat` for `x_new` using reduced-rank CCA regression.
pub fn CcaModel::predict(
  self : CcaModel,
  x_new : Matrix,
) -> Result[Matrix, PlsError] {
  if x_new.cols != self.n_features {
    return Err(InvalidDimension("CcaModel::predict column mismatch"))
  }
  let xb = match mat_mul(x_new, self.coef) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let out = xb.data.copy()
  for i in 0..<x_new.rows {
    let base = i * self.n_targets
    for r in 0..<self.n_targets {
      out[base + r] = out[base + r] + self.intercept[r]
    }
  }
  Ok({ rows: x_new.rows, cols: self.n_targets, data: out, })
}

///|
/// Independently audit a fitted `CcaModel` against `(x, y)`.
/// Verifies regularized unit-variance canonical variates (`W_x^T S_xx W_x = I`, `W_y^T S_yy W_y = I`),
/// cross-covariance diagonalization (`W_x^T S_xy W_y = diag(rho)`), monotonic bounds
/// `1 >= rho_1 >= ... >= rho_A >= 0`, and Wilks' Lambda exactness.
pub fn audit_cca(
  x : Matrix,
  y : Matrix,
  model : CcaModel,
  tol~ : Double = 1.0e-11,
) -> Result[CcaAuditCertificate, PlsError] {
  if x.rows != model.n_samples ||
    x.cols != model.n_features ||
    y.rows != model.n_samples ||
    y.cols != model.n_targets {
    return Err(InvalidDimension("audit_cca input matrices do not match model"))
  }
  let findings : Array[String] = []
  let x0 = match transform_matrix(x, model.x_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let y0 = match transform_matrix(y, model.y_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let n = x.rows
  let p = x.cols
  let m = y.cols
  let a = model.n_components
  let inv_dof = 1.0 / (n - 1).to_double()

  let xtx = match mat_t_mul(x0, x0) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let yty = match mat_t_mul(y0, y0) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let xty = match mat_t_mul(x0, y0) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let sxx_data = Array::makei(p * p, fn(idx) { xtx.data[idx] * inv_dof })
  for i in 0..<p {
    sxx_data[i * p + i] = sxx_data[i * p + i] + model.reg_x
  }
  let sxx : Matrix = { rows: p, cols: p, data: sxx_data, }
  let syy_data = Array::makei(m * m, fn(idx) { yty.data[idx] * inv_dof })
  for i in 0..<m {
    syy_data[i * m + i] = syy_data[i * m + i] + model.reg_y
  }
  let syy : Matrix = { rows: m, cols: m, data: syy_data, }
  let sxy = match mat_scale(xty, inv_dof) {
    Ok(v) => v
    Err(e) => return Err(e)
  }

  let sxx_wx = match mat_mul(sxx, model.x_weights) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let wx_sxx_wx = match mat_t_mul(model.x_weights, sxx_wx) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let x_variate_ortho_err = match max_identity_err(wx_sxx_wx) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  if !is_finite(x_variate_ortho_err) || x_variate_ortho_err >= tol {
    findings.push(
      "CCA X canonical variate orthonormality error " +
      x_variate_ortho_err.to_string() +
      " >= tol=" +
      tol.to_string(),
    )
  }

  let syy_wy = match mat_mul(syy, model.y_weights) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let wy_syy_wy = match mat_t_mul(model.y_weights, syy_wy) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let y_variate_ortho_err = match max_identity_err(wy_syy_wy) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  if !is_finite(y_variate_ortho_err) || y_variate_ortho_err >= tol {
    findings.push(
      "CCA Y canonical variate orthonormality error " +
      y_variate_ortho_err.to_string() +
      " >= tol=" +
      tol.to_string(),
    )
  }

  let sxy_wy = match mat_mul(sxy, model.y_weights) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let wx_sxy_wy = match mat_t_mul(model.x_weights, sxy_wy) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let mut cross_corr_err = 0.0
  for i in 0..<a {
    for j in 0..<a {
      let target = if i == j { model.canonical_correlations[i] } else { 0.0 }
      let e = abs_f64(wx_sxy_wy.data[i * a + j] - target)
      if e > cross_corr_err {
        cross_corr_err = e
      }
    }
  }
  if !is_finite(cross_corr_err) || cross_corr_err >= tol {
    findings.push(
      "CCA cross-covariance diagonalization error " +
      cross_corr_err.to_string() +
      " >= tol=" +
      tol.to_string(),
    )
  }

  for k in 0..<a {
    let rk = model.canonical_correlations[k]
    if !is_finite(rk) || rk < -tol || rk > 1.0 + tol {
      findings.push(
        "CCA canonical correlation out of [0, 1] at index " + k.to_string(),
      )
    }
    if k > 0 && rk > model.canonical_correlations[k - 1] + tol {
      findings.push(
        "CCA canonical correlations are not monotonically non-increasing",
      )
    }
  }

  let mut wilks_err = 0.0
  for k in 0..<a {
    let mut lam = 1.0
    for j in k..<a {
      let r = model.canonical_correlations[j]
      lam = lam * max_f64(0.0, 1.0 - r * r)
    }
    let e = abs_f64(lam - model.wilks_lambda[k])
    if e > wilks_err {
      wilks_err = e
    }
  }
  if !is_finite(wilks_err) || wilks_err >= tol {
    findings.push(
      "CCA Wilks' Lambda verification error " + wilks_err.to_string(),
    )
  }

  let certified = findings.length() == 0
  let fp_src = "CCA|" +
    n.to_string() +
    "x" +
    p.to_string() +
    "->" +
    m.to_string() +
    "|a=" +
    a.to_string() +
    "|rho0=" +
    format_fixed(model.canonical_correlations[0], 8) +
    "|wilks0=" +
    format_fixed(model.wilks_lambda[0], 8)
  Ok({
    certified,
    n_samples: n,
    n_features: p,
    n_targets: m,
    n_components: a,
    reg_x: model.reg_x,
    reg_y: model.reg_y,
    x_variate_ortho_err,
    y_variate_ortho_err,
    cross_corr_err,
    wilks_err,
    canonical_correlations: model.canonical_correlations.copy(),
    fingerprint_sha256: sha256_hex(fp_src),
    findings,
  })
}
