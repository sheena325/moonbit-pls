///|
/// Configuration for FastICA blind source separation.
#derive(Debug, Eq, ToJson)
pub(all) struct FastIcaConfig {
  n_components : Int32
  algorithm : FastIcaAlgorithm
  contrast : FastIcaContrast
  max_iter : Int32
  tol : Double
  seed : UInt64
}

///|
/// Construct a default FastICA configuration (`Parallel`, `LogCosh(1.0)`, `max_iter = 400`, `tol = 1e-10`, deterministic seed).
pub fn FastIcaConfig::default(
  n_components : Int32,
  algorithm~ : FastIcaAlgorithm = Parallel,
  contrast~ : FastIcaContrast = LogCosh(1.0),
  seed~ : UInt64 = 42UL,
) -> FastIcaConfig {
  { n_components, algorithm, contrast, max_iter: 400, tol: 1.0e-10, seed, }
}

///|
/// Fitted FastICA model with exact whitening, orthogonal unmixing, mixing, and recovered sources.
/// Identities:
/// - `X_c = X - 1 * mean^T`
/// - `Z = X_c * whitening^T` with `(1/n) Z^T Z = I_c`
/// - `W * W^T = I_c`
/// - `S = Z * W^T = X_c * unmixing^T` with `(1/n) S^T S = I_c`
/// - `X_c_proj = S * mixing^T` (exact `X_c` when `n_components == n_features`)
#derive(Debug, Eq, ToJson)
pub(all) struct FastIcaModel {
  algorithm : FastIcaAlgorithm
  contrast : FastIcaContrast
  n_samples : Int32
  n_features : Int32
  n_components : Int32
  mean : Array[Double]
  /// Whitening matrix `K (c x p)`.
  whitening : Matrix
  /// Right pseudo-inverse of whitening `K^+ (p x c)`.
  whitening_pinv : Matrix
  /// Whitened observations `Z (n x c)`.
  whitened : Matrix
  /// Orthogonal unmixing matrix in whitened space `W (c x c)` satisfying `W * W^T = I`.
  w_orth : Matrix
  /// Combined unmixing matrix `W_unmix = W * K (c x p)` mapping centered `X_c` to `S`.
  unmixing : Matrix
  /// Estimated mixing matrix `A = K^+ * W^T (p x c)` mapping `S` back to `X_c`.
  mixing : Matrix
  /// Recovered unit-variance independent sources `S (n x c)`.
  sources : Matrix
  /// Total iterations performed.
  n_iter : Int32
  /// Whether fixed-point iteration satisfied `tol`.
  converged : Bool
}

///|
fn stable_tanh(x : Double) -> Double {
  if x >= 0.0 {
    let e = @math.exp(-2.0 * x)
    (1.0 - e) / (1.0 + e)
  } else {
    let e = @math.exp(2.0 * x)
    (e - 1.0) / (1.0 + e)
  }
}

///|
fn eval_contrast(u : Double, contrast : FastIcaContrast) -> (Double, Double) {
  match contrast {
    LogCosh(alpha) => {
      let th = stable_tanh(alpha * u)
      (th, alpha * (1.0 - th * th))
    }
    Exp => {
      let u2 = u * u
      let e = @math.exp(-0.5 * u2)
      (u * e, (1.0 - u2) * e)
    }
    Cube => (u * u * u, 3.0 * u * u)
  }
}

///|
/// Symmetric decorrelation `W_orth = (W * W^T)^{-1/2} * W` via symmetric Jacobi eigendecomposition.
pub fn sym_decorrelation(w : Matrix) -> Result[Matrix, PlsError] {
  if w.rows != w.cols || w.rows <= 0 {
    return Err(
      InvalidDimension("sym_decorrelation requires a square c x c matrix"),
    )
  }
  let c = w.rows
  let wwt = match mat_mul_t(w, w) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let eig = match symmetric_eigen(wwt) {
    Ok(r) => r
    Err(e) => return Err(e)
  }
  // Build E * diag(1 / sqrt(lambda)) * E^T
  let e_mat = eig.eigenvectors
  let inv_sqrt_data = Array::make(c * c, 0.0)
  for k in 0..<c {
    let lam = eig.eigenvalues[k]
    if lam <= 1.0e-15 {
      return Err(
        SingularMatrix(
          "Singular W*W^T in FastICA symmetric decorrelation (eigenvalue=" +
          lam.to_string() +
          ")",
        ),
      )
    }
    let inv_s = 1.0 / lam.sqrt()
    for i in 0..<c {
      let eik = e_mat.data[i * c + k]
      for j in 0..<c {
        inv_sqrt_data[i * c + j] = inv_sqrt_data[i * c + j] +
          eik * inv_s * e_mat.data[j * c + k]
      }
    }
  }
  let inv_sqrt : Matrix = { rows: c, cols: c, data: inv_sqrt_data, }
  mat_mul(inv_sqrt, w)
}

///|
fn build_initial_w(
  c : Int32,
  seed : UInt64,
  w_init : Matrix?,
) -> Result[Matrix, PlsError] {
  match w_init {
    Some(mat) => {
      if mat.rows != c || mat.cols != c {
        return Err(
          InvalidDimension(
            "w_init shape must be " +
            c.to_string() +
            "x" +
            c.to_string() +
            ", got " +
            mat.rows.to_string() +
            "x" +
            mat.cols.to_string(),
          ),
        )
      }
      sym_decorrelation(mat)
    }
    None => {
      let rng = SplitMix64::new(seed)
      let raw = Array::make(c * c, 0.0)
      for i in 0..<(c * c) {
        raw[i] = rng.next_gaussian()
      }
      sym_decorrelation({ rows: c, cols: c, data: raw, })
    }
  }
}

///|
/// Fit FastICA (Symmetric/Parallel or Deflationary) with SVD/PCA unit-variance whitening
/// aligned with Hyvärinen & Oja (2000) and `scikit-learn` `FastICA(whiten="unit-variance")`.
pub fn fit_fastica(
  x : Matrix,
  cfg : FastIcaConfig,
  w_init~ : Matrix? = None,
) -> Result[FastIcaModel, PlsError] {
  let n = x.rows
  let p = x.cols
  let c = cfg.n_components
  if n < 2 || p < 1 {
    return Err(
      InvalidDimension("FastICA requires n >= 2 samples and p >= 1 channels"),
    )
  }
  let max_c = if n < p { n } else { p }
  if c < 1 || c > max_c {
    return Err(
      InvalidParameters(
        "FastICA n_components (" +
        c.to_string() +
        ") must be in [1, min(n, p) = " +
        max_c.to_string() +
        "]",
      ),
    )
  }
  if cfg.max_iter < 1 || !is_finite(cfg.tol) || cfg.tol <= 0.0 {
    return Err(
      InvalidParameters("FastICA requires max_iter >= 1 and finite tol > 0"),
    )
  }
  match cfg.contrast {
    LogCosh(alpha) =>
      if !is_finite(alpha) || alpha < 1.0 || alpha > 2.0 {
        return Err(
          InvalidParameters(
            "LogCosh contrast requires 1.0 <= alpha <= 2.0 (got " +
            alpha.to_string() +
            ")",
          ),
        )
      }
    Exp | Cube => ()
  }

  // 1. Center columns: X_c = X - 1 * mean^T
  let mean = Array::make(p, 0.0)
  for i in 0..<n {
    let base = i * p
    for j in 0..<p {
      mean[j] = mean[j] + x.data[base + j]
    }
  }
  let n_f = n.to_double()
  for j in 0..<p {
    mean[j] = mean[j] / n_f
  }
  let xc_data = Array::make(n * p, 0.0)
  for i in 0..<n {
    let base = i * p
    for j in 0..<p {
      xc_data[base + j] = x.data[base + j] - mean[j]
    }
  }
  let xc : Matrix = { rows: n, cols: p, data: xc_data, }

  // 2. SVD whitening: X_c = U * diag(s) * Vt
  // K = sqrt(n) * diag(1/s_c) * Vt_c   (c x p)
  // K_pinv = (1/sqrt(n)) * V_c * diag(s_c) (p x c)
  // Z = X_c * K^T = sqrt(n) * U_c      (n x c), satisfies (1/n) Z^T Z = I_c
  let svd = match thin_svd(xc) {
    Ok(r) => r
    Err(e) => return Err(e)
  }
  let s_max = if svd.s.length() > 0 { svd.s[0] } else { 0.0 }
  if s_max <= 1.0e-15 {
    return Err(SingularMatrix("Zero-variance input matrix in FastICA"))
  }
  let min_s = svd.s[c - 1]
  if min_s <= 1.0e-12 * s_max {
    return Err(
      SingularMatrix(
        "Rank-deficient input matrix in FastICA: singular value #" +
        c.to_string() +
        " = " +
        min_s.to_string(),
      ),
    )
  }

  let sqrt_n = n_f.sqrt()
  let k_data = Array::make(c * p, 0.0)
  let k_pinv_data = Array::make(p * c, 0.0)
  for k in 0..<c {
    let sk = svd.s[k]
    let inv_sk = sqrt_n / sk
    let fwd_sk = sk / sqrt_n
    for j in 0..<p {
      let vkj = svd.vt.data[k * p + j]
      k_data[k * p + j] = inv_sk * vkj
      k_pinv_data[j * c + k] = vkj * fwd_sk
    }
  }
  let whitening : Matrix = { rows: c, cols: p, data: k_data, }
  let whitening_pinv : Matrix = { rows: p, cols: c, data: k_pinv_data, }
  let whitened = match mat_mul_t(xc, whitening) {
    Ok(m) => m
    Err(e) => return Err(e)
  }

  // 3. Initial orthogonal unmixing W (c x c)
  let w0 = match build_initial_w(c, cfg.seed, w_init) {
    Ok(m) => m
    Err(e) => return Err(e)
  }

  let mut w_final = w0
  let mut total_iters = 0
  let mut converged = false

  match cfg.algorithm {
    Parallel => {
      let mut w_cur = w0
      for it in 1..<=cfg.max_iter {
        total_iters = it
        // U = Z * W^T (n x c)
        let u_mat = match mat_mul_t(whitened, w_cur) {
          Ok(m) => m
          Err(e) => return Err(e)
        }
        // Accumulate (1/n) G^T Z (c x c) and mean g'(u_i) (c)
        let gtz = Array::make(c * c, 0.0)
        let gp_mean = Array::make(c, 0.0)
        for t in 0..<n {
          let u_base = t * c
          let z_base = t * c
          for i in 0..<c {
            let (gv, gpv) = eval_contrast(u_mat.data[u_base + i], cfg.contrast)
            gp_mean[i] = gp_mean[i] + gpv
            let row_base = i * c
            for j in 0..<c {
              gtz[row_base + j] = gtz[row_base + j] +
                gv * whitened.data[z_base + j]
            }
          }
        }
        let w_next_data = Array::make(c * c, 0.0)
        for i in 0..<c {
          let gpi = gp_mean[i] / n_f
          let row_base = i * c
          for j in 0..<c {
            w_next_data[row_base + j] = gtz[row_base + j] / n_f -
              gpi * w_cur.data[row_base + j]
          }
        }
        let w_next = match
          sym_decorrelation({ rows: c, cols: c, data: w_next_data, }) {
          Ok(m) => m
          Err(e) => return Err(e)
        }

        // Convergence criterion: max_i |1 - |<w_next[i], w_cur[i]>|| < tol
        let mut lim = 0.0
        for i in 0..<c {
          let mut dot = 0.0
          let row_base = i * c
          for j in 0..<c {
            dot = dot + w_next.data[row_base + j] * w_cur.data[row_base + j]
          }
          let err = abs_f64(abs_f64(dot) - 1.0)
          if err > lim {
            lim = err
          }
        }
        w_cur = w_next
        if lim < cfg.tol {
          converged = true
          break
        }
      }
      w_final = w_cur
    }
    Deflation => {
      let w_rows : Array[Array[Double]] = []
      let mut all_conv = true
      let mut max_comp_iter = 0
      for comp in 0..<c {
        let mut w_vec = match w0.row(comp) {
          Ok(v) => v
          Err(e) => return Err(e)
        }
        // Orthogonalize initial vector against previously extracted rows
        for _ in 0..<2 {
          for prev in w_rows {
            let d = match vec_dot(prev, w_vec) {
              Ok(v) => v
              Err(e) => return Err(e)
            }
            for j in 0..<c {
              w_vec[j] = w_vec[j] - d * prev[j]
            }
          }
        }
        let n0 = vec_norm2(w_vec)
        if n0 <= 1.0e-15 {
          return Err(
            SingularMatrix("Degenerate initial vector in Deflation FastICA"),
          )
        }
        for j in 0..<c {
          w_vec[j] = w_vec[j] / n0
        }

        let mut comp_conv = false
        let mut comp_iters = 0
        for it in 1..<=cfg.max_iter {
          comp_iters = it
          let u = match mat_vec_mul(whitened, w_vec) {
            Ok(v) => v
            Err(e) => return Err(e)
          }
          let w_new = Array::make(c, 0.0)
          let mut gp_sum = 0.0
          for t in 0..<n {
            let (gv, gpv) = eval_contrast(u[t], cfg.contrast)
            gp_sum = gp_sum + gpv
            let z_base = t * c
            for j in 0..<c {
              w_new[j] = w_new[j] + gv * whitened.data[z_base + j]
            }
          }
          let gp_avg = gp_sum / n_f
          for j in 0..<c {
            w_new[j] = w_new[j] / n_f - gp_avg * w_vec[j]
          }
          // Two-pass Gram-Schmidt against previously extracted rows
          for _ in 0..<2 {
            for prev in w_rows {
              let d = match vec_dot(prev, w_new) {
                Ok(v) => v
                Err(e) => return Err(e)
              }
              for j in 0..<c {
                w_new[j] = w_new[j] - d * prev[j]
              }
            }
          }
          let wn = vec_norm2(w_new)
          if wn <= 1.0e-15 {
            return Err(
              ConvergenceFailure(
                "Zero norm update in Deflation FastICA at component " +
                (comp + 1).to_string(),
              ),
            )
          }
          for j in 0..<c {
            w_new[j] = w_new[j] / wn
          }
          let dot = match vec_dot(w_new, w_vec) {
            Ok(v) => v
            Err(e) => return Err(e)
          }
          w_vec = w_new
          if abs_f64(abs_f64(dot) - 1.0) < cfg.tol {
            comp_conv = true
            break
          }
        }
        if comp_iters > max_comp_iter {
          max_comp_iter = comp_iters
        }
        if !comp_conv {
          all_conv = false
        }
        w_rows.push(w_vec)
      }
      total_iters = max_comp_iter
      converged = all_conv
      let w_data = Array::make(c * c, 0.0)
      for i in 0..<c {
        for j in 0..<c {
          w_data[i * c + j] = w_rows[i][j]
        }
      }
      w_final = { rows: c, cols: c, data: w_data, }
    }
  }

  // 4. Deterministic row-sign canonicalization (preserves W * W^T = I_c)
  let w_canon_data = w_final.data.copy()
  for i in 0..<c {
    let base = i * c
    let mut max_abs = 0.0
    let mut sgn = 1.0
    for j in 0..<c {
      let v = w_canon_data[base + j]
      let av = abs_f64(v)
      if av > max_abs + 1.0e-15 {
        max_abs = av
        sgn = if v < 0.0 { -1.0 } else { 1.0 }
      }
    }
    if sgn < 0.0 {
      for j in 0..<c {
        w_canon_data[base + j] = -w_canon_data[base + j]
      }
    }
  }
  let w_orth : Matrix = { rows: c, cols: c, data: w_canon_data, }

  let unmixing = match mat_mul(w_orth, whitening) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let mixing = match mat_mul_t(whitening_pinv, w_orth) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let sources = match mat_mul_t(whitened, w_orth) {
    Ok(m) => m
    Err(e) => return Err(e)
  }

  Ok({
    algorithm: cfg.algorithm,
    contrast: cfg.contrast,
    n_samples: n,
    n_features: p,
    n_components: c,
    mean,
    whitening,
    whitening_pinv,
    whitened,
    w_orth,
    unmixing,
    mixing,
    sources,
    n_iter: total_iters,
    converged,
  })
}

///|
/// Unmix new observations `x_new (n_new x p)` into estimated independent sources `S_new = (X_new - mean) * unmixing^T`.
pub fn FastIcaModel::transform(
  self : FastIcaModel,
  x_new : Matrix,
) -> Result[Matrix, PlsError] {
  if x_new.cols != self.n_features {
    return Err(
      InvalidDimension(
        "FastIcaModel::transform channel count " +
        x_new.cols.to_string() +
        " != fitted " +
        self.n_features.to_string(),
      ),
    )
  }
  let xc_data = Array::make(x_new.rows * x_new.cols, 0.0)
  for i in 0..<x_new.rows {
    let base = i * x_new.cols
    for j in 0..<x_new.cols {
      xc_data[base + j] = x_new.data[base + j] - self.mean[j]
    }
  }
  let xc : Matrix = { rows: x_new.rows, cols: x_new.cols, data: xc_data, }
  mat_mul_t(xc, self.unmixing)
}

///|
/// Reconstruct observations from independent sources: `X_hat = S * mixing^T + 1 * mean^T`.
pub fn FastIcaModel::inverse_transform(
  self : FastIcaModel,
  s : Matrix,
) -> Result[Matrix, PlsError] {
  if s.cols != self.n_components {
    return Err(
      InvalidDimension(
        "FastIcaModel::inverse_transform source count " +
        s.cols.to_string() +
        " != fitted " +
        self.n_components.to_string(),
      ),
    )
  }
  let xc_hat = match mat_mul_t(s, self.mixing) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let out = xc_hat.data.copy()
  for i in 0..<xc_hat.rows {
    let base = i * self.n_features
    for j in 0..<self.n_features {
      out[base + j] = out[base + j] + self.mean[j]
    }
  }
  Ok({ rows: xc_hat.rows, cols: self.n_features, data: out, })
}

///|
/// Amari blind-source-separation performance index for square product `P = W_unmix * A_true`.
/// Returns `0.0` for exact permutation + scaling recovery (values `< 0.05` indicate high-fidelity separation).
pub fn amari_error(
  unmixing : Matrix,
  true_mixing : Matrix,
) -> Result[Double, PlsError] {
  let prod = match mat_mul(unmixing, true_mixing) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  if prod.rows != prod.cols || prod.rows < 2 {
    return Err(
      InvalidDimension(
        "amari_error requires W_unmix * A_true to be square with c >= 2",
      ),
    )
  }
  let c = prod.rows
  let mut row_term = 0.0
  for i in 0..<c {
    let mut sum_abs = 0.0
    let mut max_abs = 0.0
    for j in 0..<c {
      let a = abs_f64(prod.data[i * c + j])
      sum_abs = sum_abs + a
      if a > max_abs {
        max_abs = a
      }
    }
    if max_abs <= 1.0e-30 {
      return Err(SingularMatrix("Zero row in W_unmix * A_true"))
    }
    row_term = row_term + (sum_abs / max_abs - 1.0)
  }
  let mut col_term = 0.0
  for j in 0..<c {
    let mut sum_abs = 0.0
    let mut max_abs = 0.0
    for i in 0..<c {
      let a = abs_f64(prod.data[i * c + j])
      sum_abs = sum_abs + a
      if a > max_abs {
        max_abs = a
      }
    }
    if max_abs <= 1.0e-30 {
      return Err(SingularMatrix("Zero column in W_unmix * A_true"))
    }
    col_term = col_term + (sum_abs / max_abs - 1.0)
  }
  let denom = (2 * c * (c - 1)).to_double()
  Ok((row_term + col_term) / denom)
}

///|
/// Compute best greedy 1-to-1 matched absolute Pearson correlations between estimated sources `s_est`
/// and ground-truth sources `s_true` (invariant to permutation and sign ambiguity of ICA).
pub fn source_recovery_correlations(
  s_est : Matrix,
  s_true : Matrix,
) -> Result[Array[Double], PlsError] {
  if s_est.rows != s_true.rows || s_est.cols != s_true.cols {
    return Err(InvalidDimension("source_recovery_correlations shape mismatch"))
  }
  let n = s_est.rows
  let c = s_est.cols
  let corr_mat = Array::make(c * c, 0.0)
  for i in 0..<c {
    let est_col = match s_est.col(i) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let mut me = 0.0
    for v in est_col {
      me = me + v
    }
    me = me / n.to_double()
    let mut se = 0.0
    for v in est_col {
      let d = v - me
      se = se + d * d
    }
    let std_e = se.sqrt()
    for j in 0..<c {
      let true_col = match s_true.col(j) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      let mut mt = 0.0
      for v in true_col {
        mt = mt + v
      }
      mt = mt / n.to_double()
      let mut st = 0.0
      let mut cov = 0.0
      for t in 0..<n {
        let de = est_col[t] - me
        let dt = true_col[t] - mt
        st = st + dt * dt
        cov = cov + de * dt
      }
      let denom = std_e * st.sqrt()
      corr_mat[i * c + j] = if denom > 1.0e-30 {
        abs_f64(cov / denom)
      } else {
        0.0
      }
    }
  }
  // Greedy maximum absolute correlation assignment (optimal for well-separated sources)
  let used_est = Array::make(c, false)
  let used_true = Array::make(c, false)
  let matched = Array::make(c, 0.0)
  for _ in 0..<c {
    let mut best_val = -1.0
    let mut best_i = 0
    let mut best_j = 0
    for i in 0..<c {
      if used_est[i] {
        continue
      }
      for j in 0..<c {
        if used_true[j] {
          continue
        }
        let v = corr_mat[i * c + j]
        if v > best_val {
          best_val = v
          best_i = i
          best_j = j
        }
      }
    }
    used_est[best_i] = true
    used_true[best_j] = true
    matched[best_j] = best_val
  }
  Ok(matched)
}
