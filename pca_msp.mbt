///|
/// Control-chart alarm status for a single monitored batch or sensor observation.
#derive(Debug, Eq, ToJson)
pub(all) enum FaultStatus {
  /// Both Hotelling `T^2` and `SPE` lie within 95% warning control limits.
  Normal
  /// Statistic exceeds the 95% warning limit (`UCL_95`) but remains within 99% action limit (`UCL_99`).
  Warning
  /// Statistic exceeds the 99% action control limit (`UCL_99`).
  Alarm
}

///|
/// Human-readable label for `FaultStatus`.
pub fn FaultStatus::to_string(self : FaultStatus) -> String {
  match self {
    Normal => "Normal"
    Warning => "Warning"
    Alarm => "Alarm"
  }
}

///|
/// Fitted PCA Multivariate Statistical Process Monitoring model with exact
/// Hotelling `T^2` (`F`-distribution) and SPE / `Q`-Residual (Jackson-Mudholkar 1979) control limits.
#derive(Debug, Eq, ToJson)
pub(all) struct PcaMspModel {
  n_samples : Int32
  n_features : Int32
  n_components : Int32
  scaler : ScalerParams
  /// Orthonormal PCA loading matrix `P (p x a)` satisfying `P^T P = I_a`.
  loadings : Matrix
  /// Training PCA score matrix `T (n x a) = X_0 * P`.
  scores : Matrix
  /// All sample covariance eigenvalues `lambda_k = sigma_k^2 / (n - 1)` sorted descending (`length = min(n, p)`).
  all_eigenvalues : Array[Double]
  /// Retained eigenvalues for the top `a` principal components.
  eigenvalues : Array[Double]
  /// Fraction of total variance explained by each retained PC.
  explained_variance_ratio : Array[Double]
  /// Cumulative explained variance ratio across the top `a` PCs.
  cumulative_explained_variance : Double
  /// Significance level for warning limit (default `0.05` -> 95% UCL).
  alpha_warn : Double
  /// Significance level for alarm limit (default `0.01` -> 99% UCL).
  alpha_alarm : Double
  /// Phase I Hotelling `T^2` 95% UCL: `a*(n-1)/(n-a) * F_{0.95}(a, n-a)`.
  t2_ucl_95 : Double
  /// Phase I Hotelling `T^2` 99% UCL: `a*(n-1)/(n-a) * F_{0.99}(a, n-a)`.
  t2_ucl_99 : Double
  /// Phase II Hotelling `T^2` 95% UCL for new observations: `a*(n^2-1)/(n*(n-a)) * F_{0.95}(a, n-a)`.
  t2_phase2_ucl_95 : Double
  /// Phase II Hotelling `T^2` 99% UCL for new observations: `a*(n^2-1)/(n*(n-a)) * F_{0.99}(a, n-a)`.
  t2_phase2_ucl_99 : Double
  /// Jackson-Mudholkar residual moments `(theta1, theta2, theta3, h0)`.
  theta1 : Double
  theta2 : Double
  theta3 : Double
  h0 : Double
  /// Jackson-Mudholkar SPE / `Q`-Residual 95% UCL.
  spe_ucl_95 : Double
  /// Jackson-Mudholkar SPE / `Q`-Residual 99% UCL.
  spe_ucl_99 : Double
  /// Westerhuis `T^2` fault-contribution operator `M = P * diag(1/sqrt(lambda_a)) * P^T (p x p)`.
  t2_contrib_operator : Matrix
  /// Training sample Hotelling `T^2` values.
  train_t2 : Array[Double]
  /// Training sample SPE / `Q`-Residual values.
  train_spe : Array[Double]
}

///|
/// Per-sample process monitoring diagnostic with exact Westerhuis variable fault contributions.
#derive(Debug, Eq, ToJson)
pub(all) struct PcaMspSampleDiagnostic {
  sample_index : Int32
  t2 : Double
  spe : Double
  t2_status : FaultStatus
  spe_status : FaultStatus
  overall_status : FaultStatus
  /// Non-negative per-variable `T^2` contributions summing exactly to `t2`.
  t2_contributions : Array[Double]
  /// Non-negative per-variable `SPE` contributions (`e_j^2`) summing exactly to `spe`.
  spe_contributions : Array[Double]
  /// Index of variable with largest `T^2` contribution.
  top_t2_fault_var : Int32
  /// Index of variable with largest `SPE` contribution.
  top_spe_fault_var : Int32
}

///|
/// Batch monitoring report over a set of observations.
#derive(Debug, Eq, ToJson)
pub(all) struct PcaMspMonitorResult {
  use_phase2_limits : Bool
  t2_ucl_95 : Double
  t2_ucl_99 : Double
  spe_ucl_95 : Double
  spe_ucl_99 : Double
  scores : Matrix
  samples : Array[PcaMspSampleDiagnostic]
  n_normal : Int32
  n_warning : Int32
  n_alarm : Int32
}

///|
fn jackson_mudholkar_ucl(
  theta1 : Double,
  theta2 : Double,
  h0 : Double,
  alpha : Double,
) -> Result[Double, PlsError] {
  if theta1 <= 1.0e-15 || theta2 <= 1.0e-30 {
    return Ok(0.0)
  }
  let z = match normal_quantile(1.0 - alpha) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  if abs_f64(h0) < 1.0e-6 {
    // Degenerate h0 -> 0 limiting exponential form
    let arg = z * (2.0 * theta2).sqrt() / theta1
    return Ok(theta1 * @math.exp(arg))
  }
  let term1 = z * (2.0 * theta2 * h0 * h0).sqrt() / theta1
  let term2 = theta2 * h0 * (h0 - 1.0) / (theta1 * theta1)
  let base = 1.0 + term1 + term2
  if base <= 0.0 {
    return Ok(0.0)
  }
  Ok(theta1 * @math.pow(base, 1.0 / h0))
}

///|
fn classify_stat(val : Double, ucl95 : Double, ucl99 : Double) -> FaultStatus {
  if val > ucl99 {
    Alarm
  } else if val > ucl95 {
    Warning
  } else {
    Normal
  }
}

///|
fn worst_status(a : FaultStatus, b : FaultStatus) -> FaultStatus {
  match (a, b) {
    (Alarm, _) | (_, Alarm) => Alarm
    (Warning, _) | (_, Warning) => Warning
    _ => Normal
  }
}

///|
/// Fit a PCA Multivariate Statistical Process Monitoring model on in-control training data `x (n x p)`.
pub fn fit_pca_msp(
  x : Matrix,
  n_components : Int32,
  scaling~ : ScalingMode = AutoScale,
  alpha_warn~ : Double = 0.05,
  alpha_alarm~ : Double = 0.01,
) -> Result[PcaMspModel, PlsError] {
  let n = x.rows
  let p = x.cols
  if n < 3 || p < 2 {
    return Err(
      InvalidDimension(
        "fit_pca_msp requires n >= 3 observations and p >= 2 variables",
      ),
    )
  }
  let max_a = if n - 1 < p { n - 1 } else { p }
  if n_components < 1 || n_components > max_a {
    return Err(
      InvalidParameters(
        "fit_pca_msp n_components (" +
        n_components.to_string() +
        ") must be in [1, min(n - 1, p) = " +
        max_a.to_string() +
        "]",
      ),
    )
  }
  if !is_finite(alpha_warn) ||
    !is_finite(alpha_alarm) ||
    alpha_alarm <= 0.0 ||
    alpha_warn <= alpha_alarm ||
    alpha_warn >= 0.5 {
    return Err(
      InvalidParameters(
        "fit_pca_msp requires 0 < alpha_alarm < alpha_warn < 0.5",
      ),
    )
  }

  let scaler = match fit_scaler(x, scaling, ddof=1) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let x0 = match transform_matrix(x, scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let svd = match thin_svd(x0) {
    Ok(r) => r
    Err(e) => return Err(e)
  }

  let rank = svd.s.length()
  let denom = (n - 1).to_double()
  let all_eigs = Array::make(rank, 0.0)
  let mut total_var = 0.0
  for k in 0..<rank {
    let lam = svd.s[k] * svd.s[k] / denom
    all_eigs[k] = lam
    total_var = total_var + lam
  }
  if total_var <= 1.0e-30 {
    return Err(SingularMatrix("Zero-variance data in fit_pca_msp"))
  }

  let eigs = Array::make(n_components, 0.0)
  let evr = Array::make(n_components, 0.0)
  let mut cum_evr = 0.0
  for k in 0..<n_components {
    let lam = all_eigs[k]
    if lam <= 1.0e-14 * all_eigs[0] {
      return Err(
        SingularMatrix(
          "Principal component #" +
          (k + 1).to_string() +
          " has near-zero variance (" +
          lam.to_string() +
          "); reduce n_components",
        ),
      )
    }
    eigs[k] = lam
    let r = lam / total_var
    evr[k] = r
    cum_evr = cum_evr + r
  }

  // Loadings P (p x a) = Vt[0..a]^T
  let p_data = Array::make(p * n_components, 0.0)
  for k in 0..<n_components {
    for j in 0..<p {
      p_data[j * n_components + k] = svd.vt.data[k * p + j]
    }
  }
  let loadings : Matrix = { rows: p, cols: n_components, data: p_data, }
  let scores = match mat_mul(x0, loadings) {
    Ok(m) => m
    Err(e) => return Err(e)
  }

  // Hotelling T^2 UCLs from exact F-distribution quantile F_{1-alpha}(a, n - a)
  let a_f = n_components.to_double()
  let n_f = n.to_double()
  let df2 = (n - n_components).to_double()
  let f95 = match f_dist_quantile(1.0 - alpha_warn, a_f, df2) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let f99 = match f_dist_quantile(1.0 - alpha_alarm, a_f, df2) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let phase1_factor = a_f * (n_f - 1.0) / df2
  let phase2_factor = a_f * (n_f * n_f - 1.0) / (n_f * df2)
  let t2_ucl_95 = phase1_factor * f95
  let t2_ucl_99 = phase1_factor * f99
  let t2_phase2_ucl_95 = phase2_factor * f95
  let t2_phase2_ucl_99 = phase2_factor * f99

  // Jackson-Mudholkar (1979) SPE / Q-Residual UCLs from residual eigenvalues
  let mut theta1 = 0.0
  let mut theta2 = 0.0
  let mut theta3 = 0.0
  for k in n_components..<rank {
    let lam = all_eigs[k]
    if lam > 0.0 {
      theta1 = theta1 + lam
      theta2 = theta2 + lam * lam
      theta3 = theta3 + lam * lam * lam
    }
  }
  let h0 = if theta2 > 1.0e-30 {
    1.0 - 2.0 * theta1 * theta3 / (3.0 * theta2 * theta2)
  } else {
    1.0
  }
  let spe_ucl_95 = match jackson_mudholkar_ucl(theta1, theta2, h0, alpha_warn) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let spe_ucl_99 = match
    jackson_mudholkar_ucl(theta1, theta2, h0, alpha_alarm) {
    Ok(v) => v
    Err(e) => return Err(e)
  }

  // Westerhuis T^2 variable fault contribution operator M = P * diag(1/sqrt(lambda)) * P^T
  let m_data = Array::make(p * p, 0.0)
  for k in 0..<n_components {
    let inv_s = 1.0 / eigs[k].sqrt()
    for i in 0..<p {
      let pik = loadings.data[i * n_components + k] * inv_s
      for j in 0..<p {
        m_data[i * p + j] = m_data[i * p + j] +
          pik * loadings.data[j * n_components + k]
      }
    }
  }
  let t2_contrib_operator : Matrix = { rows: p, cols: p, data: m_data, }

  // Training T^2 and SPE statistics
  let train_t2 = Array::make(n, 0.0)
  let train_spe = Array::make(n, 0.0)
  let x_recon = match mat_mul_t(scores, loadings) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  for i in 0..<n {
    let mut t2 = 0.0
    for k in 0..<n_components {
      let tik = scores.data[i * n_components + k]
      t2 = t2 + tik * tik / eigs[k]
    }
    train_t2[i] = t2
    let mut spe = 0.0
    let base = i * p
    for j in 0..<p {
      let eij = x0.data[base + j] - x_recon.data[base + j]
      spe = spe + eij * eij
    }
    train_spe[i] = spe
  }

  Ok({
    n_samples: n,
    n_features: p,
    n_components,
    scaler,
    loadings,
    scores,
    all_eigenvalues: all_eigs,
    eigenvalues: eigs,
    explained_variance_ratio: evr,
    cumulative_explained_variance: cum_evr,
    alpha_warn,
    alpha_alarm,
    t2_ucl_95,
    t2_ucl_99,
    t2_phase2_ucl_95,
    t2_phase2_ucl_99,
    theta1,
    theta2,
    theta3,
    h0,
    spe_ucl_95,
    spe_ucl_99,
    t2_contrib_operator,
    train_t2,
    train_spe,
  })
}

///|
/// Monitor a batch of observations `x_new` against a fitted `PcaMspModel`, computing
/// Hotelling `T^2`, SPE / `Q`-Residual, 95%/99% alarm status, and exact Westerhuis
/// variable-wise fault contributions for online root-cause diagnosis.
pub fn PcaMspModel::monitor(
  self : PcaMspModel,
  x_new : Matrix,
  use_phase2_limits~ : Bool = true,
) -> Result[PcaMspMonitorResult, PlsError] {
  if x_new.cols != self.n_features {
    return Err(
      InvalidDimension(
        "PcaMspModel::monitor feature count " +
        x_new.cols.to_string() +
        " != fitted " +
        self.n_features.to_string(),
      ),
    )
  }
  let x0 = match transform_matrix(x_new, self.scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let scores = match mat_mul(x0, self.loadings) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let x_recon = match mat_mul_t(scores, self.loadings) {
    Ok(m) => m
    Err(e) => return Err(e)
  }

  let t2_lim_95 = if use_phase2_limits {
    self.t2_phase2_ucl_95
  } else {
    self.t2_ucl_95
  }
  let t2_lim_99 = if use_phase2_limits {
    self.t2_phase2_ucl_99
  } else {
    self.t2_ucl_99
  }
  let spe_lim_95 = self.spe_ucl_95
  let spe_lim_99 = self.spe_ucl_99

  let n = x_new.rows
  let p = self.n_features
  let a = self.n_components
  let samples : Array[PcaMspSampleDiagnostic] = []
  let mut n_normal = 0
  let mut n_warning = 0
  let mut n_alarm = 0

  for i in 0..<n {
    let row_x0 = match x0.row(i) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let mut t2 = 0.0
    for k in 0..<a {
      let tik = scores.data[i * a + k]
      t2 = t2 + tik * tik / self.eigenvalues[k]
    }
    let m_x0 = match mat_vec_mul(self.t2_contrib_operator, row_x0) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let t2_contribs = Array::make(p, 0.0)
    let mut top_t2_idx = 0
    let mut top_t2_val = -1.0
    for j in 0..<p {
      let c = m_x0[j] * m_x0[j]
      t2_contribs[j] = c
      if c > top_t2_val {
        top_t2_val = c
        top_t2_idx = j
      }
    }

    let spe_contribs = Array::make(p, 0.0)
    let mut spe = 0.0
    let mut top_spe_idx = 0
    let mut top_spe_val = -1.0
    let base = i * p
    for j in 0..<p {
      let eij = x0.data[base + j] - x_recon.data[base + j]
      let c = eij * eij
      spe_contribs[j] = c
      spe = spe + c
      if c > top_spe_val {
        top_spe_val = c
        top_spe_idx = j
      }
    }

    let t2_status = classify_stat(t2, t2_lim_95, t2_lim_99)
    let spe_status = classify_stat(spe, spe_lim_95, spe_lim_99)
    let overall = worst_status(t2_status, spe_status)
    match overall {
      Normal => n_normal = n_normal + 1
      Warning => n_warning = n_warning + 1
      Alarm => n_alarm = n_alarm + 1
    }

    samples.push({
      sample_index: i,
      t2,
      spe,
      t2_status,
      spe_status,
      overall_status: overall,
      t2_contributions: t2_contribs,
      spe_contributions: spe_contribs,
      top_t2_fault_var: top_t2_idx,
      top_spe_fault_var: top_spe_idx,
    })
  }

  Ok({
    use_phase2_limits,
    t2_ucl_95: t2_lim_95,
    t2_ucl_99: t2_lim_99,
    spe_ucl_95: spe_lim_95,
    spe_ucl_99: spe_lim_99,
    scores,
    samples,
    n_normal,
    n_warning,
    n_alarm,
  })
}
