///|
/// Per-sample ASTM E1655 multivariate calibration diagnostic metrics for a `PlsModel`.
#derive(Debug, Eq, ToJson)
pub(all) struct PlsSampleDiagnostic {
  sample_index : Int32
  /// Hat-matrix leverage `h_i = 1/n + t_i^T (T^T T)^{-1} t_i`.
  leverage : Double
  /// PLS score-space Hotelling `T^2_i = (n - 1) * t_i^T (T^T T)^{-1} t_i`.
  t2 : Double
  /// Predictor-space residual sum of squares `SPE_i = ||x_{0,i} - P t_i||_2^2`.
  spe : Double
  /// Studentized Y-residual RMS (present when ground-truth `Y` is supplied).
  studentized_residual : Double?
  leverage_exceeded : Bool
  t2_exceeded : Bool
  spe_exceeded : Bool
  residual_exceeded : Bool
  is_outlier : Bool
}

///|
/// Full ASTM E1655 multivariate outlier and applicability-domain diagnostic report
/// for calibration or new test samples evaluated against a fitted `PlsModel`.
#derive(Debug, Eq, ToJson)
pub(all) struct PlsDiagnosticsReport {
  n_train : Int32
  n_eval : Int32
  n_features : Int32
  n_components : Int32
  /// ASTM E1655 leverage warning limit `h* = 3 * (A + 1) / n_train`.
  leverage_limit : Double
  /// Phase II 95% Hotelling `T^2` upper control limit in PLS score space.
  t2_limit_95 : Double
  /// Phase II 99% Hotelling `T^2` upper control limit in PLS score space.
  t2_limit_99 : Double
  /// Box / Nomikos-MacGregor `g * chi^2_h` 95% `X`-space SPE limit derived from training residuals.
  spe_limit_95 : Double
  /// Studentized Y-residual outlier threshold (`3.0`).
  studentized_residual_limit : Double
  n_outliers : Int32
  samples : Array[PlsSampleDiagnostic]
}

///|
/// Result of Eriksson et al. (2006) deterministic `Y`-scrambling permutation validation
/// testing whether a wide-matrix PLS calibration model is statistically genuine or overfit.
#derive(Debug, Eq, ToJson)
pub(all) struct PlsPermutationResult {
  algorithm : PlsAlgorithm
  scaling : ScalingMode
  n_components : Int32
  n_permutations : Int32
  cv_folds : Int32
  seed : UInt64
  true_r2_y : Double
  true_q2 : Double
  permuted_correlations : Array[Double]
  permuted_r2_y : Array[Double]
  permuted_q2 : Array[Double]
  /// Phipson-Smyth empirical p-value `(1 + count(perm_r2 >= true_r2)) / (B + 1)`.
  p_value_r2 : Double
  /// Phipson-Smyth empirical p-value `(1 + count(perm_q2 >= true_q2)) / (B + 1)`.
  p_value_q2 : Double
  /// OLS regression intercept of `R^2_Y` vs `|corr(Y, Y_perm)|` at correlation `0`.
  r2_intercept : Double
  /// OLS regression intercept of `Q^2` vs `|corr(Y, Y_perm)|` at correlation `0`.
  q2_intercept : Double
  /// `true` iff `p_value_q2 < 0.05` and `q2_intercept < 0.05` and `true_q2 > mean(perm_q2)`.
  validated_non_overfit : Bool
}

///|
/// High-precision chi-square quantile `chi^2_p(df)` via Wilson-Hilferty initialization
/// refined using `f_dist_quantile(p, df, 1e9) * df` (exact limit as `d2 -> inf`).
fn chi2_quantile_approx(p : Double, df : Double) -> Result[Double, PlsError] {
  if !is_finite(p) || p <= 0.0 || p >= 1.0 || !is_finite(df) || df <= 0.0 {
    return Err(
      InvalidParameters("chi2_quantile_approx requires 0 < p < 1 and df > 0"),
    )
  }
  let df_eff = max_f64(0.5, df)
  let fv = match f_dist_quantile(p, df_eff, 1.0e8) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  Ok(df_eff * fv)
}

///|
/// Compute ASTM E1655 multivariate diagnostics (leverage `h_i`, Hotelling `T^2_i`,
/// `X`-space `SPE_i`, and optional studentized `Y`-residuals) for `x_new` against a fitted `PlsModel`.
/// `x_train` is passed to compute the training `X`-space SPE reference distribution (`spe_limit_95`).
pub fn diagnose_pls_samples(
  model : PlsModel,
  x_train : Matrix,
  x_new : Matrix,
  y_new_opt~ : Matrix? = None,
) -> Result[PlsDiagnosticsReport, PlsError] {
  if x_train.rows != model.n_samples || x_train.cols != model.n_features {
    return Err(
      InvalidDimension(
        "diagnose_pls_samples x_train shape does not match model",
      ),
    )
  }
  if x_new.cols != model.n_features {
    return Err(
      InvalidDimension(
        "diagnose_pls_samples x_new feature count (" +
        x_new.cols.to_string() +
        ") != model features (" +
        model.n_features.to_string() +
        ")",
      ),
    )
  }
  match y_new_opt {
    Some(yn) =>
      if yn.rows != x_new.rows || yn.cols != model.n_targets {
        return Err(
          InvalidDimension(
            "diagnose_pls_samples y_new shape does not match x_new and model targets",
          ),
        )
      }
    None => ()
  }

  let n_tr = model.n_samples
  let a = model.n_components
  let p = model.n_features
  let n_ev = x_new.rows

  // (T_train^T T_train)^{-1}
  let ttt = match mat_t_mul(model.x_scores, model.x_scores) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let ttt_inv = match mat_inverse(ttt) {
    Ok(m) => m
    Err(e) => return Err(e)
  }

  // Training X-space SPE reference distribution -> Box g * chi^2_h 95% limit
  let x_tr0 = match transform_matrix(x_train, model.x_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let x_tr_hat = match mat_mul_t(model.x_scores, model.x_loadings) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let tr_spes = Array::make(n_tr, 0.0)
  let mut spe_mean = 0.0
  for i in 0..<n_tr {
    let base = i * p
    let mut s = 0.0
    for j in 0..<p {
      let e = x_tr0.data[base + j] - x_tr_hat.data[base + j]
      s = s + e * e
    }
    tr_spes[i] = s
    spe_mean = spe_mean + s
  }
  spe_mean = spe_mean / n_tr.to_double()
  let mut spe_var = 0.0
  for s in tr_spes {
    let d = s - spe_mean
    spe_var = spe_var + d * d
  }
  spe_var = if n_tr > 1 { spe_var / (n_tr - 1).to_double() } else { 0.0 }
  let spe_limit_95 = if spe_mean <= 1.0e-15 {
    0.0
  } else if spe_var <= 1.0e-18 {
    spe_mean * 1.5
  } else {
    let g = spe_var / (2.0 * spe_mean)
    let h_df = max_f64(1.0, 2.0 * spe_mean * spe_mean / spe_var)
    match chi2_quantile_approx(0.95, h_df) {
      Ok(q) => g * q
      Err(e) => return Err(e)
    }
  }

  // Hotelling T^2 Phase II 95% and 99% UCLs
  let a_f = a.to_double()
  let n_f = n_tr.to_double()
  let d2 = max_f64(1.0, (n_tr - a).to_double())
  let f95 = match f_dist_quantile(0.95, a_f, d2) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let f99 = match f_dist_quantile(0.99, a_f, d2) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let t2_scale = a_f * (n_f * n_f - 1.0) / (n_f * d2)
  let t2_limit_95 = t2_scale * f95
  let t2_limit_99 = t2_scale * f99
  let leverage_limit = 3.0 * (a + 1).to_double() / n_f
  let res_limit = 3.0

  // Evaluate new samples
  let x_ev0 = match transform_matrix(x_new, model.x_scaler) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let t_ev = match model.transform_x(x_new) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let x_ev_hat = match mat_mul_t(t_ev, model.x_loadings) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let y_pred_opt : Matrix? = match y_new_opt {
    Some(_) =>
      match model.predict(x_new) {
        Ok(yp) => Some(yp)
        Err(e) => return Err(e)
      }
    None => None
  }

  let samples : Array[PlsSampleDiagnostic] = []
  let mut n_outliers = 0
  let inv_n = 1.0 / n_f
  let rmsec_safe = max_f64(1.0e-12, model.rmsec)

  for i in 0..<n_ev {
    // Quadratic form q_i = t_i^T (T^T T)^{-1} t_i
    let t_base = i * a
    let mut quad = 0.0
    for r in 0..<a {
      let tr_val = t_ev.data[t_base + r]
      let inv_base = r * a
      for c in 0..<a {
        quad = quad +
          tr_val * ttt_inv.data[inv_base + c] * t_ev.data[t_base + c]
      }
    }
    let leverage = inv_n + max_f64(0.0, quad)
    let t2 = (n_tr - 1).to_double() * max_f64(0.0, quad)

    let x_base = i * p
    let mut spe = 0.0
    for j in 0..<p {
      let e = x_ev0.data[x_base + j] - x_ev_hat.data[x_base + j]
      spe = spe + e * e
    }

    let stud_res : Double? = match (y_new_opt, y_pred_opt) {
      (Some(yn), Some(yp)) => {
        let m = model.n_targets
        let y_base = i * m
        let mut sse = 0.0
        for c in 0..<m {
          let d = yn.data[y_base + c] - yp.data[y_base + c]
          sse = sse + d * d
        }
        let rms = (sse / m.to_double()).sqrt()
        let denom = rmsec_safe *
          max_f64(1.0e-6, 1.0 - min_f64(leverage, 0.999999)).sqrt()
        Some(rms / denom)
      }
      (None, _) | (_, None) => None
    }

    let lev_ex = leverage > leverage_limit
    let t2_ex = t2 > t2_limit_95
    let spe_ex = spe_limit_95 > 0.0 && spe > spe_limit_95
    let res_ex = match stud_res {
      Some(sr) => sr > res_limit
      None => false
    }
    let is_out = lev_ex || t2_ex || spe_ex || res_ex
    if is_out {
      n_outliers = n_outliers + 1
    }
    samples.push({
      sample_index: i,
      leverage,
      t2,
      spe,
      studentized_residual: stud_res,
      leverage_exceeded: lev_ex,
      t2_exceeded: t2_ex,
      spe_exceeded: spe_ex,
      residual_exceeded: res_ex,
      is_outlier: is_out,
    })
  }

  Ok({
    n_train: n_tr,
    n_eval: n_ev,
    n_features: p,
    n_components: a,
    leverage_limit,
    t2_limit_95,
    t2_limit_99,
    spe_limit_95,
    studentized_residual_limit: res_limit,
    n_outliers,
    samples,
  })
}

///|
fn matrix_flat_corr(a : Matrix, b : Matrix) -> Double {
  let len = a.data.length()
  if len == 0 {
    return 0.0
  }
  let mut ma = 0.0
  let mut mb = 0.0
  for i in 0..<len {
    ma = ma + a.data[i]
    mb = mb + b.data[i]
  }
  ma = ma / len.to_double()
  mb = mb / len.to_double()
  let mut num = 0.0
  let mut da = 0.0
  let mut db = 0.0
  for i in 0..<len {
    let xa = a.data[i] - ma
    let xb = b.data[i] - mb
    num = num + xa * xb
    da = da + xa * xa
    db = db + xb * xb
  }
  let denom = (da * db).sqrt()
  if denom > 1.0e-15 {
    clamp_f64(num / denom, -1.0, 1.0)
  } else {
    0.0
  }
}

///|
fn ols_intercept(xs : Array[Double], ys : Array[Double]) -> Double {
  let n = xs.length()
  if n == 0 {
    return 0.0
  }
  let mut mx = 0.0
  let mut my = 0.0
  for i in 0..<n {
    mx = mx + xs[i]
    my = my + ys[i]
  }
  mx = mx / n.to_double()
  my = my / n.to_double()
  let mut num = 0.0
  let mut den = 0.0
  for i in 0..<n {
    let dx = xs[i] - mx
    num = num + dx * (ys[i] - my)
    den = den + dx * dx
  }
  let slope = if den > 1.0e-15 { num / den } else { 0.0 }
  my - slope * mx
}

///|
/// Perform Eriksson et al. (2006) deterministic `Y`-scrambling permutation validation
/// on `(x, y)` using `SplitMix64(seed)` Fisher-Yates row shuffles.
/// Computes empirical Phipson-Smyth p-values and Eriksson correlation-zero intercepts
/// for both `R^2_Y` and cross-validated `Q^2`.
pub fn permutation_test_pls(
  x : Matrix,
  y : Matrix,
  n_components : Int32,
  n_permutations~ : Int32 = 30,
  algorithm~ : PlsAlgorithm = Simpls,
  scaling~ : ScalingMode = AutoScale,
  cv_folds~ : Int32 = 5,
  seed~ : UInt64 = 2026UL,
) -> Result[PlsPermutationResult, PlsError] {
  if n_permutations < 5 || n_permutations > 500 {
    return Err(
      InvalidParameters(
        "permutation_test_pls requires 5 <= n_permutations <= 500",
      ),
    )
  }
  let cfg = PlsConfig::default(n_components, algorithm~, scaling~)
  let true_model = match fit_pls(x, y, cfg) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let true_cv = match
    cross_validate_pls(
      x,
      y,
      n_components,
      algorithm~,
      scaling~,
      strategy=KFold(cv_folds, None),
    ) {
    Ok(cv) => cv
    Err(e) => return Err(e)
  }
  let true_r2_y = true_model.r2_y
  let true_q2 = true_cv.metrics[n_components - 1].q2

  let n = x.rows
  let rng = SplitMix64::new(seed)
  let perm_corrs : Array[Double] = []
  let perm_r2s : Array[Double] = []
  let perm_q2s : Array[Double] = []
  let mut ge_r2 = 0
  let mut ge_q2 = 0
  let mut sum_perm_q2 = 0.0

  // Include (1.0, true_metric) anchor per Eriksson et al. (2006) intercept fit
  let fit_xs : Array[Double] = [1.0]
  let fit_r2s : Array[Double] = [true_r2_y]
  let fit_q2s : Array[Double] = [true_q2]

  for _ in 0..<n_permutations {
    let idx = Array::makei(n, fn(i) { i })
    // Deterministic Fisher-Yates shuffle
    for rev in 0..<(n - 1) {
      let i = n - 1 - rev
      let j = (rng.next_u64() % (i + 1).to_uint64()).to_int()
      let tmp = idx[i]
      idx[i] = idx[j]
      idx[j] = tmp
    }
    let y_perm = match y.select_rows(idx) {
      Ok(m) => m
      Err(e) => return Err(e)
    }
    let corr = abs_f64(matrix_flat_corr(y, y_perm))
    let pm = match fit_pls(x, y_perm, cfg) {
      Ok(m) => m
      Err(e) => return Err(e)
    }
    let pcv = match
      cross_validate_pls(
        x,
        y_perm,
        n_components,
        algorithm~,
        scaling~,
        strategy=KFold(cv_folds, None),
      ) {
      Ok(cv) => cv
      Err(e) => return Err(e)
    }
    let pr2 = pm.r2_y
    let pq2 = pcv.metrics[n_components - 1].q2
    perm_corrs.push(corr)
    perm_r2s.push(pr2)
    perm_q2s.push(pq2)
    fit_xs.push(corr)
    fit_r2s.push(pr2)
    fit_q2s.push(pq2)
    sum_perm_q2 = sum_perm_q2 + pq2
    if pr2 >= true_r2_y {
      ge_r2 = ge_r2 + 1
    }
    if pq2 >= true_q2 {
      ge_q2 = ge_q2 + 1
    }
  }

  let denom = (n_permutations + 1).to_double()
  let p_value_r2 = (1 + ge_r2).to_double() / denom
  let p_value_q2 = (1 + ge_q2).to_double() / denom
  let r2_intercept = ols_intercept(fit_xs, fit_r2s)
  let q2_intercept = ols_intercept(fit_xs, fit_q2s)
  let mean_perm_q2 = sum_perm_q2 / n_permutations.to_double()
  let validated_non_overfit = p_value_q2 < 0.05 &&
    q2_intercept < 0.05 &&
    true_q2 > mean_perm_q2

  Ok({
    algorithm,
    scaling,
    n_components,
    n_permutations,
    cv_folds,
    seed,
    true_r2_y,
    true_q2,
    permuted_correlations: perm_corrs,
    permuted_r2_y: perm_r2s,
    permuted_q2: perm_q2s,
    p_value_r2,
    p_value_q2,
    r2_intercept,
    q2_intercept,
    validated_non_overfit,
  })
}
