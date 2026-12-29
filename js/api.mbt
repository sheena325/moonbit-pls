///|
const SCHEMA_V1 : String = "moonbit.pls.v1"

///|
fn error_envelope(e : @pls.PlsError) -> Json {
  {
    "ok": ToJson::to_json(false),
    "schema": ToJson::to_json(SCHEMA_V1),
    "error": ToJson::to_json(e),
    "message": ToJson::to_json(e.to_string()),
  }
}

///|
fn parse_scaling(raw : String) -> Result[@pls.ScalingMode, @pls.PlsError] {
  match raw.trim().to_lower() {
    "" | "autoscale" | "auto" | "standard" => Ok(@pls.AutoScale)
    "meancenter" | "center" | "mean" => Ok(@pls.MeanCenter)
    "pareto" => Ok(@pls.Pareto)
    _ =>
      Err(
        @pls.InvalidParameters(
          "Unknown scaling '" +
          raw +
          "'; expected autoscale, meancenter, or pareto",
        ),
      )
  }
}

///|
fn parse_pls_algo(raw : String) -> Result[@pls.PlsAlgorithm, @pls.PlsError] {
  match raw.trim().to_lower() {
    "" | "simpls" => Ok(@pls.Simpls)
    "nipals" => Ok(@pls.Nipals)
    _ =>
      Err(
        @pls.InvalidParameters(
          "Unknown PLS algorithm '" + raw + "'; expected simpls or nipals",
        ),
      )
  }
}

///|
fn parse_ica_algo(raw : String) -> Result[@pls.FastIcaAlgorithm, @pls.PlsError] {
  match raw.trim().to_lower() {
    "" | "parallel" | "symmetric" => Ok(@pls.Parallel)
    "deflation" | "deflationary" => Ok(@pls.Deflation)
    _ =>
      Err(
        @pls.InvalidParameters(
          "Unknown FastICA algorithm '" +
          raw +
          "'; expected parallel or deflation",
        ),
      )
  }
}

///|
fn parse_ica_contrast(
  raw : String,
  alpha : Double,
) -> Result[@pls.FastIcaContrast, @pls.PlsError] {
  match raw.trim().to_lower() {
    "" | "logcosh" => Ok(@pls.LogCosh(alpha))
    "exp" => Ok(@pls.Exp)
    "cube" => Ok(@pls.Cube)
    _ =>
      Err(
        @pls.InvalidParameters(
          "Unknown FastICA contrast '" +
          raw +
          "'; expected logcosh, exp, or cube",
        ),
      )
  }
}

///|
fn opt_n_targets(v : Int32) -> Int32? {
  if v > 0 {
    Some(v)
  } else {
    None
  }
}

///|
fn opt_pos_threshold(v : Double) -> Double? {
  if @pls.is_finite(v) && v >= 0.0 {
    Some(v)
  } else {
    None
  }
}

///|
fn opt_q2_threshold(v : Double) -> Double? {
  if @pls.is_finite(v) && v > -1.0e100 {
    Some(v)
  } else {
    None
  }
}

///|
/// Return CSV representation and metadata for a built-in benchmark dataset
/// (regression, FastICA, PCA-MSP, or labeled PLS-DA).
#export_name("dataset_csv_json")
pub fn dataset_csv_json(name : String) -> String {
  match @pls.dataset_by_name(name) {
    Ok(tbl) =>
      match @pls.format_dataset_csv(tbl) {
        Err(e) => error_envelope(e).stringify()
        Ok(csv) => {
          let n_targets = match tbl.y {
            Some(ym) => ym.cols
            None => 0
          }
          let out : Json = {
            "ok": ToJson::to_json(true),
            "schema": ToJson::to_json(SCHEMA_V1),
            "dataset": ToJson::to_json(name),
            "n_samples": ToJson::to_json(tbl.x.rows),
            "n_features": ToJson::to_json(tbl.x.cols),
            "n_targets": ToJson::to_json(n_targets),
            "csv": ToJson::to_json(csv),
          }
          out.stringify()
        }
      }
    Err(e_num) =>
      match @pls.labeled_dataset_by_name(name) {
        Ok(ltbl) =>
          match @pls.format_pls_da_csv(ltbl) {
            Err(e) => error_envelope(e).stringify()
            Ok(csv) => {
              let out : Json = {
                "ok": ToJson::to_json(true),
                "schema": ToJson::to_json(SCHEMA_V1),
                "dataset": ToJson::to_json(name),
                "n_samples": ToJson::to_json(ltbl.x.rows),
                "n_features": ToJson::to_json(ltbl.x.cols),
                "n_targets": ToJson::to_json(0),
                "label_col": ToJson::to_json(ltbl.label_col_name),
                "csv": ToJson::to_json(csv),
              }
              out.stringify()
            }
          }
        Err(_e_lbl) => error_envelope(e_num).stringify()
      }
  }
}

///|
/// Fit and evaluate `PLS-DA` (Partial Least Squares Discriminant Analysis) on labeled CSV data.
#export_name("pls_da_run_json")
pub fn pls_da_run_json(
  train_csv : String,
  eval_csv : String,
  algorithm : String,
  n_components : Int32,
  scaling : String,
  label_col : String,
) -> String {
  let algo = match parse_pls_algo(algorithm) {
    Ok(a) => a
    Err(e) => return error_envelope(e).stringify()
  }
  let sc = match parse_scaling(scaling) {
    Ok(s) => s
    Err(e) => return error_envelope(e).stringify()
  }
  let lbl_opt : String? = if label_col.trim().length() > 0 {
    Some(label_col.trim().to_owned())
  } else {
    None
  }
  let tr_tbl = match @pls.parse_pls_da_csv(train_csv, label_col=lbl_opt) {
    Ok(t) => t
    Err(e) => return error_envelope(e).stringify()
  }
  let model = match
    @pls.fit_pls_da(
      tr_tbl.x,
      tr_tbl.labels,
      n_components,
      algorithm=algo,
      scaling=sc,
    ) {
    Ok(m) => m
    Err(e) => return error_envelope(e).stringify()
  }
  let (eval_x, eval_labels) = if eval_csv.trim().length() > 0 {
    match @pls.parse_pls_da_csv(eval_csv, label_col=lbl_opt) {
      Ok(et) => (et.x, et.labels)
      Err(e) => return error_envelope(e).stringify()
    }
  } else {
    (tr_tbl.x, tr_tbl.labels)
  }
  let pred = match @pls.predict_pls_da(model, eval_x) {
    Ok(p) => p
    Err(e) => return error_envelope(e).stringify()
  }
  let eval_res = match @pls.evaluate_pls_da(model, eval_x, eval_labels) {
    Ok(ev) => ev
    Err(e) => return error_envelope(e).stringify()
  }
  let out : Json = {
    "ok": ToJson::to_json(true),
    "schema": ToJson::to_json(SCHEMA_V1),
    "algorithm": ToJson::to_json(model.algorithm.to_string()),
    "scaling": ToJson::to_json(model.scaling.to_string()),
    "n_samples": ToJson::to_json(model.n_samples),
    "n_features": ToJson::to_json(model.n_features),
    "n_classes": ToJson::to_json(model.n_classes),
    "n_components": ToJson::to_json(model.n_components),
    "class_labels": ToJson::to_json(model.class_labels),
    "vip_scores": ToJson::to_json(model.pls.vip_scores),
    "prediction": ToJson::to_json(pred),
    "evaluation": ToJson::to_json(eval_res),
  }
  out.stringify()
}

///|
/// Fit PLS (`SIMPLS` or `NIPALS`) on CSV data, compute VIP scores, snapshot, and independent audit certificate.
#export_name("pls_run_json")
pub fn pls_run_json(
  csv : String,
  algorithm : String,
  n_components : Int32,
  scaling : String,
  n_targets : Int32,
) -> String {
  let algo = match parse_pls_algo(algorithm) {
    Ok(a) => a
    Err(e) => return error_envelope(e).stringify()
  }
  let sc = match parse_scaling(scaling) {
    Ok(s) => s
    Err(e) => return error_envelope(e).stringify()
  }
  let tbl = match
    @pls.parse_dataset_csv(csv, n_targets=opt_n_targets(n_targets)) {
    Ok(t) => t
    Err(e) => return error_envelope(e).stringify()
  }
  let y = match tbl.y {
    Some(ym) => ym
    None =>
      return error_envelope(
        @pls.InvalidDimension(
          "PLS requires at least one target (Y) column (use # TARGETS: k, # Y_COLS:, y_* header, or --targets)",
        ),
      ).stringify()
  }
  let cfg = @pls.PlsConfig::default(n_components, algorithm=algo, scaling=sc)
  let model = match @pls.fit_pls(tbl.x, y, cfg) {
    Ok(m) => m
    Err(e) => return error_envelope(e).stringify()
  }
  let cert = match @pls.audit_pls(tbl.x, y, model) {
    Ok(c) => c
    Err(e) => return error_envelope(e).stringify()
  }
  let snap = @pls.snapshot_from_pls(model, tbl.x_names)
  let out : Json = {
    "ok": ToJson::to_json(true),
    "schema": ToJson::to_json(SCHEMA_V1),
    "algorithm": ToJson::to_json(model.algorithm.to_string()),
    "scaling": ToJson::to_json(sc.to_string()),
    "n_samples": ToJson::to_json(model.n_samples),
    "n_features": ToJson::to_json(model.n_features),
    "n_targets": ToJson::to_json(model.n_targets),
    "n_components": ToJson::to_json(model.n_components),
    "x_names": ToJson::to_json(tbl.x_names),
    "y_names": ToJson::to_json(tbl.y_names),
    "r2_x": ToJson::to_json(model.r2_x),
    "r2_y": ToJson::to_json(model.r2_y),
    "r2_y_per_target": ToJson::to_json(model.r2_y_per_target),
    "rmsec": ToJson::to_json(model.rmsec),
    "rmsec_per_target": ToJson::to_json(model.rmsec_per_target),
    "coef": ToJson::to_json(model.coef),
    "intercept": ToJson::to_json(model.intercept),
    "vip_scores": ToJson::to_json(model.vip_scores),
    "audit": ToJson::to_json(cert),
    "snapshot": ToJson::to_json(snap),
  }
  out.stringify()
}

///|
/// Run deterministic K-fold or Leave-One-Out cross-validation for PLS component selection.
#export_name("pls_cv_json")
pub fn pls_cv_json(
  csv : String,
  algorithm : String,
  max_components : Int32,
  scaling : String,
  n_targets : Int32,
  folds : Int32,
  seed : Int32,
  leave_one_out : Bool,
) -> String {
  let algo = match parse_pls_algo(algorithm) {
    Ok(a) => a
    Err(e) => return error_envelope(e).stringify()
  }
  let sc = match parse_scaling(scaling) {
    Ok(s) => s
    Err(e) => return error_envelope(e).stringify()
  }
  let tbl = match
    @pls.parse_dataset_csv(csv, n_targets=opt_n_targets(n_targets)) {
    Ok(t) => t
    Err(e) => return error_envelope(e).stringify()
  }
  let y = match tbl.y {
    Some(ym) => ym
    None =>
      return error_envelope(
        @pls.InvalidDimension("CV requires at least one target (Y) column"),
      ).stringify()
  }
  let strat : @pls.CvStrategy = if leave_one_out {
    @pls.LeaveOneOut
  } else if seed >= 0 {
    @pls.KFold(folds, Some(seed.to_uint64()))
  } else {
    @pls.KFold(folds, None)
  }
  let cv = match
    @pls.cross_validate_pls(
      tbl.x,
      y,
      max_components,
      algorithm=algo,
      scaling=sc,
      strategy=strat,
    ) {
    Ok(r) => r
    Err(e) => return error_envelope(e).stringify()
  }
  let out : Json = {
    "ok": ToJson::to_json(true),
    "schema": ToJson::to_json(SCHEMA_V1),
    "cv": ToJson::to_json(cv),
  }
  out.stringify()
}

///|
/// Fit FastICA (`Parallel` or `Deflation`, `LogCosh`/`Exp`/`Cube`) on CSV observations with audit certificate.
#export_name("fastica_run_json")
pub fn fastica_run_json(
  csv : String,
  algorithm : String,
  contrast : String,
  alpha : Double,
  n_components : Int32,
  max_iter : Int32,
  tol : Double,
  seed : Int32,
) -> String {
  let algo = match parse_ica_algo(algorithm) {
    Ok(a) => a
    Err(e) => return error_envelope(e).stringify()
  }
  let con = match parse_ica_contrast(contrast, alpha) {
    Ok(c) => c
    Err(e) => return error_envelope(e).stringify()
  }
  let tbl = match @pls.parse_dataset_csv(csv, n_targets=Some(0)) {
    Ok(t) => t
    Err(e) => return error_envelope(e).stringify()
  }
  let c_eff = if n_components > 0 { n_components } else { tbl.x.cols }
  let cfg : @pls.FastIcaConfig = {
    n_components: c_eff,
    algorithm: algo,
    contrast: con,
    max_iter,
    tol,
    seed: if seed >= 0 {
      seed.to_uint64()
    } else {
      42UL
    },
  }
  let ica = match @pls.fit_fastica(tbl.x, cfg) {
    Ok(m) => m
    Err(e) => return error_envelope(e).stringify()
  }
  let cert = match @pls.audit_fastica(tbl.x, ica) {
    Ok(c) => c
    Err(e) => return error_envelope(e).stringify()
  }
  let out : Json = {
    "ok": ToJson::to_json(true),
    "schema": ToJson::to_json(SCHEMA_V1),
    "algorithm": ToJson::to_json(ica.algorithm.to_string()),
    "contrast": ToJson::to_json(ica.contrast.to_string()),
    "n_samples": ToJson::to_json(ica.n_samples),
    "n_features": ToJson::to_json(ica.n_features),
    "n_components": ToJson::to_json(ica.n_components),
    "n_iter": ToJson::to_json(ica.n_iter),
    "converged": ToJson::to_json(ica.converged),
    "w_orth": ToJson::to_json(ica.w_orth),
    "unmixing": ToJson::to_json(ica.unmixing),
    "mixing": ToJson::to_json(ica.mixing),
    "audit": ToJson::to_json(cert),
  }
  out.stringify()
}

///|
/// Fit PCA-MSP on training CSV and optionally monitor a separate CSV batch with Hotelling `T^2`,
/// Jackson-Mudholkar SPE/`Q`-Residual, Westerhuis variable fault contributions, and audit certificate.
#export_name("pca_msp_run_json")
pub fn pca_msp_run_json(
  train_csv : String,
  monitor_csv : String,
  n_components : Int32,
  scaling : String,
  alpha_warn : Double,
  alpha_alarm : Double,
  use_phase2 : Bool,
) -> String {
  let sc = match parse_scaling(scaling) {
    Ok(s) => s
    Err(e) => return error_envelope(e).stringify()
  }
  let tr_tbl = match @pls.parse_dataset_csv(train_csv, n_targets=Some(0)) {
    Ok(t) => t
    Err(e) => return error_envelope(e).stringify()
  }
  let pca = match
    @pls.fit_pca_msp(
      tr_tbl.x,
      n_components,
      scaling=sc,
      alpha_warn~,
      alpha_alarm~,
    ) {
    Ok(m) => m
    Err(e) => return error_envelope(e).stringify()
  }
  let cert = match @pls.audit_pca_msp(tr_tbl.x, pca) {
    Ok(c) => c
    Err(e) => return error_envelope(e).stringify()
  }
  let (mon_x, is_new) = if monitor_csv.trim().length() > 0 {
    match @pls.parse_dataset_csv(monitor_csv, n_targets=Some(0)) {
      Ok(mt) => (mt.x, true)
      Err(e) => return error_envelope(e).stringify()
    }
  } else {
    (tr_tbl.x, false)
  }
  let mon = match pca.monitor(mon_x, use_phase2_limits=is_new && use_phase2) {
    Ok(r) => r
    Err(e) => return error_envelope(e).stringify()
  }
  let out : Json = {
    "ok": ToJson::to_json(true),
    "schema": ToJson::to_json(SCHEMA_V1),
    "n_train": ToJson::to_json(pca.n_samples),
    "n_features": ToJson::to_json(pca.n_features),
    "n_components": ToJson::to_json(pca.n_components),
    "sensor_names": ToJson::to_json(tr_tbl.x_names),
    "eigenvalues": ToJson::to_json(pca.eigenvalues),
    "explained_variance_ratio": ToJson::to_json(pca.explained_variance_ratio),
    "cumulative_explained_variance": ToJson::to_json(
      pca.cumulative_explained_variance,
    ),
    "t2_ucl_95": ToJson::to_json(mon.t2_ucl_95),
    "t2_ucl_99": ToJson::to_json(mon.t2_ucl_99),
    "spe_ucl_95": ToJson::to_json(mon.spe_ucl_95),
    "spe_ucl_99": ToJson::to_json(mon.spe_ucl_99),
    "monitor": ToJson::to_json(mon),
    "audit": ToJson::to_json(cert),
  }
  out.stringify()
}

///|
/// Unified audit gate across `pls-simpls`, `pls-nipals`, `fastica`, and `pca-msp`.
/// Returns `"certified": true|false` so the CLI can exit deterministically with `0` or `3`.
#export_name("audit_run_json")
pub fn audit_run_json(
  mode : String,
  csv : String,
  n_components : Int32,
  scaling : String,
  n_targets : Int32,
  min_q2 : Double,
  max_rmsep : Double,
  contrast : String,
  seed : Int32,
) -> String {
  match mode.trim().to_lower() {
    "" | "pls" | "pls-simpls" | "simpls" | "pls-nipals" | "nipals" => {
      let algo : @pls.PlsAlgorithm = if mode
        .trim()
        .to_lower()
        .contains("nipals") {
        @pls.Nipals
      } else {
        @pls.Simpls
      }
      let sc = match parse_scaling(scaling) {
        Ok(s) => s
        Err(e) => return error_envelope(e).stringify()
      }
      let tbl = match
        @pls.parse_dataset_csv(csv, n_targets=opt_n_targets(n_targets)) {
        Ok(t) => t
        Err(e) => return error_envelope(e).stringify()
      }
      let y = match tbl.y {
        Some(ym) => ym
        None =>
          return error_envelope(
            @pls.InvalidDimension("PLS audit requires target (Y) columns"),
          ).stringify()
      }
      let cfg = @pls.PlsConfig::default(
        n_components,
        algorithm=algo,
        scaling=sc,
      )
      let model = match @pls.fit_pls(tbl.x, y, cfg) {
        Ok(m) => m
        Err(e) => return error_envelope(e).stringify()
      }
      let cv_opt : @pls.PlsCvResult? = if tbl.x.rows >= 6 &&
        n_components <= tbl.x.rows - tbl.x.rows / 5 - 2 {
        match
          @pls.cross_validate_pls(
            tbl.x,
            y,
            n_components,
            algorithm=algo,
            scaling=sc,
            strategy=@pls.KFold(5, None),
          ) {
          Ok(cv) => Some(cv)
          Err(e) => return error_envelope(e).stringify()
        }
      } else {
        None
      }
      let cert = match
        @pls.audit_pls(
          tbl.x,
          y,
          model,
          cv_opt~,
          min_q2=opt_q2_threshold(min_q2),
          max_rmsep=opt_pos_threshold(max_rmsep),
        ) {
        Ok(c) => c
        Err(e) => return error_envelope(e).stringify()
      }
      let out : Json = {
        "ok": ToJson::to_json(true),
        "schema": ToJson::to_json(SCHEMA_V1),
        "mode": ToJson::to_json(algo.to_string()),
        "certified": ToJson::to_json(cert.certified),
        "audit": ToJson::to_json(cert),
      }
      out.stringify()
    }
    "fastica" | "ica" => {
      let con = match parse_ica_contrast(contrast, 1.0) {
        Ok(c) => c
        Err(e) => return error_envelope(e).stringify()
      }
      let tbl = match @pls.parse_dataset_csv(csv, n_targets=Some(0)) {
        Ok(t) => t
        Err(e) => return error_envelope(e).stringify()
      }
      let c_eff = if n_components > 0 { n_components } else { tbl.x.cols }
      let cfg = @pls.FastIcaConfig::default(
        c_eff,
        algorithm=@pls.Parallel,
        contrast=con,
        seed=if seed >= 0 { seed.to_uint64() } else { 42UL },
      )
      let ica = match @pls.fit_fastica(tbl.x, cfg) {
        Ok(m) => m
        Err(e) => return error_envelope(e).stringify()
      }
      let cert = match @pls.audit_fastica(tbl.x, ica) {
        Ok(c) => c
        Err(e) => return error_envelope(e).stringify()
      }
      let out : Json = {
        "ok": ToJson::to_json(true),
        "schema": ToJson::to_json(SCHEMA_V1),
        "mode": ToJson::to_json("FastICA"),
        "certified": ToJson::to_json(cert.certified),
        "audit": ToJson::to_json(cert),
      }
      out.stringify()
    }
    "pca-msp" | "pca" => {
      let sc = match parse_scaling(scaling) {
        Ok(s) => s
        Err(e) => return error_envelope(e).stringify()
      }
      let tbl = match @pls.parse_dataset_csv(csv, n_targets=Some(0)) {
        Ok(t) => t
        Err(e) => return error_envelope(e).stringify()
      }
      let pca = match @pls.fit_pca_msp(tbl.x, n_components, scaling=sc) {
        Ok(m) => m
        Err(e) => return error_envelope(e).stringify()
      }
      let cert = match @pls.audit_pca_msp(tbl.x, pca) {
        Ok(c) => c
        Err(e) => return error_envelope(e).stringify()
      }
      let out : Json = {
        "ok": ToJson::to_json(true),
        "schema": ToJson::to_json(SCHEMA_V1),
        "mode": ToJson::to_json("PCA-MSP"),
        "certified": ToJson::to_json(cert.certified),
        "audit": ToJson::to_json(cert),
      }
      out.stringify()
    }
    "cca" => {
      let sc = match parse_scaling(scaling) {
        Ok(s) => s
        Err(e) => return error_envelope(e).stringify()
      }
      let tbl = match
        @pls.parse_dataset_csv(csv, n_targets=opt_n_targets(n_targets)) {
        Ok(t) => t
        Err(e) => return error_envelope(e).stringify()
      }
      let y = match tbl.y {
        Some(ym) => ym
        None =>
          return error_envelope(
            @pls.InvalidDimension("CCA audit requires target (Y) columns"),
          ).stringify()
      }
      let model = match @pls.fit_cca(tbl.x, y, n_components, scaling=sc) {
        Ok(m) => m
        Err(e) => return error_envelope(e).stringify()
      }
      let cert = match @pls.audit_cca(tbl.x, y, model) {
        Ok(c) => c
        Err(e) => return error_envelope(e).stringify()
      }
      let out : Json = {
        "ok": ToJson::to_json(true),
        "schema": ToJson::to_json(SCHEMA_V1),
        "mode": ToJson::to_json("CCA"),
        "certified": ToJson::to_json(cert.certified),
        "audit": ToJson::to_json(cert),
      }
      out.stringify()
    }
    "opls" => {
      let sc = match parse_scaling(scaling) {
        Ok(s) => s
        Err(e) => return error_envelope(e).stringify()
      }
      let tbl = match
        @pls.parse_dataset_csv(csv, n_targets=opt_n_targets(n_targets)) {
        Ok(t) => t
        Err(e) => return error_envelope(e).stringify()
      }
      let y = match tbl.y {
        Some(ym) => ym
        None =>
          return error_envelope(
            @pls.InvalidDimension(
              "OPLS audit requires single target (Y) column",
            ),
          ).stringify()
      }
      let model = match @pls.fit_opls(tbl.x, y, n_components, scaling=sc) {
        Ok(m) => m
        Err(e) => return error_envelope(e).stringify()
      }
      let cert = match @pls.audit_opls(tbl.x, y, model) {
        Ok(c) => c
        Err(e) => return error_envelope(e).stringify()
      }
      let out : Json = {
        "ok": ToJson::to_json(true),
        "schema": ToJson::to_json(SCHEMA_V1),
        "mode": ToJson::to_json("OPLS"),
        "certified": ToJson::to_json(cert.certified),
        "audit": ToJson::to_json(cert),
      }
      out.stringify()
    }
    _ =>
      error_envelope(
        @pls.InvalidParameters(
          "Unknown audit mode '" +
          mode +
          "'; expected pls-simpls, pls-nipals, fastica, pca-msp, cca, or opls",
        ),
      ).stringify()
  }
}

///|
fn parse_snapshot_obj(
  obj : Map[String, Json],
) -> Result[@pls.PlsCalibrationSnapshot, @pls.PlsError] {
  // Accept either a raw snapshot object or a CLI envelope containing `"snapshot": { ... }`
  let src = match obj.get("snapshot") {
    Some(Object(inner)) => inner
    _ => obj
  }
  let algo = match src.get("algorithm") {
    Some(String(s)) => s
    _ =>
      return Err(@pls.InvalidParameters("Snapshot missing string 'algorithm'"))
  }
  let n_comp = match src.get("n_components") {
    Some(Number(v, ..)) => v.to_int()
    _ =>
      return Err(
        @pls.InvalidParameters("Snapshot missing number 'n_components'"),
      )
  }
  let r2_x = match src.get("r2_x") {
    Some(Number(v, ..)) => v
    _ => return Err(@pls.InvalidParameters("Snapshot missing number 'r2_x'"))
  }
  let r2_y = match src.get("r2_y") {
    Some(Number(v, ..)) => v
    _ => return Err(@pls.InvalidParameters("Snapshot missing number 'r2_y'"))
  }
  let rmsec = match src.get("rmsec") {
    Some(Number(v, ..)) => v
    _ => return Err(@pls.InvalidParameters("Snapshot missing number 'rmsec'"))
  }
  let cv_q2 = match src.get("cv_q2") {
    Some(Number(v, ..)) => v
    _ => r2_y
  }
  let cv_rmsep = match src.get("cv_rmsep") {
    Some(Number(v, ..)) => v
    _ => rmsec
  }
  let feature_names : Array[String] = []
  match src.get("feature_names") {
    Some(Array(arr)) =>
      for item in arr {
        match item {
          String(s) => feature_names.push(s)
          _ =>
            return Err(
              @pls.InvalidParameters(
                "Snapshot 'feature_names' must contain strings",
              ),
            )
        }
      }
    None => ()
    Some(_) =>
      return Err(
        @pls.InvalidParameters(
          "Snapshot 'feature_names' must be a JSON array of strings",
        ),
      )
  }
  let vip_scores : Array[Double] = []
  match src.get("vip_scores") {
    Some(Array(arr)) =>
      for item in arr {
        match item {
          Number(v, ..) => vip_scores.push(v)
          _ =>
            return Err(
              @pls.InvalidParameters(
                "Snapshot 'vip_scores' must contain numbers",
              ),
            )
        }
      }
    _ =>
      return Err(@pls.InvalidParameters("Snapshot missing array 'vip_scores'"))
  }
  if vip_scores.length() == 0 {
    return Err(@pls.InvalidParameters("Snapshot 'vip_scores' cannot be empty"))
  }
  Ok({
    algorithm: algo,
    n_components: n_comp,
    r2_x,
    r2_y,
    rmsec,
    cv_q2,
    cv_rmsep,
    feature_names,
    vip_scores,
  })
}

///|
/// Compare two serialized JSON PLS calibration snapshots (`baseline` vs `candidate`).
#export_name("diff_snapshots_json")
pub fn diff_snapshots_json(
  baseline_json : String,
  candidate_json : String,
  tol_metric : Double,
  tol_vip : Double,
  top_k : Int32,
  max_rank_changes : Int32,
) -> String {
  let j1 = Ok(@json.parse(baseline_json)) catch {
    _ => Err(@pls.InvalidParameters("Invalid JSON in baseline snapshot"))
  }
  let j2 = Ok(@json.parse(candidate_json)) catch {
    _ => Err(@pls.InvalidParameters("Invalid JSON in candidate snapshot"))
  }
  let (o1, o2) = match (j1, j2) {
    (Ok(Object(m1)), Ok(Object(m2))) => (m1, m2)
    (Err(e), _) | (_, Err(e)) => return error_envelope(e).stringify()
    _ =>
      return error_envelope(
        @pls.InvalidParameters("Both snapshots must be JSON objects"),
      ).stringify()
  }
  let s1 = match parse_snapshot_obj(o1) {
    Ok(s) => s
    Err(e) => return error_envelope(e).stringify()
  }
  let s2 = match parse_snapshot_obj(o2) {
    Ok(s) => s
    Err(e) => return error_envelope(e).stringify()
  }
  let rep = match
    @pls.diff_pls_snapshots(
      s1,
      s2,
      tol_metric~,
      tol_vip~,
      top_k~,
      max_rank_changes~,
    ) {
    Ok(r) => r
    Err(e) => return error_envelope(e).stringify()
  }
  let out : Json = {
    "ok": ToJson::to_json(true),
    "schema": ToJson::to_json(SCHEMA_V1),
    "passed": ToJson::to_json(rep.passed),
    "diff": ToJson::to_json(rep),
  }
  out.stringify()
}

///|
/// Render offline SVG visualization (`pls`, `pca`, or `fastica`).
/// Returns raw `<svg ...>` on success, or a JSON error envelope (`{"ok":false,...}`) on failure.
#export_name("render_svg_text")
pub fn render_svg_text(
  mode : String,
  csv : String,
  monitor_csv : String,
  n_components : Int32,
  scaling : String,
  n_targets : Int32,
  title : String,
) -> String {
  match mode.trim().to_lower() {
    "" | "pls" => {
      let sc = match parse_scaling(scaling) {
        Ok(s) => s
        Err(e) => return error_envelope(e).stringify()
      }
      let tbl = match
        @pls.parse_dataset_csv(csv, n_targets=opt_n_targets(n_targets)) {
        Ok(t) => t
        Err(e) => return error_envelope(e).stringify()
      }
      let y = match tbl.y {
        Some(ym) => ym
        None =>
          return error_envelope(
            @pls.InvalidDimension("PLS SVG requires target (Y) columns"),
          ).stringify()
      }
      let model = match
        @pls.fit_pls_simpls(tbl.x, y, n_components, scaling=sc) {
        Ok(m) => m
        Err(e) => return error_envelope(e).stringify()
      }
      let pred = match model.predict(tbl.x) {
        Ok(p) => p
        Err(e) => return error_envelope(e).stringify()
      }
      let t_name = if tbl.y_names.length() > 0 { tbl.y_names[0] } else { "y_0" }
      let eff_title = if title.trim().length() > 0 {
        title
      } else {
        "MoonBit PLS Calibration & VIP Feature Importance"
      }
      match
        @pls.render_pls_svg(
          model,
          y,
          pred,
          tbl.x_names,
          target_name=t_name,
          title=eff_title,
        ) {
        Ok(svg) => svg
        Err(e) => error_envelope(e).stringify()
      }
    }
    "pca" | "pca-msp" => {
      let sc = match parse_scaling(scaling) {
        Ok(s) => s
        Err(e) => return error_envelope(e).stringify()
      }
      let tr_tbl = match @pls.parse_dataset_csv(csv, n_targets=Some(0)) {
        Ok(t) => t
        Err(e) => return error_envelope(e).stringify()
      }
      let pca = match @pls.fit_pca_msp(tr_tbl.x, n_components, scaling=sc) {
        Ok(m) => m
        Err(e) => return error_envelope(e).stringify()
      }
      let (mon_x, is_new) = if monitor_csv.trim().length() > 0 {
        match @pls.parse_dataset_csv(monitor_csv, n_targets=Some(0)) {
          Ok(mt) => (mt.x, true)
          Err(e) => return error_envelope(e).stringify()
        }
      } else {
        (tr_tbl.x, false)
      }
      let mon = match pca.monitor(mon_x, use_phase2_limits=is_new) {
        Ok(r) => r
        Err(e) => return error_envelope(e).stringify()
      }
      let eff_title = if title.trim().length() > 0 {
        title
      } else {
        "PCA Multivariate Statistical Process Control (Hotelling T^2 & SPE/Q)"
      }
      match @pls.render_pca_msp_svg(pca, mon, tr_tbl.x_names, title=eff_title) {
        Ok(svg) => svg
        Err(e) => error_envelope(e).stringify()
      }
    }
    "fastica" | "ica" => {
      let tbl = match @pls.parse_dataset_csv(csv, n_targets=Some(0)) {
        Ok(t) => t
        Err(e) => return error_envelope(e).stringify()
      }
      let c_eff = if n_components > 0 { n_components } else { tbl.x.cols }
      let ica = match
        @pls.fit_fastica(tbl.x, @pls.FastIcaConfig::default(c_eff)) {
        Ok(m) => m
        Err(e) => return error_envelope(e).stringify()
      }
      let eff_title = if title.trim().length() > 0 {
        title
      } else {
        "FastICA Blind Source Separation: Mixed Channels vs. Recovered Sources"
      }
      match @pls.render_fastica_svg(tbl.x, ica, title=eff_title) {
        Ok(svg) => svg
        Err(e) => error_envelope(e).stringify()
      }
    }
    "opls" | "splot" => {
      let sc = match parse_scaling(scaling) {
        Ok(s) => s
        Err(e) => return error_envelope(e).stringify()
      }
      let tbl = match
        @pls.parse_dataset_csv(csv, n_targets=opt_n_targets(n_targets)) {
        Ok(t) => t
        Err(e) => return error_envelope(e).stringify()
      }
      let y = match tbl.y {
        Some(ym) => ym
        None =>
          return error_envelope(
            @pls.InvalidDimension(
              "OPLS S-Plot SVG requires a target (Y) column",
            ),
          ).stringify()
      }
      let model = match @pls.fit_opls(tbl.x, y, n_components, scaling=sc) {
        Ok(m) => m
        Err(e) => return error_envelope(e).stringify()
      }
      let eff_title = if title.trim().length() > 0 {
        title
      } else {
        "OPLS S-Plot: Predictive Covariance p(cov) vs. Correlation p(corr)"
      }
      match @pls.render_opls_splot_svg(model, tbl.x_names, title=eff_title) {
        Ok(svg) => svg
        Err(e) => error_envelope(e).stringify()
      }
    }
    _ =>
      error_envelope(
        @pls.InvalidParameters(
          "Unknown SVG mode '" + mode + "'; expected pls, pca, fastica, or opls",
        ),
      ).stringify()
  }
}

///|
/// Render complete offline single-file HTML5 chemometrics audit report.
#export_name("render_html_report_text")
pub fn render_html_report_text(title : String) -> String {
  let nir = @pls.nir_wide_calibration_dataset()
  let reactor = @pls.reactor_msp_dataset()
  let ica_b = @pls.cocktail_party_ica_dataset()
  let y = match nir.y {
    Some(ym) => ym
    None =>
      return error_envelope(@pls.InvalidDimension("Missing NIR target matrix")).stringify()
  }
  let eff_title = if title.trim().length() > 0 {
    title
  } else {
    "MoonBit PLS Chemometrics & Process Monitoring Audit Report"
  }
  match
    (
      @pls.fit_pls_simpls(nir.x, y, 4, scaling=@pls.AutoScale),
      @pls.cross_validate_pls(
        nir.x,
        y,
        6,
        algorithm=@pls.Simpls,
        scaling=@pls.AutoScale,
        strategy=@pls.KFold(5, Some(2026UL)),
      ),
      @pls.fit_pca_msp(reactor.train.x, 3, scaling=@pls.AutoScale),
      @pls.fit_fastica(
        ica_b.mixed.x,
        @pls.FastIcaConfig::default(
          3,
          algorithm=@pls.Parallel,
          contrast=@pls.LogCosh(1.0),
        ),
      ),
    ) {
    (Ok(pls), Ok(cv), Ok(pca), Ok(ica)) =>
      match
        (
          pls.predict(nir.x),
          @pls.audit_pls(nir.x, y, pls, cv_opt=Some(cv)),
          pca.monitor(reactor.monitor.x, use_phase2_limits=true),
          @pls.audit_pca_msp(reactor.train.x, pca),
          @pls.audit_fastica(ica_b.mixed.x, ica),
        ) {
        (Ok(pred), Ok(pls_cert), Ok(mon), Ok(pca_cert), Ok(ica_cert)) =>
          match
            @pls.render_chemometrics_html_report(
              pls,
              y,
              pred,
              nir.x_names,
              cv,
              pls_cert,
              pca,
              mon,
              reactor.train.x_names,
              pca_cert,
              ica_b.mixed.x,
              ica,
              ica_cert,
              title=eff_title,
            ) {
            Ok(html) => html
            Err(e) => error_envelope(e).stringify()
          }
        (Err(e), _, _, _, _)
        | (_, Err(e), _, _, _)
        | (_, _, Err(e), _, _)
        | (_, _, _, Err(e), _)
        | (_, _, _, _, Err(e)) => error_envelope(e).stringify()
      }
    (Err(e), _, _, _)
    | (_, Err(e), _, _)
    | (_, _, Err(e), _)
    | (_, _, _, Err(e)) => error_envelope(e).stringify()
  }
}

///|
/// Fit Canonical Correlation Analysis (`CCA`) with optional ridge regularization and audit certificate.
#export_name("cca_run_json")
pub fn cca_run_json(
  csv : String,
  n_components : Int32,
  scaling : String,
  n_targets : Int32,
  reg_x : Double,
  reg_y : Double,
) -> String {
  let sc = match parse_scaling(scaling) {
    Ok(s) => s
    Err(e) => return error_envelope(e).stringify()
  }
  let tbl = match
    @pls.parse_dataset_csv(csv, n_targets=opt_n_targets(n_targets)) {
    Ok(t) => t
    Err(e) => return error_envelope(e).stringify()
  }
  let y = match tbl.y {
    Some(ym) => ym
    None =>
      return error_envelope(
        @pls.InvalidDimension("CCA requires target (Y) columns"),
      ).stringify()
  }
  let model = match
    @pls.fit_cca(tbl.x, y, n_components, scaling=sc, reg_x~, reg_y~) {
    Ok(m) => m
    Err(e) => return error_envelope(e).stringify()
  }
  let cert = match @pls.audit_cca(tbl.x, y, model) {
    Ok(c) => c
    Err(e) => return error_envelope(e).stringify()
  }
  let out : Json = {
    "ok": ToJson::to_json(true),
    "schema": ToJson::to_json(SCHEMA_V1),
    "n_samples": ToJson::to_json(model.n_samples),
    "n_features": ToJson::to_json(model.n_features),
    "n_targets": ToJson::to_json(model.n_targets),
    "n_components": ToJson::to_json(model.n_components),
    "canonical_correlations": ToJson::to_json(model.canonical_correlations),
    "wilks_lambda": ToJson::to_json(model.wilks_lambda),
    "bartlett_chi2": ToJson::to_json(model.bartlett_chi2),
    "bartlett_df": ToJson::to_json(model.bartlett_df),
    "audit": ToJson::to_json(cert),
  }
  out.stringify()
}

///|
/// Fit `PLSSVD` cross-covariance SVD on CSV data.
#export_name("pls_svd_run_json")
pub fn pls_svd_run_json(
  csv : String,
  n_components : Int32,
  scaling : String,
  n_targets : Int32,
) -> String {
  let sc = match parse_scaling(scaling) {
    Ok(s) => s
    Err(e) => return error_envelope(e).stringify()
  }
  let tbl = match
    @pls.parse_dataset_csv(csv, n_targets=opt_n_targets(n_targets)) {
    Ok(t) => t
    Err(e) => return error_envelope(e).stringify()
  }
  let y = match tbl.y {
    Some(ym) => ym
    None =>
      return error_envelope(
        @pls.InvalidDimension("PLSSVD requires target (Y) columns"),
      ).stringify()
  }
  let model = match @pls.fit_pls_svd(tbl.x, y, n_components, scaling=sc) {
    Ok(m) => m
    Err(e) => return error_envelope(e).stringify()
  }
  let out : Json = {
    "ok": ToJson::to_json(true),
    "schema": ToJson::to_json(SCHEMA_V1),
    "n_samples": ToJson::to_json(model.n_samples),
    "n_features": ToJson::to_json(model.n_features),
    "n_targets": ToJson::to_json(model.n_targets),
    "n_components": ToJson::to_json(model.n_components),
    "singular_values": ToJson::to_json(model.singular_values),
    "explained_covariance_ratio": ToJson::to_json(
      model.explained_covariance_ratio,
    ),
  }
  out.stringify()
}

///|
/// Fit Trygg & Wold `OPLS` (Orthogonal PLS) with S-Plot coordinates and independent audit certificate.
#export_name("opls_run_json")
pub fn opls_run_json(
  csv : String,
  n_ortho : Int32,
  scaling : String,
  n_targets : Int32,
) -> String {
  let sc = match parse_scaling(scaling) {
    Ok(s) => s
    Err(e) => return error_envelope(e).stringify()
  }
  let tbl = match
    @pls.parse_dataset_csv(csv, n_targets=opt_n_targets(n_targets)) {
    Ok(t) => t
    Err(e) => return error_envelope(e).stringify()
  }
  let y = match tbl.y {
    Some(ym) => ym
    None =>
      return error_envelope(
        @pls.InvalidDimension("OPLS requires a single target (Y) column"),
      ).stringify()
  }
  let model = match @pls.fit_opls(tbl.x, y, n_ortho, scaling=sc) {
    Ok(m) => m
    Err(e) => return error_envelope(e).stringify()
  }
  let cert = match @pls.audit_opls(tbl.x, y, model) {
    Ok(c) => c
    Err(e) => return error_envelope(e).stringify()
  }
  let out : Json = {
    "ok": ToJson::to_json(true),
    "schema": ToJson::to_json(SCHEMA_V1),
    "n_samples": ToJson::to_json(model.n_samples),
    "n_features": ToJson::to_json(model.n_features),
    "n_ortho": ToJson::to_json(model.n_ortho),
    "r2_x_predictive": ToJson::to_json(model.r2_x_predictive),
    "r2_x_orthogonal": ToJson::to_json(model.r2_x_orthogonal),
    "r2_x_total": ToJson::to_json(model.r2_x_total),
    "r2_y": ToJson::to_json(model.r2_y),
    "rmsec": ToJson::to_json(model.rmsec),
    "x_names": ToJson::to_json(tbl.x_names),
    "s_plot_cov": ToJson::to_json(model.s_plot_cov),
    "s_plot_corr": ToJson::to_json(model.s_plot_corr),
    "audit": ToJson::to_json(cert),
  }
  out.stringify()
}

///|
/// Run ASTM E1655 PLS leverage, score-space Hotelling `T^2`, `X`-SPE, and studentized residual diagnostics.
#export_name("pls_diag_run_json")
pub fn pls_diag_run_json(
  train_csv : String,
  eval_csv : String,
  algorithm : String,
  n_components : Int32,
  scaling : String,
  n_targets : Int32,
) -> String {
  let algo = match parse_pls_algo(algorithm) {
    Ok(a) => a
    Err(e) => return error_envelope(e).stringify()
  }
  let sc = match parse_scaling(scaling) {
    Ok(s) => s
    Err(e) => return error_envelope(e).stringify()
  }
  let tr_tbl = match
    @pls.parse_dataset_csv(train_csv, n_targets=opt_n_targets(n_targets)) {
    Ok(t) => t
    Err(e) => return error_envelope(e).stringify()
  }
  let tr_y = match tr_tbl.y {
    Some(ym) => ym
    None =>
      return error_envelope(
        @pls.InvalidDimension("pls-diag requires target (Y) columns"),
      ).stringify()
  }
  let cfg = @pls.PlsConfig::default(n_components, algorithm=algo, scaling=sc)
  let model = match @pls.fit_pls(tr_tbl.x, tr_y, cfg) {
    Ok(m) => m
    Err(e) => return error_envelope(e).stringify()
  }
  let (ev_x, ev_y_opt) = if eval_csv.trim().length() > 0 {
    match @pls.parse_dataset_csv(eval_csv, n_targets=opt_n_targets(n_targets)) {
      Ok(et) => (et.x, et.y)
      Err(e) => return error_envelope(e).stringify()
    }
  } else {
    (tr_tbl.x, Some(tr_y))
  }
  let diag = match
    @pls.diagnose_pls_samples(model, tr_tbl.x, ev_x, y_new_opt=ev_y_opt) {
    Ok(d) => d
    Err(e) => return error_envelope(e).stringify()
  }
  let out : Json = {
    "ok": ToJson::to_json(true),
    "schema": ToJson::to_json(SCHEMA_V1),
    "diagnostics": ToJson::to_json(diag),
  }
  out.stringify()
}

///|
/// Run Eriksson et al. (2006) deterministic `Y`-scrambling permutation validation for PLS.
#export_name("perm_test_run_json")
pub fn perm_test_run_json(
  csv : String,
  algorithm : String,
  n_components : Int32,
  scaling : String,
  n_targets : Int32,
  n_permutations : Int32,
  cv_folds : Int32,
  seed : Int32,
) -> String {
  let algo = match parse_pls_algo(algorithm) {
    Ok(a) => a
    Err(e) => return error_envelope(e).stringify()
  }
  let sc = match parse_scaling(scaling) {
    Ok(s) => s
    Err(e) => return error_envelope(e).stringify()
  }
  let tbl = match
    @pls.parse_dataset_csv(csv, n_targets=opt_n_targets(n_targets)) {
    Ok(t) => t
    Err(e) => return error_envelope(e).stringify()
  }
  let y = match tbl.y {
    Some(ym) => ym
    None =>
      return error_envelope(
        @pls.InvalidDimension("perm-test requires target (Y) columns"),
      ).stringify()
  }
  let seed_u = if seed >= 0 { seed.to_uint64() } else { 2026UL }
  let res = match
    @pls.permutation_test_pls(
      tbl.x,
      y,
      n_components,
      n_permutations~,
      algorithm=algo,
      scaling=sc,
      cv_folds~,
      seed=seed_u,
    ) {
    Ok(r) => r
    Err(e) => return error_envelope(e).stringify()
  }
  let out : Json = {
    "ok": ToJson::to_json(true),
    "schema": ToJson::to_json(SCHEMA_V1),
    "validated_non_overfit": ToJson::to_json(res.validated_non_overfit),
    "permutation": ToJson::to_json(res),
  }
  out.stringify()
}
