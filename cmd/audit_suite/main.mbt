///|
fn emit_json(obj : Json) -> Unit {
  println(obj.stringify())
}

///|
fn emit_err(scenario : String, err : @pls.PlsError) -> Unit {
  let obj : Json = {
    "scenario": ToJson::to_json(scenario),
    "ok": ToJson::to_json(false),
    "error": ToJson::to_json(err.to_string()),
  }
  emit_json(obj)
}

///|
fn main {
  // Scenario 1: PLS1 NIPALS AutoScale (A = 3)
  let ds1 = @pls.pls1_single_response_dataset()
  match ds1.y {
    None => ()
    Some(y1) => {
      match @pls.fit_pls_nipals(ds1.x, y1, 3, scaling=AutoScale) {
        Err(e) => emit_err("pls1_nipals_autoscale", e)
        Ok(m) =>
          match @pls.audit_pls(ds1.x, y1, m) {
            Err(e) => emit_err("pls1_nipals_autoscale", e)
            Ok(cert) =>
              match m.predict(ds1.x) {
                Err(e) => emit_err("pls1_nipals_autoscale", e)
                Ok(pred) => {
                  let obj : Json = {
                    "scenario": ToJson::to_json("pls1_nipals_autoscale"),
                    "ok": ToJson::to_json(true),
                    "x": ToJson::to_json(ds1.x),
                    "y": ToJson::to_json(y1),
                    "n_components": ToJson::to_json(m.n_components),
                    "coef": ToJson::to_json(m.coef),
                    "coef_scaled": ToJson::to_json(m.coef_scaled),
                    "intercept": ToJson::to_json(m.intercept),
                    "x_weights": ToJson::to_json(m.x_weights),
                    "x_loadings": ToJson::to_json(m.x_loadings),
                    "y_loadings": ToJson::to_json(m.y_loadings),
                    "x_scores": ToJson::to_json(m.x_scores),
                    "vip_scores": ToJson::to_json(m.vip_scores),
                    "y_pred": ToJson::to_json(pred),
                    "r2_x": ToJson::to_json(m.r2_x),
                    "r2_y": ToJson::to_json(m.r2_y),
                    "rmsec": ToJson::to_json(m.rmsec),
                    "cert": ToJson::to_json(cert),
                  }
                  emit_json(obj)
                }
              }
          }
      }

      // Scenario 2: PLS1 SIMPLS AutoScale (A = 3)
      match @pls.fit_pls_simpls(ds1.x, y1, 3, scaling=AutoScale) {
        Err(e) => emit_err("pls1_simpls_autoscale", e)
        Ok(m) =>
          match @pls.audit_pls(ds1.x, y1, m) {
            Err(e) => emit_err("pls1_simpls_autoscale", e)
            Ok(cert) =>
              match m.predict(ds1.x) {
                Err(e) => emit_err("pls1_simpls_autoscale", e)
                Ok(pred) => {
                  let obj : Json = {
                    "scenario": ToJson::to_json("pls1_simpls_autoscale"),
                    "ok": ToJson::to_json(true),
                    "n_components": ToJson::to_json(m.n_components),
                    "coef": ToJson::to_json(m.coef),
                    "coef_scaled": ToJson::to_json(m.coef_scaled),
                    "intercept": ToJson::to_json(m.intercept),
                    "x_scores": ToJson::to_json(m.x_scores),
                    "vip_scores": ToJson::to_json(m.vip_scores),
                    "y_pred": ToJson::to_json(pred),
                    "r2_x": ToJson::to_json(m.r2_x),
                    "r2_y": ToJson::to_json(m.r2_y),
                    "rmsec": ToJson::to_json(m.rmsec),
                    "cert": ToJson::to_json(cert),
                  }
                  emit_json(obj)
                }
              }
          }
      }

      // Scenario 3: PLS1 MeanCenter (NIPALS & SIMPLS)
      match
        (
          @pls.fit_pls_nipals(ds1.x, y1, 3, scaling=MeanCenter),
          @pls.fit_pls_simpls(ds1.x, y1, 3, scaling=MeanCenter),
        ) {
        (Ok(mn), Ok(ms)) =>
          match (mn.coef.max_abs_diff(ms.coef), @pls.audit_pls(ds1.x, y1, ms)) {
            (Ok(cdiff), Ok(cert)) => {
              let obj : Json = {
                "scenario": ToJson::to_json("pls1_meancenter"),
                "ok": ToJson::to_json(true),
                "coef_nipals": ToJson::to_json(mn.coef),
                "coef_simpls": ToJson::to_json(ms.coef),
                "intercept_nipals": ToJson::to_json(mn.intercept),
                "intercept_simpls": ToJson::to_json(ms.intercept),
                "coef_diff": ToJson::to_json(cdiff),
                "r2_y": ToJson::to_json(ms.r2_y),
                "rmsec": ToJson::to_json(ms.rmsec),
                "cert": ToJson::to_json(cert),
              }
              emit_json(obj)
            }
            (Err(e), _) | (_, Err(e)) => emit_err("pls1_meancenter", e)
          }
        (Err(e), _) | (_, Err(e)) => emit_err("pls1_meancenter", e)
      }

      // Scenario 4: PLS1 Pareto scaling (SIMPLS)
      match @pls.fit_pls_simpls(ds1.x, y1, 3, scaling=Pareto) {
        Err(e) => emit_err("pls1_pareto", e)
        Ok(mp) =>
          match @pls.audit_pls(ds1.x, y1, mp) {
            Err(e) => emit_err("pls1_pareto", e)
            Ok(cert) => {
              let obj : Json = {
                "scenario": ToJson::to_json("pls1_pareto"),
                "ok": ToJson::to_json(true),
                "coef": ToJson::to_json(mp.coef),
                "intercept": ToJson::to_json(mp.intercept),
                "vip_scores": ToJson::to_json(mp.vip_scores),
                "r2_y": ToJson::to_json(mp.r2_y),
                "rmsec": ToJson::to_json(mp.rmsec),
                "cert": ToJson::to_json(cert),
              }
              emit_json(obj)
            }
          }
      }
    }
  }

  // Scenarios 5 & 6: Wide NIR Spectral Calibration (p = 40 > n = 28, m = 2) NIPALS & SIMPLS
  let nir = @pls.nir_wide_calibration_dataset()
  match nir.y {
    None => ()
    Some(yn) => {
      match @pls.fit_pls_nipals(nir.x, yn, 4, scaling=AutoScale) {
        Err(e) => emit_err("pls2_nipals_nir_wide", e)
        Ok(mn) =>
          match (@pls.audit_pls(nir.x, yn, mn), mn.predict(nir.x)) {
            (Ok(cert), Ok(pred)) => {
              let obj : Json = {
                "scenario": ToJson::to_json("pls2_nipals_nir_wide"),
                "ok": ToJson::to_json(true),
                "x": ToJson::to_json(nir.x),
                "y": ToJson::to_json(yn),
                "n_components": ToJson::to_json(mn.n_components),
                "coef": ToJson::to_json(mn.coef),
                "coef_scaled": ToJson::to_json(mn.coef_scaled),
                "intercept": ToJson::to_json(mn.intercept),
                "vip_scores": ToJson::to_json(mn.vip_scores),
                "y_pred": ToJson::to_json(pred),
                "r2_x": ToJson::to_json(mn.r2_x),
                "r2_y": ToJson::to_json(mn.r2_y),
                "rmsec": ToJson::to_json(mn.rmsec),
                "cert": ToJson::to_json(cert),
              }
              emit_json(obj)
            }
            (Err(e), _) | (_, Err(e)) => emit_err("pls2_nipals_nir_wide", e)
          }
      }

      match @pls.fit_pls_simpls(nir.x, yn, 4, scaling=AutoScale) {
        Err(e) => emit_err("pls2_simpls_nir_wide", e)
        Ok(ms) =>
          match (@pls.audit_pls(nir.x, yn, ms), ms.predict(nir.x)) {
            (Ok(cert), Ok(pred)) => {
              let obj : Json = {
                "scenario": ToJson::to_json("pls2_simpls_nir_wide"),
                "ok": ToJson::to_json(true),
                "n_components": ToJson::to_json(ms.n_components),
                "coef": ToJson::to_json(ms.coef),
                "coef_scaled": ToJson::to_json(ms.coef_scaled),
                "intercept": ToJson::to_json(ms.intercept),
                "x_scores": ToJson::to_json(ms.x_scores),
                "vip_scores": ToJson::to_json(ms.vip_scores),
                "y_pred": ToJson::to_json(pred),
                "r2_x": ToJson::to_json(ms.r2_x),
                "r2_y": ToJson::to_json(ms.r2_y),
                "rmsec": ToJson::to_json(ms.rmsec),
                "cert": ToJson::to_json(cert),
              }
              emit_json(obj)
            }
            (Err(e), _) | (_, Err(e)) => emit_err("pls2_simpls_nir_wide", e)
          }
      }

      // Scenario 7: Deterministic K-Fold (NIR) & Leave-One-Out (PLS1) Cross-Validation
      match ds1.y {
        None => ()
        Some(y1) =>
          match
            (
              @pls.cross_validate_pls(
                nir.x,
                yn,
                6,
                algorithm=Simpls,
                scaling=AutoScale,
                strategy=KFold(5, None),
              ),
              @pls.cross_validate_pls(
                ds1.x,
                y1,
                4,
                algorithm=Nipals,
                scaling=AutoScale,
                strategy=LeaveOneOut,
              ),
            ) {
            (Ok(cv_nir), Ok(cv_loo)) => {
              let obj : Json = {
                "scenario": ToJson::to_json("pls_cv_kfold_loo"),
                "ok": ToJson::to_json(true),
                "kfold_nir": ToJson::to_json(cv_nir),
                "loo_pls1": ToJson::to_json(cv_loo),
              }
              emit_json(obj)
            }
            (Err(e), _) | (_, Err(e)) => emit_err("pls_cv_kfold_loo", e)
          }
      }
    }
  }

  // Scenario 8: Physical unit invariance (ABS/G_L LF vs MABS/MG_L UTF-8 BOM CRLF)
  match
    (
      @pls.format_dataset_csv(
        ds1,
        x_unit_out="ABS",
        y_unit_out="G_L",
        crlf=false,
        utf8_bom=false,
      ),
      @pls.format_dataset_csv(
        ds1,
        x_unit_out="MABS",
        y_unit_out="MG_L",
        crlf=true,
        utf8_bom=true,
      ),
    ) {
    (Ok(c1), Ok(c2)) =>
      match (@pls.parse_dataset_csv(c1), @pls.parse_dataset_csv(c2)) {
        (Ok(t1), Ok(t2)) =>
          match (t1.y, t2.y) {
            (Some(ya), Some(yb)) =>
              match
                (
                  @pls.fit_pls_simpls(t1.x, ya, 3),
                  @pls.fit_pls_simpls(t2.x, yb, 3),
                ) {
                (Ok(m1), Ok(m2)) =>
                  match
                    (
                      m1.coef.max_abs_diff(m2.coef),
                      @pls.audit_pls(t1.x, ya, m1),
                      @pls.audit_pls(t2.x, yb, m2),
                    ) {
                    (Ok(cd), Ok(a1), Ok(a2)) => {
                      let obj : Json = {
                        "scenario": ToJson::to_json("pls_unit_invariance"),
                        "ok": ToJson::to_json(true),
                        "coef_max_diff": ToJson::to_json(cd),
                        "sha256_base": ToJson::to_json(a1.fingerprint_sha256),
                        "sha256_mabs_mgl": ToJson::to_json(
                          a2.fingerprint_sha256,
                        ),
                        "sha256_match": ToJson::to_json(
                          a1.fingerprint_sha256 == a2.fingerprint_sha256,
                        ),
                      }
                      emit_json(obj)
                    }
                    (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) =>
                      emit_err("pls_unit_invariance", e)
                  }
                (Err(e), _) | (_, Err(e)) => emit_err("pls_unit_invariance", e)
              }
            (None, _) | (_, None) =>
              emit_err(
                "pls_unit_invariance",
                @pls.InvalidDimension("Missing Y target in parsed unit CSV"),
              )
          }
        (Err(e), _) | (_, Err(e)) => emit_err("pls_unit_invariance", e)
      }
    (Err(e), _) | (_, Err(e)) => emit_err("pls_unit_invariance", e)
  }

  // Scenario 9: FastICA Parallel LogCosh with explicit deterministic w_init
  let ica_b = @pls.cocktail_party_ica_dataset()
  let w_init_res = @pls.Matrix::from_rows([
    [0.82, 0.48, -0.31],
    [-0.44, 0.87, 0.22],
    [0.36, -0.19, 0.91],
  ])
  match w_init_res {
    Err(e) => emit_err("fastica_parallel_logcosh", e)
    Ok(w_init) => {
      let cfg_p : @pls.FastIcaConfig = {
        n_components: 3,
        algorithm: Parallel,
        contrast: LogCosh(1.0),
        max_iter: 400,
        tol: 1.0e-11,
        seed: 42UL,
      }
      match @pls.fit_fastica(ica_b.mixed.x, cfg_p, w_init=Some(w_init)) {
        Err(e) => emit_err("fastica_parallel_logcosh", e)
        Ok(ica) =>
          match
            (
              @pls.audit_fastica(ica_b.mixed.x, ica),
              @pls.amari_error(ica.unmixing, ica_b.true_mixing),
              @pls.source_recovery_correlations(ica.sources, ica_b.true_sources),
            ) {
            (Ok(cert), Ok(amari), Ok(corrs)) => {
              let obj : Json = {
                "scenario": ToJson::to_json("fastica_parallel_logcosh"),
                "ok": ToJson::to_json(true),
                "x": ToJson::to_json(ica_b.mixed.x),
                "true_sources": ToJson::to_json(ica_b.true_sources),
                "true_mixing": ToJson::to_json(ica_b.true_mixing),
                "w_init": ToJson::to_json(w_init),
                "w_orth": ToJson::to_json(ica.w_orth),
                "unmixing": ToJson::to_json(ica.unmixing),
                "mixing": ToJson::to_json(ica.mixing),
                "n_iter": ToJson::to_json(ica.n_iter),
                "converged": ToJson::to_json(ica.converged),
                "amari_error": ToJson::to_json(amari),
                "source_correlations": ToJson::to_json(corrs),
                "cert": ToJson::to_json(cert),
              }
              emit_json(obj)
            }
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) =>
              emit_err("fastica_parallel_logcosh", e)
          }
      }

      // Scenario 10: FastICA Deflation (Exp) and Parallel (Cube)
      let cfg_d : @pls.FastIcaConfig = {
        n_components: 3,
        algorithm: Deflation,
        contrast: Exp,
        max_iter: 400,
        tol: 1.0e-11,
        seed: 101UL,
      }
      let cfg_c : @pls.FastIcaConfig = {
        n_components: 3,
        algorithm: Parallel,
        contrast: Cube,
        max_iter: 400,
        tol: 1.0e-11,
        seed: 202UL,
      }
      match
        (
          @pls.fit_fastica(ica_b.mixed.x, cfg_d, w_init=Some(w_init)),
          @pls.fit_fastica(ica_b.mixed.x, cfg_c, w_init=Some(w_init)),
        ) {
        (Ok(id), Ok(ic)) =>
          match
            (
              @pls.audit_fastica(ica_b.mixed.x, id),
              @pls.audit_fastica(ica_b.mixed.x, ic),
              @pls.amari_error(id.unmixing, ica_b.true_mixing),
              @pls.amari_error(ic.unmixing, ica_b.true_mixing),
            ) {
            (Ok(cd), Ok(cc), Ok(ad), Ok(ac)) => {
              let obj : Json = {
                "scenario": ToJson::to_json("fastica_deflation_exp_cube"),
                "ok": ToJson::to_json(true),
                "deflation_exp_amari": ToJson::to_json(ad),
                "deflation_exp_cert": ToJson::to_json(cd),
                "parallel_cube_amari": ToJson::to_json(ac),
                "parallel_cube_cert": ToJson::to_json(cc),
              }
              emit_json(obj)
            }
            (Err(e), _, _, _)
            | (_, Err(e), _, _)
            | (_, _, Err(e), _)
            | (_, _, _, Err(e)) => emit_err("fastica_deflation_exp_cube", e)
          }
        (Err(e), _) | (_, Err(e)) => emit_err("fastica_deflation_exp_cube", e)
      }
    }
  }

  // Scenario 11: PCA Multivariate Statistical Process Monitoring on Industrial Reactor
  let reactor = @pls.reactor_msp_dataset()
  match @pls.fit_pca_msp(reactor.train.x, 3, scaling=AutoScale) {
    Err(e) => emit_err("pca_msp_reactor_monitoring", e)
    Ok(pca) =>
      match
        (
          pca.monitor(reactor.monitor.x, use_phase2_limits=true),
          @pls.audit_pca_msp(reactor.train.x, pca),
        ) {
        (Ok(mon), Ok(cert)) => {
          let obj : Json = {
            "scenario": ToJson::to_json("pca_msp_reactor_monitoring"),
            "ok": ToJson::to_json(true),
            "x_train": ToJson::to_json(reactor.train.x),
            "x_monitor": ToJson::to_json(reactor.monitor.x),
            "n_components": ToJson::to_json(pca.n_components),
            "eigenvalues": ToJson::to_json(pca.eigenvalues),
            "all_eigenvalues": ToJson::to_json(pca.all_eigenvalues),
            "t2_ucl_95": ToJson::to_json(pca.t2_ucl_95),
            "t2_ucl_99": ToJson::to_json(pca.t2_ucl_99),
            "t2_phase2_ucl_95": ToJson::to_json(pca.t2_phase2_ucl_95),
            "t2_phase2_ucl_99": ToJson::to_json(pca.t2_phase2_ucl_99),
            "spe_ucl_95": ToJson::to_json(pca.spe_ucl_95),
            "spe_ucl_99": ToJson::to_json(pca.spe_ucl_99),
            "train_t2": ToJson::to_json(pca.train_t2),
            "train_spe": ToJson::to_json(pca.train_spe),
            "monitor": ToJson::to_json(mon),
            "cert": ToJson::to_json(cert),
          }
          emit_json(obj)
        }
        (Err(e), _) | (_, Err(e)) => emit_err("pca_msp_reactor_monitoring", e)
      }
  }

  // Scenario 12: Snapshot Diff Gate (pass on identical, fail on deliberate regression)
  match nir.y {
    None => ()
    Some(yn) =>
      match
        (
          @pls.fit_pls_simpls(nir.x, yn, 4),
          @pls.fit_pls_simpls(nir.x, yn, 2),
          @pls.cross_validate_pls(nir.x, yn, 4, algorithm=Simpls),
        ) {
        (Ok(m4), Ok(m2), Ok(cv)) => {
          let s4 = @pls.snapshot_from_pls(m4, nir.x_names, cv_opt=Some(cv))
          let s2 = @pls.snapshot_from_pls(m2, nir.x_names, cv_opt=Some(cv))
          match
            (
              @pls.diff_pls_snapshots(s4, s4),
              @pls.diff_pls_snapshots(s4, s2, tol_metric=1.0e-3, tol_vip=1.0e-3),
            ) {
            (Ok(d_ok), Ok(d_fail)) => {
              let obj : Json = {
                "scenario": ToJson::to_json("diff_and_audit_gates"),
                "ok": ToJson::to_json(true),
                "same_passed": ToJson::to_json(d_ok.passed),
                "regression_passed": ToJson::to_json(d_fail.passed),
                "regression_delta_r2_y": ToJson::to_json(d_fail.delta_r2_y),
                "regression_max_vip_delta": ToJson::to_json(
                  d_fail.max_vip_delta,
                ),
                "regression_rank_changes": ToJson::to_json(
                  d_fail.top_vip_rank_changes,
                ),
              }
              emit_json(obj)
            }
            (Err(e), _) | (_, Err(e)) => emit_err("diff_and_audit_gates", e)
          }
        }
        (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) =>
          emit_err("diff_and_audit_gates", e)
      }
  }

  // Scenario 13: PLS-DA 3-Class Cultivar & Binary Adulteration Classification
  let cult = @pls.spectral_cultivars_plsda_dataset()
  let bin_ds = @pls.binary_adulteration_plsda_dataset()
  match
    (
      @pls.fit_pls_da(
        cult.x,
        cult.labels,
        3,
        algorithm=Simpls,
        scaling=AutoScale,
      ),
      @pls.fit_pls_da(
        bin_ds.x,
        bin_ds.labels,
        2,
        algorithm=Simpls,
        scaling=AutoScale,
      ),
    ) {
    (Ok(m_cult), Ok(m_bin)) =>
      match
        (
          @pls.evaluate_pls_da(m_cult, cult.x, cult.labels),
          @pls.evaluate_pls_da(m_bin, bin_ds.x, bin_ds.labels),
          m_cult.predict_scores(cult.x),
          m_bin.predict_scores(bin_ds.x),
        ) {
        (Ok(ev_cult), Ok(ev_bin), Ok(sc_cult), Ok(sc_bin)) => {
          let obj : Json = {
            "scenario": ToJson::to_json("pls_da_cultivars_and_binary"),
            "ok": ToJson::to_json(true),
            "cultivar_x": ToJson::to_json(cult.x),
            "cultivar_labels": ToJson::to_json(cult.labels),
            "cultivar_scores": ToJson::to_json(sc_cult),
            "cultivar_eval": ToJson::to_json(ev_cult),
            "binary_x": ToJson::to_json(bin_ds.x),
            "binary_labels": ToJson::to_json(bin_ds.labels),
            "binary_scores": ToJson::to_json(sc_bin),
            "binary_eval": ToJson::to_json(ev_bin),
          }
          emit_json(obj)
        }
        (Err(e), _, _, _)
        | (_, Err(e), _, _)
        | (_, _, Err(e), _)
        | (_, _, _, Err(e)) => emit_err("pls_da_cultivars_and_binary", e)
      }
    (Err(e), _) | (_, Err(e)) => emit_err("pls_da_cultivars_and_binary", e)
  }

  // Scenario 14: 3-Response Multi-Analyte NIR PLS2 & Physical Unit Twin (ABS/G_L vs MABS/UG_L)
  let ma3 = @pls.nir_multi_analyte_3y_dataset()
  match (ma3.y, ds1.y) {
    (Some(y3), Some(y1)) =>
      match
        (
          @pls.fit_pls_simpls(ma3.x, y3, 4, scaling=AutoScale),
          @pls.fit_pls_nipals(ma3.x, y3, 4, scaling=AutoScale),
          @pls.format_dataset_csv(
            ds1,
            x_unit_out="MABS",
            y_unit_out="UG_L",
            crlf=true,
            utf8_bom=true,
          ),
        ) {
        (Ok(ms3), Ok(mn3), Ok(csv_ugl)) =>
          match
            (
              @pls.audit_pls(ma3.x, y3, ms3),
              @pls.parse_dataset_csv(csv_ugl),
              @pls.fit_pls_simpls(ds1.x, y1, 3, scaling=AutoScale),
            ) {
            (Ok(cert3), Ok(tbl_ugl), Ok(m_base)) =>
              match tbl_ugl.y {
                Some(y_ugl) =>
                  match
                    (
                      @pls.fit_pls_simpls(
                        tbl_ugl.x,
                        y_ugl,
                        3,
                        scaling=AutoScale,
                      ),
                      @pls.cross_validate_pls(
                        ds1.x,
                        y1,
                        3,
                        algorithm=Simpls,
                        scaling=AutoScale,
                        strategy=KFold(4, None),
                      ),
                      @pls.cross_validate_pls(
                        tbl_ugl.x,
                        y_ugl,
                        3,
                        algorithm=Simpls,
                        scaling=AutoScale,
                        strategy=KFold(4, None),
                      ),
                    ) {
                    (Ok(m_ugl), Ok(cv_base), Ok(cv_ugl)) =>
                      match
                        (
                          m_base.coef.max_abs_diff(m_ugl.coef),
                          @pls.audit_pls(ds1.x, y1, m_base),
                          @pls.audit_pls(tbl_ugl.x, y_ugl, m_ugl),
                        ) {
                        (Ok(twin_coef_diff), Ok(ab), Ok(au)) => {
                          let obj : Json = {
                            "scenario": ToJson::to_json(
                              "nir_3y_and_unit_twin_mabs_ugl",
                            ),
                            "ok": ToJson::to_json(true),
                            "x_3y": ToJson::to_json(ma3.x),
                            "y_3y": ToJson::to_json(y3),
                            "simpls_3y_coef": ToJson::to_json(ms3.coef),
                            "nipals_3y_coef": ToJson::to_json(mn3.coef),
                            "simpls_3y_vip": ToJson::to_json(ms3.vip_scores),
                            "simpls_3y_r2_y": ToJson::to_json(ms3.r2_y),
                            "simpls_3y_rmsec": ToJson::to_json(ms3.rmsec),
                            "simpls_3y_cert": ToJson::to_json(cert3),
                            "twin_mabs_ugl_coef_diff": ToJson::to_json(
                              twin_coef_diff,
                            ),
                            "twin_mabs_ugl_r2_diff": ToJson::to_json(
                              @pls.abs_f64(m_base.r2_y - m_ugl.r2_y),
                            ),
                            "twin_mabs_ugl_q2_diff": ToJson::to_json(
                              @pls.abs_f64(cv_base.best_q2 - cv_ugl.best_q2),
                            ),
                            "twin_sha256_match": ToJson::to_json(
                              ab.fingerprint_sha256 == au.fingerprint_sha256,
                            ),
                          }
                          emit_json(obj)
                        }
                        (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) =>
                          emit_err("nir_3y_and_unit_twin_mabs_ugl", e)
                      }
                    (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) =>
                      emit_err("nir_3y_and_unit_twin_mabs_ugl", e)
                  }
                None =>
                  emit_err(
                    "nir_3y_and_unit_twin_mabs_ugl",
                    @pls.InvalidDimension("Missing Y in parsed mabs/ug_L twin"),
                  )
              }
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) =>
              emit_err("nir_3y_and_unit_twin_mabs_ugl", e)
          }
        (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) =>
          emit_err("nir_3y_and_unit_twin_mabs_ugl", e)
      }
    (None, _) | (_, None) =>
      emit_err(
        "nir_3y_and_unit_twin_mabs_ugl",
        @pls.InvalidDimension("Missing Y in multi-analyte 3Y dataset"),
      )
  }

  // Scenario 15: PLSSVD & PLSCanonical on Multi-Block Biometrics
  let cca_ds = @pls.multiblock_biometrics_cca_dataset()
  match cca_ds.y {
    Some(y_cca) => {
      match
        (
          @pls.fit_pls_svd(cca_ds.x, y_cca, 3, scaling=AutoScale),
          @pls.fit_pls_canonical(cca_ds.x, y_cca, 3, scaling=AutoScale),
        ) {
        (Ok(svd_m), Ok(can_m)) =>
          match can_m.predict(cca_ds.x) {
            Ok(can_pred) => {
              let obj : Json = {
                "scenario": ToJson::to_json("plssvd_and_plscanonical"),
                "ok": ToJson::to_json(true),
                "x": ToJson::to_json(cca_ds.x),
                "y": ToJson::to_json(y_cca),
                "svd_singular_values": ToJson::to_json(svd_m.singular_values),
                "svd_explained_ratio": ToJson::to_json(
                  svd_m.explained_covariance_ratio,
                ),
                "svd_x_scores": ToJson::to_json(svd_m.x_scores),
                "svd_y_scores": ToJson::to_json(svd_m.y_scores),
                "can_x_scores": ToJson::to_json(can_m.x_scores),
                "can_y_scores": ToJson::to_json(can_m.y_scores),
                "can_pred": ToJson::to_json(can_pred),
                "can_coef": ToJson::to_json(can_m.coef),
              }
              emit_json(obj)
            }
            Err(e) => emit_err("plssvd_and_plscanonical", e)
          }
        (Err(e), _) | (_, Err(e)) => emit_err("plssvd_and_plscanonical", e)
      }

      // Scenario 16: Classic Hotelling CCA + Wide Ridge-Regularized CCA
      match nir.y {
        Some(yn) =>
          match
            (
              @pls.fit_cca(cca_ds.x, y_cca, 4, scaling=AutoScale),
              @pls.fit_cca(
                nir.x,
                yn,
                2,
                scaling=AutoScale,
                reg_x=0.25,
                reg_y=0.05,
              ),
            ) {
            (Ok(cca_c), Ok(cca_r)) =>
              match
                (
                  @pls.audit_cca(cca_ds.x, y_cca, cca_c),
                  @pls.audit_cca(nir.x, yn, cca_r),
                  cca_c.predict(cca_ds.x),
                ) {
                (Ok(cert_c), Ok(cert_r), Ok(cca_pred)) => {
                  let obj : Json = {
                    "scenario": ToJson::to_json("cca_classic_and_ridge"),
                    "ok": ToJson::to_json(true),
                    "classic_rho": ToJson::to_json(cca_c.canonical_correlations),
                    "classic_wilks": ToJson::to_json(cca_c.wilks_lambda),
                    "classic_bartlett_chi2": ToJson::to_json(
                      cca_c.bartlett_chi2,
                    ),
                    "classic_x_scores": ToJson::to_json(cca_c.x_scores),
                    "classic_y_scores": ToJson::to_json(cca_c.y_scores),
                    "classic_pred": ToJson::to_json(cca_pred),
                    "classic_cert": ToJson::to_json(cert_c),
                    "ridge_rho": ToJson::to_json(cca_r.canonical_correlations),
                    "ridge_cert": ToJson::to_json(cert_r),
                  }
                  emit_json(obj)
                }
                (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) =>
                  emit_err("cca_classic_and_ridge", e)
              }
            (Err(e), _) | (_, Err(e)) => emit_err("cca_classic_and_ridge", e)
          }
        None =>
          emit_err(
            "cca_classic_and_ridge",
            @pls.InvalidDimension("Missing NIR target Y"),
          )
      }
    }
    None => {
      emit_err(
        "plssvd_and_plscanonical",
        @pls.InvalidDimension("Missing CCA target Y"),
      )
      emit_err(
        "cca_classic_and_ridge",
        @pls.InvalidDimension("Missing CCA target Y"),
      )
    }
  }

  // Scenario 17: Trygg & Wold OPLS + S-Plot on Metabolomics Orthogonal Drift
  let opls_ds = @pls.metabolomics_opls_drift_dataset()
  match opls_ds.y {
    Some(y_op) =>
      match @pls.fit_opls(opls_ds.x, y_op, 2, scaling=AutoScale) {
        Ok(op) =>
          match (@pls.audit_opls(opls_ds.x, y_op, op), op.predict(opls_ds.x)) {
            (Ok(cert_op), Ok(op_pred)) => {
              let obj : Json = {
                "scenario": ToJson::to_json("opls_metabolomics_drift"),
                "ok": ToJson::to_json(true),
                "x": ToJson::to_json(opls_ds.x),
                "y": ToJson::to_json(y_op),
                "coef": ToJson::to_json(op.coef),
                "intercept": ToJson::to_json(op.intercept),
                "y_pred": ToJson::to_json(op_pred),
                "r2_x_predictive": ToJson::to_json(op.r2_x_predictive),
                "r2_x_orthogonal": ToJson::to_json(op.r2_x_orthogonal),
                "r2_y": ToJson::to_json(op.r2_y),
                "rmsec": ToJson::to_json(op.rmsec),
                "s_plot_cov": ToJson::to_json(op.s_plot_cov),
                "s_plot_corr": ToJson::to_json(op.s_plot_corr),
                "cert": ToJson::to_json(cert_op),
              }
              emit_json(obj)
            }
            (Err(e), _) | (_, Err(e)) => emit_err("opls_metabolomics_drift", e)
          }
        Err(e) => emit_err("opls_metabolomics_drift", e)
      }
    None =>
      emit_err(
        "opls_metabolomics_drift",
        @pls.InvalidDimension("Missing OPLS target Y"),
      )
  }

  // Scenario 18: ASTM E1655 PLS Diagnostics & Eriksson Y-Scrambling Permutation Test
  match nir.y {
    Some(yn) =>
      match @pls.fit_pls_simpls(nir.x, yn, 4, scaling=AutoScale) {
        Ok(m_nir) =>
          match
            (
              @pls.diagnose_pls_samples(m_nir, nir.x, nir.x, y_new_opt=Some(yn)),
              @pls.permutation_test_pls(
                nir.x,
                yn,
                4,
                n_permutations=25,
                algorithm=Simpls,
                scaling=AutoScale,
                cv_folds=5,
                seed=2026UL,
              ),
            ) {
            (Ok(diag), Ok(perm)) => {
              let obj : Json = {
                "scenario": ToJson::to_json("astm_e1655_diag_and_perm"),
                "ok": ToJson::to_json(true),
                "diag": ToJson::to_json(diag),
                "perm": ToJson::to_json(perm),
              }
              emit_json(obj)
            }
            (Err(e), _) | (_, Err(e)) => emit_err("astm_e1655_diag_and_perm", e)
          }
        Err(e) => emit_err("astm_e1655_diag_and_perm", e)
      }
    None =>
      emit_err(
        "astm_e1655_diag_and_perm",
        @pls.InvalidDimension("Missing NIR target Y"),
      )
  }
}
