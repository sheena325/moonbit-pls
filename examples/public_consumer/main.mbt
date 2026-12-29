///|
fn main {
  let nir = @pls.nir_wide_calibration_dataset()
  let reactor = @pls.reactor_msp_dataset()
  let ica_b = @pls.cocktail_party_ica_dataset()
  let cca_ds = @pls.multiblock_biometrics_cca_dataset()
  let opls_ds = @pls.metabolomics_opls_drift_dataset()

  match (nir.y, cca_ds.y, opls_ds.y) {
    (Some(y), Some(y_cca), Some(y_opls)) =>
      match
        (
          @pls.fit_pls_simpls(nir.x, y, 4, scaling=AutoScale),
          @pls.cross_validate_pls(
            nir.x,
            y,
            5,
            algorithm=Simpls,
            scaling=AutoScale,
            strategy=KFold(5, Some(2026UL)),
          ),
          @pls.fit_pca_msp(reactor.train.x, 3, scaling=AutoScale),
          @pls.fit_fastica(
            ica_b.mixed.x,
            @pls.FastIcaConfig::default(3, algorithm=Parallel, contrast=LogCosh(1.0)),
          ),
          @pls.fit_cca(cca_ds.x, y_cca, 3, scaling=AutoScale),
          @pls.fit_opls(opls_ds.x, y_opls, 2, scaling=AutoScale),
          @pls.fit_pls_svd(cca_ds.x, y_cca, 2, scaling=AutoScale),
        ) {
        (Ok(pls), Ok(cv), Ok(pca), Ok(ica), Ok(cca), Ok(opls), Ok(svd_m)) =>
          match
            (
              pls.predict(nir.x),
              @pls.audit_pls(nir.x, y, pls, cv_opt=Some(cv)),
              pca.monitor(reactor.monitor.x, use_phase2_limits=true),
              @pls.audit_pca_msp(reactor.train.x, pca),
              @pls.audit_fastica(ica_b.mixed.x, ica),
              @pls.amari_error(ica.unmixing, ica_b.true_mixing),
              @pls.audit_cca(cca_ds.x, y_cca, cca),
              @pls.audit_opls(opls_ds.x, y_opls, opls),
              @pls.diagnose_pls_samples(pls, nir.x, nir.x, y_new_opt=Some(y)),
            ) {
            (
              Ok(pred),
              Ok(pls_cert),
              Ok(mon),
              Ok(pca_cert),
              Ok(ica_cert),
              Ok(amari),
              Ok(cca_cert),
              Ok(opls_cert),
              Ok(diag),
            ) =>
              match
                (
                  @pls.render_pls_svg(pls, y, pred, nir.x_names, cv_opt=Some(cv)),
                  @pls.render_opls_splot_svg(opls, opls_ds.x_names),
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
                  ),
                ) {
                (Ok(svg), Ok(splot_svg), Ok(html)) => {
                  let out : Json = {
                    "ok": ToJson::to_json(true),
                    "pls_certified": ToJson::to_json(pls_cert.certified),
                    "pca_certified": ToJson::to_json(pca_cert.certified),
                    "ica_certified": ToJson::to_json(ica_cert.certified),
                    "cca_certified": ToJson::to_json(cca_cert.certified),
                    "opls_certified": ToJson::to_json(opls_cert.certified),
                    "pls_sha256": ToJson::to_json(pls_cert.fingerprint_sha256),
                    "pls_r2_y": ToJson::to_json(pls.r2_y),
                    "cv_best_q2": ToJson::to_json(cv.best_q2),
                    "ica_amari": ToJson::to_json(amari),
                    "cca_rho1": ToJson::to_json(cca.canonical_correlations[0]),
                    "opls_r2_y": ToJson::to_json(opls.r2_y),
                    "svd_s1": ToJson::to_json(svd_m.singular_values[0]),
                    "diag_n_eval": ToJson::to_json(diag.n_eval),
                    "pca_alarms": ToJson::to_json(mon.n_alarm),
                    "svg_bytes": ToJson::to_json(svg.length()),
                    "splot_svg_bytes": ToJson::to_json(splot_svg.length()),
                    "html_bytes": ToJson::to_json(html.length()),
                  }
                  println(out.stringify())
                }
                _ => println("{\"ok\":false}")
              }
            _ => println("{\"ok\":false}")
          }
        _ => println("{\"ok\":false}")
      }
    _ => println("{\"ok\":false}")
  }
}
