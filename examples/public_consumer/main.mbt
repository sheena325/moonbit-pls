///|
fn main {
  let nir = @pls.nir_wide_calibration_dataset()
  let reactor = @pls.reactor_msp_dataset()
  let ica_b = @pls.cocktail_party_ica_dataset()

  match nir.y {
    None => println("{\"ok\":false}")
    Some(y) =>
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
        ) {
        (Ok(pls), Ok(cv), Ok(pca), Ok(ica)) =>
          match
            (
              pls.predict(nir.x),
              @pls.audit_pls(nir.x, y, pls, cv_opt=Some(cv)),
              pca.monitor(reactor.monitor.x, use_phase2_limits=true),
              @pls.audit_pca_msp(reactor.train.x, pca),
              @pls.audit_fastica(ica_b.mixed.x, ica),
              @pls.amari_error(ica.unmixing, ica_b.true_mixing),
            ) {
            (
              Ok(pred),
              Ok(pls_cert),
              Ok(mon),
              Ok(pca_cert),
              Ok(ica_cert),
              Ok(amari),
            ) =>
              match
                (
                  @pls.render_pls_svg(pls, y, pred, nir.x_names, cv_opt=Some(cv)),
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
                (Ok(svg), Ok(html)) => {
                  let out : Json = {
                    "ok": ToJson::to_json(true),
                    "pls_certified": ToJson::to_json(pls_cert.certified),
                    "pca_certified": ToJson::to_json(pca_cert.certified),
                    "ica_certified": ToJson::to_json(ica_cert.certified),
                    "pls_sha256": ToJson::to_json(pls_cert.fingerprint_sha256),
                    "pls_r2_y": ToJson::to_json(pls.r2_y),
                    "cv_best_q2": ToJson::to_json(cv.best_q2),
                    "ica_amari": ToJson::to_json(amari),
                    "pca_alarms": ToJson::to_json(mon.n_alarm),
                    "svg_bytes": ToJson::to_json(svg.length()),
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
  }
}
