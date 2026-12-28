///|
fn main {
  let nir = @pls.nir_wide_calibration_dataset()
  let reactor = @pls.reactor_msp_dataset()
  let ica_b = @pls.cocktail_party_ica_dataset()

  match nir.y {
    None => println("<!-- error: missing Y -->")
    Some(y) =>
      match
        (
          @pls.fit_pls_simpls(nir.x, y, 4, scaling=AutoScale),
          @pls.cross_validate_pls(
            nir.x,
            y,
            6,
            algorithm=Simpls,
            scaling=AutoScale,
            strategy=KFold(5, Some(2026UL)),
          ),
          @pls.fit_pca_msp(reactor.train.x, 3, scaling=AutoScale),
          @pls.fit_fastica(
            ica_b.mixed.x,
            @pls.FastIcaConfig::default(
              3,
              algorithm=Parallel,
              contrast=LogCosh(1.0),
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
                ) {
                Ok(html) => println(html)
                Err(e) => println("<!-- error: " + e.to_string() + " -->")
              }
            (Err(e), _, _, _, _)
            | (_, Err(e), _, _, _)
            | (_, _, Err(e), _, _)
            | (_, _, _, Err(e), _)
            | (_, _, _, _, Err(e)) =>
              println("<!-- error: " + e.to_string() + " -->")
          }
        (Err(e), _, _, _)
        | (_, Err(e), _, _)
        | (_, _, Err(e), _)
        | (_, _, _, Err(e)) => println("<!-- error: " + e.to_string() + " -->")
      }
  }
}
