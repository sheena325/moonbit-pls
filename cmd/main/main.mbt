///|
fn main {
  println(
    "=== MoonBit PLS (sheena325/pls@0.2.2) Multivariate Statistics & Chemometrics Showcase ===",
  )

  // 1. Wide NIR Spectral Calibration (p = 40 > n = 28, m = 2)
  let nir = @pls.nir_wide_calibration_dataset()
  match nir.y {
    None => println("ERROR: missing Y in nir_wide_calibration_dataset")
    Some(y) =>
      match
        @pls.cross_validate_pls(
          nir.x,
          y,
          6,
          algorithm=Simpls,
          scaling=AutoScale,
          strategy=KFold(5, Some(2026UL)),
        ) {
        Err(e) => println("ERROR CV: " + e.to_string())
        Ok(cv) =>
          match @pls.fit_pls_simpls(nir.x, y, cv.best_n_components) {
            Err(e) => println("ERROR SIMPLS: " + e.to_string())
            Ok(model) =>
              match @pls.audit_pls(nir.x, y, model, cv_opt=Some(cv)) {
                Err(e) => println("ERROR audit_pls: " + e.to_string())
                Ok(cert) => {
                  println(
                    "[1] Wide NIR Calibration (n=" +
                    nir.x.rows.to_string() +
                    ", p=" +
                    nir.x.cols.to_string() +
                    ", m=" +
                    y.cols.to_string() +
                    ")",
                  )
                  println(
                    "    Best A*=" +
                    cv.best_n_components.to_string() +
                    " | CV Q^2=" +
                    @pls.format_fixed(cv.best_q2, 4) +
                    " | RMSEP=" +
                    @pls.format_fixed(cv.best_rmsep, 4) +
                    " | R^2_Y=" +
                    @pls.format_fixed(model.r2_y, 4) +
                    " | certified=" +
                    cert.certified.to_string() +
                    " | ortho_err=" +
                    cert.score_ortho_err.to_string(),
                  )
                }
              }
          }
      }
  }

  // 2. FastICA Cocktail-Party / ECG Separation
  let ica_b = @pls.cocktail_party_ica_dataset()
  let ica_cfg = @pls.FastIcaConfig::default(
    3,
    algorithm=Parallel,
    contrast=LogCosh(1.0),
    seed=42UL,
  )
  match @pls.fit_fastica(ica_b.mixed.x, ica_cfg) {
    Err(e) => println("ERROR FastICA: " + e.to_string())
    Ok(ica) =>
      match @pls.audit_fastica(ica_b.mixed.x, ica) {
        Err(e) => println("ERROR audit_fastica: " + e.to_string())
        Ok(cert) =>
          match @pls.amari_error(ica.unmixing, ica_b.true_mixing) {
            Err(e) => println("ERROR amari: " + e.to_string())
            Ok(amari) => {
              println(
                "[2] FastICA Parallel LogCosh (n=" +
                ica.n_samples.to_string() +
                ", p=" +
                ica.n_features.to_string() +
                ")",
              )
              println(
                "    Converged=" +
                ica.converged.to_string() +
                " (" +
                ica.n_iter.to_string() +
                " iters) | Amari=" +
                @pls.format_fixed(amari, 5) +
                " | certified=" +
                cert.certified.to_string() +
                " | recon_err=" +
                cert.reconstruction_err.to_string(),
              )
            }
          }
      }
  }

  // 3. Industrial Chemical Reactor PCA-MSP Fault Monitoring
  let reactor = @pls.reactor_msp_dataset()
  match @pls.fit_pca_msp(reactor.train.x, 3, scaling=AutoScale) {
    Err(e) => println("ERROR PCA-MSP: " + e.to_string())
    Ok(pca) =>
      match pca.monitor(reactor.monitor.x, use_phase2_limits=true) {
        Err(e) => println("ERROR monitor: " + e.to_string())
        Ok(mon) =>
          match @pls.audit_pca_msp(reactor.train.x, pca) {
            Err(e) => println("ERROR audit_pca: " + e.to_string())
            Ok(cert) => {
              println(
                "[3] Industrial Reactor PCA-MSP (n_train=" +
                pca.n_samples.to_string() +
                ", p=" +
                pca.n_features.to_string() +
                ", PCs=" +
                pca.n_components.to_string() +
                ")",
              )
              println(
                "    T^2 UCL95/99=" +
                @pls.format_fixed(mon.t2_ucl_95, 2) +
                "/" +
                @pls.format_fixed(mon.t2_ucl_99, 2) +
                " | SPE UCL95/99=" +
                @pls.format_fixed(mon.spe_ucl_95, 3) +
                "/" +
                @pls.format_fixed(mon.spe_ucl_99, 3) +
                " | Normal=" +
                mon.n_normal.to_string() +
                " Alarm=" +
                mon.n_alarm.to_string() +
                " | certified=" +
                cert.certified.to_string(),
              )
            }
          }
      }
  }
}
