///|
fn main {
  let nir = @pls.nir_wide_calibration_dataset()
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
        ) {
        (Ok(model), Ok(cv)) =>
          match model.predict(nir.x) {
            Ok(pred) =>
              match
                @pls.render_pls_svg(
                  model,
                  y,
                  pred,
                  nir.x_names,
                  target_name="Moisture (g/L)",
                  target_index=0,
                  cv_opt=Some(cv),
                ) {
                Ok(svg) => println(svg)
                Err(e) => println("<!-- error: " + e.to_string() + " -->")
              }
            Err(e) => println("<!-- error: " + e.to_string() + " -->")
          }
        (Err(e), _) | (_, Err(e)) =>
          println("<!-- error: " + e.to_string() + " -->")
      }
  }
}
