///|
/// Fit column-wise centering and scaling parameters on `x`.
/// - `MeanCenter`: subtracts column mean (`scale = 1.0`)
/// - `AutoScale`: subtracts column mean and divides by sample standard deviation (`ddof = 1` default, matching `scikit-learn` `PLSRegression(scale=True)`)
/// - `Pareto`: subtracts column mean and divides by `sqrt(std)`
/// Constant zero-variance columns receive `scale = 1.0` so centered values map cleanly to `0.0`.
pub fn fit_scaler(
  x : Matrix,
  mode : ScalingMode,
  ddof~ : Int32 = 1,
) -> Result[ScalerParams, PlsError] {
  if x.rows <= 0 || x.cols <= 0 {
    return Err(InvalidDimension("fit_scaler requires non-empty matrix"))
  }
  if ddof < 0 || x.rows <= ddof {
    return Err(
      InvalidParameters(
        "fit_scaler requires rows (" +
        x.rows.to_string() +
        ") > ddof (" +
        ddof.to_string() +
        ")",
      ),
    )
  }
  let n = x.rows
  let p = x.cols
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

  let scale = Array::make(p, 1.0)
  match mode {
    MeanCenter => ()
    AutoScale | Pareto => {
      let denom = (n - ddof).to_double()
      for j in 0..<p {
        let mj = mean[j]
        let mut ss = 0.0
        for i in 0..<n {
          let d = x.data[i * p + j] - mj
          ss = ss + d * d
        }
        let std = (ss / denom).sqrt()
        if std <= 1.0e-15 {
          scale[j] = 1.0
        } else {
          match mode {
            AutoScale => scale[j] = std
            Pareto => scale[j] = std.sqrt()
            MeanCenter => scale[j] = 1.0
          }
        }
      }
    }
  }
  Ok({ mode, mean, scale, ddof, })
}

///|
/// Apply fitted `ScalerParams` to transform `x` into `(x - mean) / scale`.
pub fn transform_matrix(
  x : Matrix,
  params : ScalerParams,
) -> Result[Matrix, PlsError] {
  if x.cols != params.mean.length() || x.cols != params.scale.length() {
    return Err(
      InvalidDimension(
        "transform_matrix column count " +
        x.cols.to_string() +
        " does not match scaler dimension " +
        params.mean.length().to_string(),
      ),
    )
  }
  let out = Array::make(x.rows * x.cols, 0.0)
  for i in 0..<x.rows {
    let base = i * x.cols
    for j in 0..<x.cols {
      let sj = params.scale[j]
      if !is_finite(sj) || sj <= 0.0 {
        return Err(
          InvalidParameters(
            "Invalid non-positive scale factor at column " + j.to_string(),
          ),
        )
      }
      out[base + j] = (x.data[base + j] - params.mean[j]) / sj
    }
  }
  Ok({ rows: x.rows, cols: x.cols, data: out, })
}

///|
/// Invert a fitted `ScalerParams` transform: `z * scale + mean`.
pub fn inverse_transform_matrix(
  z : Matrix,
  params : ScalerParams,
) -> Result[Matrix, PlsError] {
  if z.cols != params.mean.length() || z.cols != params.scale.length() {
    return Err(
      InvalidDimension("inverse_transform_matrix column count mismatch"),
    )
  }
  let out = Array::make(z.rows * z.cols, 0.0)
  for i in 0..<z.rows {
    let base = i * z.cols
    for j in 0..<z.cols {
      out[base + j] = z.data[base + j] * params.scale[j] + params.mean[j]
    }
  }
  Ok({ rows: z.rows, cols: z.cols, data: out, })
}

///|
/// Parse a canonical predictor/signal physical unit (`# X_UNIT:`) into `(canonical_label, scale_to_canonical)`.
/// Fails closed on unknown unit tokens.
pub fn parse_x_unit(
  raw : String,
  line_no : Int32,
) -> Result[(String, Double), PlsError] {
  match raw.trim().to_upper() {
    "ABS" | "AU" => Ok(("ABS", 1.0))
    "MABS" | "MAU" => Ok(("ABS", 1.0e-3))
    "V" | "VOLT" | "VOLTS" => Ok(("V", 1.0))
    "MV" | "MILLIVOLT" | "MILLIVOLTS" => Ok(("V", 1.0e-3))
    "UV" | "MICROVOLT" | "MICROVOLTS" => Ok(("V", 1.0e-6))
    "NONE" | "UNITLESS" | "RAW" => Ok(("UNITLESS", 1.0))
    _ =>
      Err(
        UnsupportedDirective(
          line_no,
          "Unsupported X_UNIT '" +
          raw.trim().to_owned() +
          "'; expected ABS/AU, MABS/MAU, V, MV, UV, or UNITLESS",
        ),
      )
  }
}

///|
/// Parse a canonical response/concentration physical unit (`# Y_UNIT:`) into `(canonical_label, scale_to_canonical)`.
/// Fails closed on unknown unit tokens.
pub fn parse_y_unit(
  raw : String,
  line_no : Int32,
) -> Result[(String, Double), PlsError] {
  match raw.trim().to_upper() {
    "G_L" | "G/L" | "MG_ML" | "MG/ML" | "KG_M3" | "KG/M3" => Ok(("G_L", 1.0))
    "MG_L" | "MG/L" | "UG_ML" | "UG/ML" | "PPM" => Ok(("G_L", 1.0e-3))
    "UG_L" | "UG/L" | "PPB" => Ok(("G_L", 1.0e-6))
    "PCT" | "PERCENT" | "%" => Ok(("G_L", 10.0))
    "NONE" | "UNITLESS" | "RAW" => Ok(("UNITLESS", 1.0))
    _ =>
      Err(
        UnsupportedDirective(
          line_no,
          "Unsupported Y_UNIT '" +
          raw.trim().to_owned() +
          "'; expected G_L, MG_ML, KG_M3, MG_L, PPM, UG_L, PCT, or UNITLESS",
        ),
      )
  }
}
