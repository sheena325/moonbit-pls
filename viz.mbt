///|
/// Render a dual-panel publication-grade offline SVG for PLS calibration:
/// - Left panel: Predicted vs. Actual parity scatter plot (`target_index`) with 1:1 line, `R^2_Y`, `RMSEC`, and optional CV `Q^2`/`RMSEP`
/// - Right panel: Variable Importance in Projection (`VIP`) bar chart with `VIP = 1.0` feature-selection threshold
pub fn render_pls_svg(
  model : PlsModel,
  y_true : Matrix,
  y_pred : Matrix,
  feature_names : Array[String],
  target_name~ : String = "y_0",
  target_index~ : Int32 = 0,
  cv_opt~ : PlsCvResult? = None,
  title~ : String = "MoonBit PLS Calibration & VIP Feature Importance",
) -> Result[String, PlsError] {
  if y_true.rows != y_pred.rows || y_true.cols != y_pred.cols {
    return Err(InvalidDimension("render_pls_svg y_true/y_pred shape mismatch"))
  }
  if target_index < 0 || target_index >= y_true.cols {
    return Err(InvalidParameters("render_pls_svg target_index out of bounds"))
  }
  let n = y_true.rows
  let m = y_true.cols
  let p = model.vip_scores.length()
  if n == 0 || p == 0 {
    return Err(InvalidDimension("render_pls_svg requires non-empty data"))
  }

  let mut vmin = y_true.data[target_index]
  let mut vmax = vmin
  for i in 0..<n {
    let yt = y_true.data[i * m + target_index]
    let yp = y_pred.data[i * m + target_index]
    if yt < vmin {
      vmin = yt
    }
    if yt > vmax {
      vmax = yt
    }
    if yp < vmin {
      vmin = yp
    }
    if yp > vmax {
      vmax = yp
    }
  }
  let span = max_f64(1.0e-6, vmax - vmin)
  let lo = vmin - 0.08 * span
  let hi = vmax + 0.08 * span

  let mut max_vip = 1.2
  for v in model.vip_scores {
    if v > max_vip {
      max_vip = v
    }
  }
  max_vip = max_vip * 1.12

  let sb = StringBuilder()
  sb.write_string(
    "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 980 420\" width=\"980\" height=\"420\" font-family=\"system-ui, -apple-system, sans-serif\">\n",
  )
  sb.write_string(
    "<rect width=\"980\" height=\"420\" fill=\"#0f172a\" rx=\"10\"/>\n",
  )
  sb.write_string(
    "<text x=\"24\" y=\"32\" fill=\"#f8fafc\" font-size=\"16\" font-weight=\"700\">" +
    escape_xml(title) +
    "</text>\n",
  )
  let subtitle = "Algorithm: " +
    model.algorithm.to_string() +
    " | A=" +
    model.n_components.to_string() +
    " | R2_Y=" +
    format_fixed(model.r2_y, 4) +
    " | RMSEC=" +
    format_fixed(model.rmsec, 4) +
    (match cv_opt {
      Some(cv) =>
        " | Best CV Q2=" +
        format_fixed(cv.best_q2, 4) +
        " (A*=" +
        cv.best_n_components.to_string() +
        ", RMSEP=" +
        format_fixed(cv.best_rmsep, 4) +
        ")"
      None => ""
    })
  sb.write_string(
    "<text x=\"24\" y=\"52\" fill=\"#94a3b8\" font-size=\"12\">" +
    escape_xml(subtitle) +
    "</text>\n",
  )

  // Left Panel: Predicted vs Actual scatter (x: 68..430, y: 80..365)
  let lx0 = 68.0
  let ly0 = 80.0
  let lw = 362.0
  let lh = 285.0
  sb.write_string(
    "<rect x=\"68\" y=\"80\" width=\"362\" height=\"285\" fill=\"#1e293b\" stroke=\"#334155\" stroke-width=\"1\" rx=\"4\"/>\n",
  )
  sb.write_string(
    "<text x=\"249\" y=\"72\" fill=\"#e2e8f0\" font-size=\"12\" text-anchor=\"middle\" font-weight=\"600\">Predicted vs. Actual (" +
    escape_xml(target_name) +
    ")</text>\n",
  )
  // Grid lines & ticks
  for g in 0..<=4 {
    let frac = g.to_double() / 4.0
    let val = lo + frac * (hi - lo)
    let gx = lx0 + frac * lw
    let gy = ly0 + lh - frac * lh
    sb.write_string(
      "<line x1=\"" +
      format_fixed(gx, 1) +
      "\" y1=\"80\" x2=\"" +
      format_fixed(gx, 1) +
      "\" y2=\"365\" stroke=\"#334155\" stroke-dasharray=\"3,3\"/>\n",
    )
    sb.write_string(
      "<line x1=\"68\" y1=\"" +
      format_fixed(gy, 1) +
      "\" x2=\"430\" y2=\"" +
      format_fixed(gy, 1) +
      "\" stroke=\"#334155\" stroke-dasharray=\"3,3\"/>\n",
    )
    sb.write_string(
      "<text x=\"" +
      format_fixed(gx, 1) +
      "\" y=\"382\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"middle\">" +
      format_fixed(val, 1) +
      "</text>\n",
    )
    sb.write_string(
      "<text x=\"62\" y=\"" +
      format_fixed(gy + 3.0, 1) +
      "\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">" +
      format_fixed(val, 1) +
      "</text>\n",
    )
  }
  // 1:1 parity line
  sb.write_string(
    "<line x1=\"68\" y1=\"365\" x2=\"430\" y2=\"80\" stroke=\"#38bdf8\" stroke-width=\"1.8\" stroke-dasharray=\"6,4\"/>\n",
  )
  // Data points
  for i in 0..<n {
    let yt = y_true.data[i * m + target_index]
    let yp = y_pred.data[i * m + target_index]
    let px = lx0 + (yt - lo) / (hi - lo) * lw
    let py = ly0 + lh - (yp - lo) / (hi - lo) * lh
    sb.write_string(
      "<circle cx=\"" +
      format_fixed(px, 2) +
      "\" cy=\"" +
      format_fixed(py, 2) +
      "\" r=\"4.2\" fill=\"#22d3ee\" fill-opacity=\"0.88\" stroke=\"#0f172a\" stroke-width=\"1\"/>\n",
    )
  }
  sb.write_string(
    "<text x=\"249\" y=\"404\" fill=\"#cbd5e1\" font-size=\"11\" text-anchor=\"middle\">Observed " +
    escape_xml(target_name) +
    "</text>\n",
  )
  sb.write_string(
    "<text x=\"18\" y=\"222\" fill=\"#cbd5e1\" font-size=\"11\" text-anchor=\"middle\" transform=\"rotate(-90 18 222)\">Predicted " +
    escape_xml(target_name) +
    "</text>\n",
  )

  // Right Panel: VIP Bar Chart (x: 495..955, y: 80..365)
  let rx0 = 495.0
  let ry0 = 80.0
  let rw = 460.0
  let rh = 285.0
  sb.write_string(
    "<rect x=\"495\" y=\"80\" width=\"460\" height=\"285\" fill=\"#1e293b\" stroke=\"#334155\" stroke-width=\"1\" rx=\"4\"/>\n",
  )
  sb.write_string(
    "<text x=\"725\" y=\"72\" fill=\"#e2e8f0\" font-size=\"12\" text-anchor=\"middle\" font-weight=\"600\">VIP Feature Importance (p=" +
    p.to_string() +
    ", threshold VIP = 1.0)</text>\n",
  )
  let bar_step = rw / p.to_double()
  let bar_w = max_f64(2.0, bar_step * 0.72)
  for j in 0..<p {
    let v = model.vip_scores[j]
    let bh = v / max_vip * rh
    let bx = rx0 + j.to_double() * bar_step + 0.5 * (bar_step - bar_w)
    let by = ry0 + rh - bh
    let fill = if v >= 1.0 { "#f59e0b" } else { "#475569" }
    sb.write_string(
      "<rect x=\"" +
      format_fixed(bx, 2) +
      "\" y=\"" +
      format_fixed(by, 2) +
      "\" width=\"" +
      format_fixed(bar_w, 2) +
      "\" height=\"" +
      format_fixed(bh, 2) +
      "\" fill=\"" +
      fill +
      "\" rx=\"1\"/>\n",
    )
  }
  // VIP = 1.0 horizontal threshold line
  let y_one = ry0 + rh - 1.0 / max_vip * rh
  sb.write_string(
    "<line x1=\"495\" y1=\"" +
    format_fixed(y_one, 2) +
    "\" x2=\"955\" y2=\"" +
    format_fixed(y_one, 2) +
    "\" stroke=\"#f43f5e\" stroke-width=\"1.6\" stroke-dasharray=\"5,4\"/>\n",
  )
  sb.write_string(
    "<text x=\"950\" y=\"" +
    format_fixed(y_one - 5.0, 2) +
    "\" fill=\"#fda4af\" font-size=\"10\" text-anchor=\"end\">VIP = 1.0</text>\n",
  )
  // Sample x-axis labels (first, middle, last)
  let label_first = if feature_names.length() > 0 {
    feature_names[0]
  } else {
    "x_1"
  }
  let label_mid = if feature_names.length() > p / 2 {
    feature_names[p / 2]
  } else {
    "x_" + (p / 2 + 1).to_string()
  }
  let label_last = if feature_names.length() >= p {
    feature_names[p - 1]
  } else {
    "x_" + p.to_string()
  }
  sb.write_string(
    "<text x=\"505\" y=\"382\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"start\">" +
    escape_xml(label_first) +
    "</text>\n",
  )
  sb.write_string(
    "<text x=\"725\" y=\"382\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"middle\">" +
    escape_xml(label_mid) +
    "</text>\n",
  )
  sb.write_string(
    "<text x=\"948\" y=\"382\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">" +
    escape_xml(label_last) +
    "</text>\n",
  )
  sb.write_string(
    "<text x=\"489\" y=\"365\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">0.0</text>\n",
  )
  sb.write_string(
    "<text x=\"489\" y=\"88\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">" +
    format_fixed(max_vip, 2) +
    "</text>\n",
  )
  sb.write_string(
    "<text x=\"725\" y=\"404\" fill=\"#cbd5e1\" font-size=\"11\" text-anchor=\"middle\">Predictor / Spectral Channel (amber: VIP &gt;= 1.0)</text>\n",
  )
  sb.write_string("</svg>\n")
  Ok(sb.to_string())
}

///|
/// Render dual-panel offline **PCA Hotelling T^2 & SPE / Q-Residual Control Charts** SVG
/// with 95% warning and 99% action UCL horizontal lines and automatic fault annotations.
pub fn render_pca_msp_svg(
  model : PcaMspModel,
  monitor : PcaMspMonitorResult,
  sensor_names : Array[String],
  title~ : String = "PCA Multivariate Statistical Process Control (Hotelling T^2 & SPE/Q)",
) -> Result[String, PlsError] {
  let n = monitor.samples.length()
  if n == 0 {
    return Err(
      InvalidDimension("render_pca_msp_svg requires at least one sample"),
    )
  }

  let mut max_t2 = monitor.t2_ucl_99 * 1.15
  let mut max_spe = max_f64(1.0e-3, monitor.spe_ucl_99 * 1.15)
  for s in monitor.samples {
    if s.t2 * 1.12 > max_t2 {
      max_t2 = s.t2 * 1.12
    }
    if s.spe * 1.12 > max_spe {
      max_spe = s.spe * 1.12
    }
  }

  let sb = StringBuilder()
  sb.write_string(
    "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 980 480\" width=\"980\" height=\"480\" font-family=\"system-ui, -apple-system, sans-serif\">\n",
  )
  sb.write_string(
    "<rect width=\"980\" height=\"480\" fill=\"#0f172a\" rx=\"10\"/>\n",
  )
  sb.write_string(
    "<text x=\"24\" y=\"30\" fill=\"#f8fafc\" font-size=\"16\" font-weight=\"700\">" +
    escape_xml(title) +
    "</text>\n",
  )
  sb.write_string(
    "<text x=\"24\" y=\"48\" fill=\"#94a3b8\" font-size=\"12\">PCs=" +
    model.n_components.to_string() +
    " (Explained Var=" +
    format_fixed(model.cumulative_explained_variance * 100.0, 2) +
    "%) | Normal=" +
    monitor.n_normal.to_string() +
    " Warning=" +
    monitor.n_warning.to_string() +
    " Alarm=" +
    monitor.n_alarm.to_string() +
    "</text>\n",
  )

  let px0 = 72.0
  let pw = 878.0
  let ph = 155.0

  // Helper closure inline via two explicit chart sections: Top = Hotelling T^2 (y=75..230), Bottom = SPE (y=280..435)
  let charts = [
    (
      75.0,
      "Hotelling T^2 Statistic",
      max_t2,
      monitor.t2_ucl_95,
      monitor.t2_ucl_99,
      true,
    ),
    (
      280.0,
      "SPE / Q-Residual Statistic (Jackson-Mudholkar)",
      max_spe,
      monitor.spe_ucl_95,
      monitor.spe_ucl_99,
      false,
    ),
  ]

  for ch in charts {
    let (py0, chart_label, ymax, u95, u99, is_t2) = ch
    sb.write_string(
      "<rect x=\"72\" y=\"" +
      format_fixed(py0, 1) +
      "\" width=\"878\" height=\"155\" fill=\"#1e293b\" stroke=\"#334155\" rx=\"4\"/>\n",
    )
    sb.write_string(
      "<text x=\"78\" y=\"" +
      format_fixed(py0 - 7.0, 1) +
      "\" fill=\"#e2e8f0\" font-size=\"12\" font-weight=\"600\">" +
      escape_xml(chart_label) +
      "</text>\n",
    )

    // UCL 95% (amber dashed) and UCL 99% (rose solid)
    let y95 = py0 + ph - clamp_f64(u95 / ymax, 0.0, 1.0) * ph
    let y99 = py0 + ph - clamp_f64(u99 / ymax, 0.0, 1.0) * ph
    sb.write_string(
      "<line x1=\"72\" y1=\"" +
      format_fixed(y95, 2) +
      "\" x2=\"950\" y2=\"" +
      format_fixed(y95, 2) +
      "\" stroke=\"#f59e0b\" stroke-width=\"1.4\" stroke-dasharray=\"6,4\"/>\n",
    )
    sb.write_string(
      "<text x=\"946\" y=\"" +
      format_fixed(y95 - 4.0, 2) +
      "\" fill=\"#fcd34d\" font-size=\"10\" text-anchor=\"end\">UCL 95% = " +
      format_fixed(u95, 2) +
      "</text>\n",
    )
    sb.write_string(
      "<line x1=\"72\" y1=\"" +
      format_fixed(y99, 2) +
      "\" x2=\"950\" y2=\"" +
      format_fixed(y99, 2) +
      "\" stroke=\"#f43f5e\" stroke-width=\"1.6\"/>\n",
    )
    sb.write_string(
      "<text x=\"946\" y=\"" +
      format_fixed(y99 - 4.0, 2) +
      "\" fill=\"#fda4af\" font-size=\"10\" text-anchor=\"end\">UCL 99% = " +
      format_fixed(u99, 2) +
      "</text>\n",
    )

    // Polyline + status colored markers
    let poly = StringBuilder()
    for i in 0..<n {
      let s = monitor.samples[i]
      let val = if is_t2 { s.t2 } else { s.spe }
      let sx = if n == 1 {
        px0 + 0.5 * pw
      } else {
        px0 + 24.0 + i.to_double() / (n - 1).to_double() * (pw - 48.0)
      }
      let sy = py0 + ph - clamp_f64(val / ymax, 0.0, 1.0) * ph
      if i > 0 {
        poly.write_char(' ')
      }
      poly.write_string(format_fixed(sx, 2) + "," + format_fixed(sy, 2))
    }
    sb.write_string(
      "<polyline fill=\"none\" stroke=\"#38bdf8\" stroke-width=\"1.8\" points=\"" +
      poly.to_string() +
      "\"/>\n",
    )
    for i in 0..<n {
      let s = monitor.samples[i]
      let val = if is_t2 { s.t2 } else { s.spe }
      let st = if is_t2 { s.t2_status } else { s.spe_status }
      let sx = if n == 1 {
        px0 + 0.5 * pw
      } else {
        px0 + 24.0 + i.to_double() / (n - 1).to_double() * (pw - 48.0)
      }
      let sy = py0 + ph - clamp_f64(val / ymax, 0.0, 1.0) * ph
      let col = match st {
        Normal => "#22c55e"
        Warning => "#f59e0b"
        Alarm => "#ef4444"
      }
      sb.write_string(
        "<circle cx=\"" +
        format_fixed(sx, 2) +
        "\" cy=\"" +
        format_fixed(sy, 2) +
        "\" r=\"4.5\" fill=\"" +
        col +
        "\" stroke=\"#0f172a\" stroke-width=\"1\"/>\n",
      )
      if st == Alarm {
        let var_idx = if is_t2 {
          s.top_t2_fault_var
        } else {
          s.top_spe_fault_var
        }
        let vname = if var_idx < sensor_names.length() {
          sensor_names[var_idx]
        } else {
          "v" + (var_idx + 1).to_string()
        }
        sb.write_string(
          "<text x=\"" +
          format_fixed(sx, 2) +
          "\" y=\"" +
          format_fixed(max_f64(py0 + 13.0, sy - 8.0), 2) +
          "\" fill=\"#fecdd3\" font-size=\"9\" text-anchor=\"middle\">#" +
          (i + 1).to_string() +
          " (" +
          escape_xml(vname) +
          ")</text>\n",
        )
      }
    }
    sb.write_string(
      "<text x=\"66\" y=\"" +
      format_fixed(py0 + ph, 1) +
      "\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">0.0</text>\n",
    )
    sb.write_string(
      "<text x=\"66\" y=\"" +
      format_fixed(py0 + 10.0, 1) +
      "\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">" +
      format_fixed(ymax, 1) +
      "</text>\n",
    )
  }

  sb.write_string(
    "<text x=\"511\" y=\"462\" fill=\"#cbd5e1\" font-size=\"11\" text-anchor=\"middle\">Monitored Batch / Sample Index (1.." +
    n.to_string() +
    ")</text>\n",
  )
  sb.write_string("</svg>\n")
  Ok(sb.to_string())
}

///|
/// Render dual-column offline SVG comparing FastICA mixed sensor channels (left)
/// against recovered independent sources (right).
pub fn render_fastica_svg(
  x_mixed : Matrix,
  ica : FastIcaModel,
  title~ : String = "FastICA Blind Source Separation: Mixed Channels vs. Recovered Sources",
) -> Result[String, PlsError] {
  if x_mixed.rows != ica.n_samples {
    return Err(InvalidDimension("render_fastica_svg sample count mismatch"))
  }
  let n = x_mixed.rows
  let c_left = if x_mixed.cols < 4 { x_mixed.cols } else { 4 }
  let c_right = if ica.n_components < 4 { ica.n_components } else { 4 }
  let rows_cnt = if c_left > c_right { c_left } else { c_right }
  let h = 95 + rows_cnt * 105
  let colors = ["#38bdf8", "#f59e0b", "#34d399", "#c084fc"]

  let sb = StringBuilder()
  sb.write_string(
    "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 980 " +
    h.to_string() +
    "\" width=\"980\" height=\"" +
    h.to_string() +
    "\" font-family=\"system-ui, -apple-system, sans-serif\">\n",
  )
  sb.write_string(
    "<rect width=\"980\" height=\"" +
    h.to_string() +
    "\" fill=\"#0f172a\" rx=\"10\"/>\n",
  )
  sb.write_string(
    "<text x=\"24\" y=\"30\" fill=\"#f8fafc\" font-size=\"16\" font-weight=\"700\">" +
    escape_xml(title) +
    "</text>\n",
  )
  sb.write_string(
    "<text x=\"24\" y=\"48\" fill=\"#94a3b8\" font-size=\"12\">Algorithm: " +
    escape_xml(ica.algorithm.to_string()) +
    " | Contrast: " +
    escape_xml(ica.contrast.to_string()) +
    " | Samples=" +
    n.to_string() +
    " | Converged=" +
    ica.converged.to_string() +
    " (" +
    ica.n_iter.to_string() +
    " iters)</text>\n",
  )
  sb.write_string(
    "<text x=\"255\" y=\"72\" fill=\"#e2e8f0\" font-size=\"12\" text-anchor=\"middle\" font-weight=\"600\">Observed Mixed Channels X(t)</text>\n",
  )
  sb.write_string(
    "<text x=\"735\" y=\"72\" fill=\"#e2e8f0\" font-size=\"12\" text-anchor=\"middle\" font-weight=\"600\">Recovered Independent Sources S(t)</text>\n",
  )

  let step = if n > 240 { n / 240 } else { 1 }
  for ch in 0..<rows_cnt {
    let py0 = 82.0 + ch.to_double() * 105.0
    let ph = 82.0
    let col = colors[ch % colors.length()]
    if ch < c_left {
      sb.write_string(
        "<rect x=\"35\" y=\"" +
        format_fixed(py0, 1) +
        "\" width=\"440\" height=\"82\" fill=\"#1e293b\" stroke=\"#334155\" rx=\"4\"/>\n",
      )
      let mut mn = x_mixed.data[ch]
      let mut mx = mn
      for t in 0..<n {
        let v = x_mixed.data[t * x_mixed.cols + ch]
        if v < mn {
          mn = v
        }
        if v > mx {
          mx = v
        }
      }
      let sp = max_f64(1.0e-6, mx - mn)
      let pts = StringBuilder()
      let mut first = true
      let mut t = 0
      while t < n {
        let sx = 43.0 +
          t.to_double() / max_f64(1.0, (n - 1).to_double()) * 424.0
        let v = x_mixed.data[t * x_mixed.cols + ch]
        let sy = py0 + ph - 8.0 - (v - mn) / sp * (ph - 16.0)
        if !first {
          pts.write_char(' ')
        }
        first = false
        pts.write_string(format_fixed(sx, 1) + "," + format_fixed(sy, 1))
        t = t + step
      }
      sb.write_string(
        "<polyline fill=\"none\" stroke=\"" +
        col +
        "\" stroke-width=\"1.4\" points=\"" +
        pts.to_string() +
        "\"/>\n",
      )
      sb.write_string(
        "<text x=\"44\" y=\"" +
        format_fixed(py0 + 14.0, 1) +
        "\" fill=\"#cbd5e1\" font-size=\"10\">Mixed Ch " +
        (ch + 1).to_string() +
        "</text>\n",
      )
    }
    if ch < c_right {
      sb.write_string(
        "<rect x=\"515\" y=\"" +
        format_fixed(py0, 1) +
        "\" width=\"440\" height=\"82\" fill=\"#1e293b\" stroke=\"#334155\" rx=\"4\"/>\n",
      )
      let mut mn = ica.sources.data[ch]
      let mut mx = mn
      for t in 0..<n {
        let v = ica.sources.data[t * ica.n_components + ch]
        if v < mn {
          mn = v
        }
        if v > mx {
          mx = v
        }
      }
      let sp = max_f64(1.0e-6, mx - mn)
      let pts = StringBuilder()
      let mut first = true
      let mut t = 0
      while t < n {
        let sx = 523.0 +
          t.to_double() / max_f64(1.0, (n - 1).to_double()) * 424.0
        let v = ica.sources.data[t * ica.n_components + ch]
        let sy = py0 + ph - 8.0 - (v - mn) / sp * (ph - 16.0)
        if !first {
          pts.write_char(' ')
        }
        first = false
        pts.write_string(format_fixed(sx, 1) + "," + format_fixed(sy, 1))
        t = t + step
      }
      sb.write_string(
        "<polyline fill=\"none\" stroke=\"" +
        col +
        "\" stroke-width=\"1.4\" points=\"" +
        pts.to_string() +
        "\"/>\n",
      )
      sb.write_string(
        "<text x=\"524\" y=\"" +
        format_fixed(py0 + 14.0, 1) +
        "\" fill=\"#cbd5e1\" font-size=\"10\">IC " +
        (ch + 1).to_string() +
        "</text>\n",
      )
    }
  }
  sb.write_string("</svg>\n")
  Ok(sb.to_string())
}

///|
/// Render a self-contained single-file offline HTML5 chemometrics audit & diagnostics report
/// embedding PLS calibration/VIP SVG, PCA Hotelling T^2 & SPE control charts, FastICA waveform SVG,
/// cross-validation table, fault breakdown, and SHA-256 audit certificates (zero external CDN assets).
pub fn render_chemometrics_html_report(
  pls_model : PlsModel,
  pls_y_true : Matrix,
  pls_y_pred : Matrix,
  pls_feature_names : Array[String],
  pls_cv : PlsCvResult,
  pls_cert : PlsAuditCertificate,
  pca_model : PcaMspModel,
  pca_mon : PcaMspMonitorResult,
  pca_sensor_names : Array[String],
  pca_cert : PcaMspAuditCertificate,
  ica_mixed : Matrix,
  ica_model : FastIcaModel,
  ica_cert : FastIcaAuditCertificate,
  title~ : String = "MoonBit PLS Chemometrics & Process Monitoring Audit Report",
) -> Result[String, PlsError] {
  let svg_pls = match
    render_pls_svg(
      pls_model,
      pls_y_true,
      pls_y_pred,
      pls_feature_names,
      cv_opt=Some(pls_cv),
    ) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let svg_pca = match render_pca_msp_svg(pca_model, pca_mon, pca_sensor_names) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let svg_ica = match render_fastica_svg(ica_mixed, ica_model) {
    Ok(s) => s
    Err(e) => return Err(e)
  }

  let all_ok = pls_cert.certified && pca_cert.certified && ica_cert.certified
  let badge_cls = if all_ok { "badge-pass" } else { "badge-fail" }
  let badge_txt = if all_ok {
    "ALL CERTIFICATES CERTIFIED"
  } else {
    "AUDIT FAILED"
  }

  let sb = StringBuilder()
  sb.write_string(
    "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\"/>\n",
  )
  sb.write_string("<title>" + escape_xml(title) + "</title>\n")
  sb.write_string(
    "<style>body{margin:0;padding:24px;background:#020617;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;line-height:1.5}.wrap{max-width:1040px;margin:0 auto}h1,h2{color:#f8fafc}.card{background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:18px;margin-bottom:20px}.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:14px 0}.kpi{background:#1e293b;border-radius:8px;padding:12px}.kpi .lbl{font-size:11px;color:#94a3b8;text-transform:uppercase}.kpi .val{font-size:20px;font-weight:700;color:#38bdf8}.badge-pass{display:inline-block;padding:4px 12px;border-radius:999px;background:#14532d;color:#86efac;font-weight:700;font-size:12px}.badge-fail{display:inline-block;padding:4px 12px;border-radius:999px;background:#7f1d1d;color:#fca5a5;font-weight:700;font-size:12px}table{width:100%;border-collapse:collapse;font-size:13px;margin-top:10px}th,td{padding:8px 10px;border-bottom:1px solid #1e293b;text-align:left}th{color:#94a3b8;background:#1e293b}code{color:#fcd34d;font-size:12px}.svg-box{overflow-x:auto;margin-top:12px}</style>\n</head>\n<body>\n<div class=\"wrap\">\n",
  )
  sb.write_string("<h1>" + escape_xml(title) + "</h1>\n")
  sb.write_string(
    "<p><span class=\"" + badge_cls + "\">" + badge_txt + "</span></p>\n",
  )

  // Section 1: PLS Calibration & CV
  sb.write_string(
    "<div class=\"card\">\n<h2>1. Partial Least Squares Calibration &amp; Cross-Validation</h2>\n<div class=\"kpis\">\n",
  )
  sb.write_string(
    "<div class=\"kpi\"><div class=\"lbl\">Algorithm / Components</div><div class=\"val\">" +
    escape_xml(pls_model.algorithm.to_string()) +
    " (A=" +
    pls_model.n_components.to_string() +
    ")</div></div>\n",
  )
  sb.write_string(
    "<div class=\"kpi\"><div class=\"lbl\">R2_Y / RMSEC</div><div class=\"val\">" +
    format_fixed(pls_model.r2_y, 4) +
    " / " +
    format_fixed(pls_model.rmsec, 4) +
    "</div></div>\n",
  )
  sb.write_string(
    "<div class=\"kpi\"><div class=\"lbl\">Best CV Q2 (A*=" +
    pls_cv.best_n_components.to_string() +
    ")</div><div class=\"val\">" +
    format_fixed(pls_cv.best_q2, 4) +
    "</div></div>\n",
  )
  sb.write_string(
    "<div class=\"kpi\"><div class=\"lbl\">Score Ortho Err</div><div class=\"val\">" +
    pls_cert.score_ortho_err.to_string() +
    "</div></div>\n",
  )
  sb.write_string(
    "</div>\n<p>Certificate SHA-256: <code>" +
    escape_xml(pls_cert.fingerprint_sha256) +
    "</code></p>\n",
  )
  sb.write_string("<div class=\"svg-box\">" + svg_pls + "</div>\n")
  sb.write_string(
    "<table><thead><tr><th>Components (A)</th><th>PRESS</th><th>RMSEP</th><th>Q^2</th></tr></thead><tbody>\n",
  )
  for m_entry in pls_cv.metrics {
    let star = if m_entry.n_components == pls_cv.best_n_components {
      " *"
    } else {
      ""
    }
    sb.write_string(
      "<tr><td>" +
      m_entry.n_components.to_string() +
      star +
      "</td><td>" +
      format_fixed(m_entry.press, 4) +
      "</td><td>" +
      format_fixed(m_entry.rmsep, 4) +
      "</td><td>" +
      format_fixed(m_entry.q2, 4) +
      "</td></tr>\n",
    )
  }
  sb.write_string("</tbody></table>\n</div>\n")

  // Section 2: PCA-MSP Control Charts
  sb.write_string(
    "<div class=\"card\">\n<h2>2. PCA Multivariate Statistical Process Monitoring</h2>\n<div class=\"kpis\">\n",
  )
  sb.write_string(
    "<div class=\"kpi\"><div class=\"lbl\">Hotelling T2 UCL (95/99%)</div><div class=\"val\">" +
    format_fixed(pca_mon.t2_ucl_95, 2) +
    " / " +
    format_fixed(pca_mon.t2_ucl_99, 2) +
    "</div></div>\n",
  )
  sb.write_string(
    "<div class=\"kpi\"><div class=\"lbl\">SPE UCL (95/99%)</div><div class=\"val\">" +
    format_fixed(pca_mon.spe_ucl_95, 2) +
    " / " +
    format_fixed(pca_mon.spe_ucl_99, 2) +
    "</div></div>\n",
  )
  sb.write_string(
    "<div class=\"kpi\"><div class=\"lbl\">Monitored Alarms</div><div class=\"val\">" +
    pca_mon.n_alarm.to_string() +
    " / " +
    pca_mon.samples.length().to_string() +
    "</div></div>\n",
  )
  sb.write_string(
    "<div class=\"kpi\"><div class=\"lbl\">Variance Decomp Err</div><div class=\"val\">" +
    pca_cert.variance_decomp_err.to_string() +
    "</div></div>\n",
  )
  sb.write_string(
    "</div>\n<p>Certificate SHA-256: <code>" +
    escape_xml(pca_cert.fingerprint_sha256) +
    "</code></p>\n",
  )
  sb.write_string("<div class=\"svg-box\">" + svg_pca + "</div>\n")
  sb.write_string(
    "<table><thead><tr><th>Batch</th><th>T^2</th><th>SPE/Q</th><th>Status</th><th>Top T^2 Var</th><th>Top SPE Var</th></tr></thead><tbody>\n",
  )
  for s in pca_mon.samples {
    let t2v = if s.top_t2_fault_var < pca_sensor_names.length() {
      pca_sensor_names[s.top_t2_fault_var]
    } else {
      "v" + (s.top_t2_fault_var + 1).to_string()
    }
    let spev = if s.top_spe_fault_var < pca_sensor_names.length() {
      pca_sensor_names[s.top_spe_fault_var]
    } else {
      "v" + (s.top_spe_fault_var + 1).to_string()
    }
    sb.write_string(
      "<tr><td>#" +
      (s.sample_index + 1).to_string() +
      "</td><td>" +
      format_fixed(s.t2, 3) +
      "</td><td>" +
      format_fixed(s.spe, 3) +
      "</td><td>" +
      escape_xml(s.overall_status.to_string()) +
      "</td><td>" +
      escape_xml(t2v) +
      "</td><td>" +
      escape_xml(spev) +
      "</td></tr>\n",
    )
  }
  sb.write_string("</tbody></table>\n</div>\n")

  // Section 3: FastICA Blind Source Separation
  sb.write_string(
    "<div class=\"card\">\n<h2>3. FastICA Blind Source Separation</h2>\n<div class=\"kpis\">\n",
  )
  sb.write_string(
    "<div class=\"kpi\"><div class=\"lbl\">Whitening Cov Err</div><div class=\"val\">" +
    ica_cert.whitening_cov_err.to_string() +
    "</div></div>\n",
  )
  sb.write_string(
    "<div class=\"kpi\"><div class=\"lbl\">Unmixing Ortho Err</div><div class=\"val\">" +
    ica_cert.unmixing_ortho_err.to_string() +
    "</div></div>\n",
  )
  sb.write_string(
    "<div class=\"kpi\"><div class=\"lbl\">Reconstruction Err</div><div class=\"val\">" +
    ica_cert.reconstruction_err.to_string() +
    "</div></div>\n",
  )
  sb.write_string(
    "<div class=\"kpi\"><div class=\"lbl\">Iterations / Converged</div><div class=\"val\">" +
    ica_cert.n_iter.to_string() +
    " / " +
    ica_cert.converged.to_string() +
    "</div></div>\n",
  )
  sb.write_string(
    "</div>\n<p>Certificate SHA-256: <code>" +
    escape_xml(ica_cert.fingerprint_sha256) +
    "</code></p>\n",
  )
  sb.write_string("<div class=\"svg-box\">" + svg_ica + "</div>\n</div>\n")

  sb.write_string("</div>\n</body>\n</html>\n")
  Ok(sb.to_string())
}

///|
/// Render an offline XML-escaped Wiklund et al. (2008) **OPLS S-Plot SVG**
/// (`s_plot_cov` vs `s_plot_corr` in `[-1, 1]`), highlighting candidate biomarkers
/// with `|p_corr| >= 0.70` in the upper-right and lower-left wings.
pub fn render_opls_splot_svg(
  model : OplsModel,
  feature_names : Array[String],
  title~ : String = "OPLS S-Plot: Predictive Covariance p(cov) vs. Correlation p(corr)",
) -> Result[String, PlsError] {
  let p = model.n_features
  if p <= 0 || model.s_plot_cov.length() != p || model.s_plot_corr.length() != p {
    return Err(
      InvalidDimension("render_opls_splot_svg invalid OPLS S-Plot vectors"),
    )
  }
  let mut max_abs_cov = 1.0e-6
  for v in model.s_plot_cov {
    let av = abs_f64(v)
    if av > max_abs_cov {
      max_abs_cov = av
    }
  }
  let cov_lim = max_abs_cov * 1.15
  let px0 = 86.0
  let py0 = 82.0
  let pw = 760.0
  let ph = 350.0
  let cx_mid = px0 + pw * 0.5
  let cy_mid = py0 + ph * 0.5

  let sb = StringBuilder()
  sb.write_string(
    "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 920 500\" width=\"920\" height=\"500\" font-family=\"system-ui, -apple-system, sans-serif\">\n",
  )
  sb.write_string(
    "<rect width=\"920\" height=\"500\" fill=\"#0f172a\" rx=\"10\"/>\n",
  )
  sb.write_string(
    "<text x=\"24\" y=\"30\" fill=\"#f8fafc\" font-size=\"16\" font-weight=\"700\">" +
    escape_xml(title) +
    "</text>\n",
  )
  sb.write_string(
    "<text x=\"24\" y=\"50\" fill=\"#94a3b8\" font-size=\"12\">OPLS (1 + " +
    model.n_ortho.to_string() +
    " ortho) | R^2_X(pred)=" +
    format_fixed(model.r2_x_predictive, 4) +
    " | R^2_X(ortho)=" +
    format_fixed(model.r2_x_orthogonal, 4) +
    " | R^2_Y=" +
    format_fixed(model.r2_y, 4) +
    " | RMSEC=" +
    format_fixed(model.rmsec, 4) +
    "</text>\n",
  )
  sb.write_string(
    "<rect x=\"" +
    format_fixed(px0, 1) +
    "\" y=\"" +
    format_fixed(py0, 1) +
    "\" width=\"" +
    format_fixed(pw, 1) +
    "\" height=\"" +
    format_fixed(ph, 1) +
    "\" fill=\"#1e293b\" stroke=\"#334155\" rx=\"6\"/>\n",
  )
  // Zero axes
  sb.write_string(
    "<line x1=\"" +
    format_fixed(cx_mid, 1) +
    "\" y1=\"" +
    format_fixed(py0, 1) +
    "\" x2=\"" +
    format_fixed(cx_mid, 1) +
    "\" y2=\"" +
    format_fixed(py0 + ph, 1) +
    "\" stroke=\"#475569\" stroke-dasharray=\"4,4\"/>\n",
  )
  sb.write_string(
    "<line x1=\"" +
    format_fixed(px0, 1) +
    "\" y1=\"" +
    format_fixed(cy_mid, 1) +
    "\" x2=\"" +
    format_fixed(px0 + pw, 1) +
    "\" y2=\"" +
    format_fixed(cy_mid, 1) +
    "\" stroke=\"#475569\" stroke-dasharray=\"4,4\"/>\n",
  )
  // Threshold lines at p_corr = +/- 0.70
  let y_hi = py0 + (1.0 - 0.70) * 0.5 * ph
  let y_lo = py0 + (1.0 + 0.70) * 0.5 * ph
  sb.write_string(
    "<line x1=\"" +
    format_fixed(px0, 1) +
    "\" y1=\"" +
    format_fixed(y_hi, 1) +
    "\" x2=\"" +
    format_fixed(px0 + pw, 1) +
    "\" y2=\"" +
    format_fixed(y_hi, 1) +
    "\" stroke=\"#f59e0b\" stroke-dasharray=\"3,3\" stroke-opacity=\"0.6\"/>\n",
  )
  sb.write_string(
    "<line x1=\"" +
    format_fixed(px0, 1) +
    "\" y1=\"" +
    format_fixed(y_lo, 1) +
    "\" x2=\"" +
    format_fixed(px0 + pw, 1) +
    "\" y2=\"" +
    format_fixed(y_lo, 1) +
    "\" stroke=\"#f59e0b\" stroke-dasharray=\"3,3\" stroke-opacity=\"0.6\"/>\n",
  )

  for j in 0..<p {
    let cov = model.s_plot_cov[j]
    let corr = clamp_f64(model.s_plot_corr[j], -1.0, 1.0)
    let sx = px0 + (cov + cov_lim) / (2.0 * cov_lim) * pw
    let sy = py0 + (1.0 - corr) * 0.5 * ph
    let is_biomarker = abs_f64(corr) >= 0.70
    let fill = if is_biomarker {
      if corr > 0.0 {
        "#34d399"
      } else {
        "#f43f5e"
      }
    } else {
      "#64748b"
    }
    let rad = if is_biomarker { "5.5" } else { "3.5" }
    sb.write_string(
      "<circle cx=\"" +
      format_fixed(sx, 2) +
      "\" cy=\"" +
      format_fixed(sy, 2) +
      "\" r=\"" +
      rad +
      "\" fill=\"" +
      fill +
      "\" stroke=\"#0f172a\" stroke-width=\"1\"/>\n",
    )
    if is_biomarker {
      let fname = if j < feature_names.length() {
        feature_names[j]
      } else {
        "x_" + (j + 1).to_string()
      }
      sb.write_string(
        "<text x=\"" +
        format_fixed(sx + 8.0, 1) +
        "\" y=\"" +
        format_fixed(sy + 3.0, 1) +
        "\" fill=\"#e2e8f0\" font-size=\"10\">" +
        escape_xml(fname) +
        "</text>\n",
      )
    }
  }
  sb.write_string(
    "<text x=\"" +
    format_fixed(cx_mid, 1) +
    "\" y=\"462\" fill=\"#cbd5e1\" font-size=\"12\" text-anchor=\"middle\">Predictive Covariance p(cov) [-" +
    format_fixed(cov_lim, 2) +
    ", +" +
    format_fixed(cov_lim, 2) +
    "]</text>\n",
  )
  sb.write_string(
    "<text x=\"76\" y=\"" +
    format_fixed(py0 + 10.0, 1) +
    "\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">+1.0</text>\n",
  )
  sb.write_string(
    "<text x=\"76\" y=\"" +
    format_fixed(cy_mid + 4.0, 1) +
    "\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">0.0</text>\n",
  )
  sb.write_string(
    "<text x=\"76\" y=\"" +
    format_fixed(py0 + ph, 1) +
    "\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">-1.0</text>\n",
  )
  sb.write_string("</svg>\n")
  Ok(sb.to_string())
}
