///|
/// Ground-truth bundle for the FastICA cocktail-party blind source separation benchmark.
#derive(Debug, Eq, ToJson)
pub(all) struct IcaBenchmarkBundle {
  mixed : DatasetTable
  true_sources : Matrix
  true_mixing : Matrix
}

///|
/// Ground-truth bundle for the Industrial Chemical Reactor PCA-MSP monitoring benchmark.
#derive(Debug, Eq, ToJson)
pub(all) struct ReactorMspBundle {
  train : DatasetTable
  monitor : DatasetTable
  /// Expected fault description per monitored batch (`"normal"`, `"load_shift_t2"`, `"sensor_fault_spe"`).
  expected_labels : Array[String]
}

///|
/// Built-in Tier-1 synthetic **Wide NIR Spectral Calibration** dataset (`n = 28, p = 40, m = 2`, `p > n`).
/// 40 wavelengths from `1100 nm` to `2465 nm` (`35 nm` step), measuring Moisture (`y_moisture`, g/L)
/// and Protein (`y_protein`, g/L) with 3 overlapping Gaussian spectral bands + collinear baseline scatter
/// + small deterministic measurement noise. Demonstrates why OLS fails (`p > n`) while SIMPLS/NIPALS
/// extracts 3 latent components with `Q^2 > 0.98` and VIP scores `> 1.0` recover the true absorption bands.
pub fn nir_wide_calibration_dataset() -> DatasetTable {
  let n = 28
  let p = 40
  let m = 2
  let rng = SplitMix64::new(2026122801UL)

  let x_names : Array[String] = []
  let lambdas = Array::make(p, 0.0)
  for j in 0..<p {
    let wl = 1100 + j * 35
    lambdas[j] = wl.to_double()
    x_names.push("wl_" + wl.to_string() + "nm")
  }
  let y_names = ["y_moisture", "y_protein"]
  let sample_ids : Array[String] = []

  // Three physical Gaussian spectral profiles (moisture ~1450nm & 1940nm, protein ~2180nm, interferent ~1680nm)
  let spec_m = Array::make(p, 0.0)
  let spec_p = Array::make(p, 0.0)
  let spec_i = Array::make(p, 0.0)
  let spec_base = Array::make(p, 0.0)
  for j in 0..<p {
    let wl = lambdas[j]
    let d1 = (wl - 1450.0) / 85.0
    let d2 = (wl - 1940.0) / 95.0
    spec_m[j] = 0.85 * @math.exp(-0.5 * d1 * d1) +
      1.15 * @math.exp(-0.5 * d2 * d2)
    let dp1 = (wl - 2180.0) / 90.0
    let dp2 = (wl - 1510.0) / 70.0
    spec_p[j] = 1.05 * @math.exp(-0.5 * dp1 * dp1) +
      0.45 * @math.exp(-0.5 * dp2 * dp2)
    let di = (wl - 1700.0) / 110.0
    spec_i[j] = 0.70 * @math.exp(-0.5 * di * di)
    spec_base[j] = 0.12 + 0.08 * (wl - 1100.0) / 1365.0
  }

  let x_data = Array::make(n * p, 0.0)
  let y_data = Array::make(n * m, 0.0)
  for i in 0..<n {
    sample_ids.push("NIR_" + (i + 1).to_string())
    // Latent concentrations (g/L)
    let c_moist = 8.0 + 14.0 * rng.next_uniform()
    let c_prot = 4.0 + 10.0 * rng.next_uniform()
    let c_interf = 2.0 + 8.0 * rng.next_uniform()
    let scatter = 0.85 + 0.30 * rng.next_uniform()
    let y_moist = c_moist + 0.25 * rng.next_gaussian()
    let y_prot = c_prot + 0.20 * rng.next_gaussian()
    y_data[i * m + 0] = y_moist
    y_data[i * m + 1] = y_prot
    for j in 0..<p {
      let abs_val = 0.045 * c_moist * spec_m[j] +
        0.055 * c_prot * spec_p[j] +
        0.035 * c_interf * spec_i[j] +
        scatter * spec_base[j] +
        0.005 * rng.next_gaussian()
      x_data[i * p + j] = abs_val
    }
  }

  {
    x: { rows: n, cols: p, data: x_data, },
    y: Some({ rows: n, cols: m, data: y_data, }),
    x_names,
    y_names,
    sample_ids,
    x_unit: "ABS",
    y_unit: "G_L",
    x_unit_scale: 1.0,
    y_unit_scale: 1.0,
  }
}

///|
/// Built-in Tier-1 synthetic **Single-Response PLS1** benchmark (`n = 24, p = 12, m = 1`)
/// with 3 latent factors and strong collinearity across 12 predictors.
/// Used to certify exact `PLS1` SIMPLS-vs-NIPALS coefficient equivalence (`< 1e-11`)
/// and physical unit-scaling invariance.
pub fn pls1_single_response_dataset() -> DatasetTable {
  let n = 24
  let p = 12
  let rng = SplitMix64::new(2026122802UL)
  let x_names = Array::makei(p, fn(j) { "band_" + (j + 1).to_string() })
  let y_names = ["y_conc"]
  let sample_ids = Array::makei(n, fn(i) { "CAL_" + (i + 1).to_string() })

  // Fixed loadings from 3 latent factors into 12 correlated predictors
  let l1 = [0.9, 0.85, 0.8, 0.65, 0.2, 0.1, -0.05, 0.0, 0.15, 0.1, -0.1, 0.05]
  let l2 = [
    0.1, -0.05, 0.15, 0.25, 0.88, 0.92, 0.82, 0.6, -0.1, 0.05, 0.12, -0.08,
  ]
  let l3 = [-0.05, 0.08, -0.1, 0.1, 0.05, -0.1, 0.15, 0.2, 0.85, 0.9, 0.78, 0.7]

  let x_data = Array::make(n * p, 0.0)
  let y_data = Array::make(n, 0.0)
  for i in 0..<n {
    let f1 = 2.0 * rng.next_gaussian()
    let f2 = 1.6 * rng.next_gaussian()
    let f3 = 1.2 * rng.next_gaussian()
    for j in 0..<p {
      x_data[i * p + j] = 1.5 +
        l1[j] * f1 +
        l2[j] * f2 +
        l3[j] * f3 +
        0.04 * rng.next_gaussian()
    }
    y_data[i] = 25.0 +
      4.2 * f1 -
      2.8 * f2 +
      1.5 * f3 +
      0.08 * rng.next_gaussian()
  }

  {
    x: { rows: n, cols: p, data: x_data, },
    y: Some({ rows: n, cols: 1, data: y_data, }),
    x_names,
    y_names,
    sample_ids,
    x_unit: "ABS",
    y_unit: "G_L",
    x_unit_scale: 1.0,
    y_unit_scale: 1.0,
  }
}

///|
/// Built-in Tier-1 synthetic **Cocktail-Party / ECG Biosignal FastICA** benchmark (`n = 600, p = 3`).
/// Three independent non-Gaussian waveforms (5-cycle sinusoid, 7-cycle asymmetric sawtooth,
/// and 11-cycle super-Gaussian biphasic ECG-like spike train) mixed linearly through a known
/// invertible `3 x 3` mixing matrix `A_true`. Both Parallel and Deflationary FastICA recover
/// all 3 sources with Amari error `< 0.02` and correlation `> 0.999`.
pub fn cocktail_party_ica_dataset() -> IcaBenchmarkBundle {
  let n = 600
  let c = 3
  let s_data = Array::make(n * c, 0.0)
  for t in 0..<n {
    let u = t.to_double() / n.to_double()
    // Source 0: 5-cycle sinusoid (sub-Gaussian, kurtosis ~ -1.5)
    let s0 = @math.sin(2.0 * PI * 5.0 * u)
    // Source 1: 7-cycle asymmetric sawtooth ramp (kurtosis ~ -1.2)
    let ph1 = 7.0 * u + 0.13 - (7.0 * u + 0.13).floor()
    let s1 = 2.0 * ph1 - 1.0
    // Source 2: 11-cycle biphasic ECG QRS-like spike train (super-Gaussian, kurtosis ~ +2.3)
    let ph2 = 11.0 * u + 0.37 - (11.0 * u + 0.37).floor()
    let d_r = (ph2 - 0.5) / 0.08
    let d_s = (ph2 - 0.62) / 0.04
    let s2 = @math.exp(-d_r * d_r) - 0.5 * @math.exp(-d_s * d_s)
    s_data[t * c + 0] = s0
    s_data[t * c + 1] = s1
    s_data[t * c + 2] = s2
  }
  // Standardize each ground-truth source to zero mean and unit variance
  let n_f = n.to_double()
  for j in 0..<c {
    let mut mu = 0.0
    for t in 0..<n {
      mu = mu + s_data[t * c + j]
    }
    mu = mu / n_f
    let mut ss = 0.0
    for t in 0..<n {
      let d = s_data[t * c + j] - mu
      s_data[t * c + j] = d
      ss = ss + d * d
    }
    let sd = (ss / n_f).sqrt()
    for t in 0..<n {
      s_data[t * c + j] = s_data[t * c + j] / sd
    }
  }
  let true_sources : Matrix = { rows: n, cols: c, data: s_data, }
  // Known invertible 3 x 3 mixing matrix A_true
  let true_mixing : Matrix = {
    rows: 3,
    cols: 3,
    data: [1.0, 0.6, 0.35, 0.45, 1.1, 0.5, -0.35, 0.55, 1.2],
  }
  let x_data = Array::make(n * c, 0.0)
  for t in 0..<n {
    for ch in 0..<c {
      let mut acc = 0.0
      for k in 0..<c {
        acc = acc + true_sources.data[t * c + k] * true_mixing.data[ch * c + k]
      }
      x_data[t * c + ch] = acc
    }
  }
  let mixed : DatasetTable = {
    x: { rows: n, cols: c, data: x_data, },
    y: None,
    x_names: ["mic_1", "mic_2", "mic_3"],
    y_names: [],
    sample_ids: Array::makei(n, fn(t) { "T" + (t + 1).to_string() }),
    x_unit: "V",
    y_unit: "UNITLESS",
    x_unit_scale: 1.0,
    y_unit_scale: 1.0,
  }
  { mixed, true_sources, true_mixing, }
}

///|
/// Built-in Tier-1 synthetic **Industrial Chemical Reactor PCA-MSP** benchmark
/// (`n_train = 40, n_monitor = 12, p = 8 sensors`).
/// 8 correlated process sensors driven by 3 normal operating latent modes.
/// Monitoring set contains:
/// - Batches 1..6: normal operating batches (inside 95% UCLs)
/// - Batches 7..9: strong throughput/thermal load shifts along normal modes (Hotelling `T^2 > UCL_99`)
/// - Batches 10..12: broken sensor bias / correlation fault on Sensor #6 (`catalyst_conc`) and #8 (`cooling_valve`), triggering `SPE > UCL_99` with Westerhuis contribution pinpointing the exact faulty sensor!
pub fn reactor_msp_dataset() -> ReactorMspBundle {
  let n_train = 40
  let n_mon = 12
  let p = 8
  let rng = SplitMix64::new(2026122804UL)

  let sensor_names = [
    "reactor_temp", "jacket_temp", "pressure", "feed_flow", "stirrer_torque", "catalyst_conc",
    "ph_probe", "cooling_valve",
  ]
  let baseline = [350.0, 310.0, 5.2, 120.0, 48.0, 2.5, 6.8, 52.0]
  // 3 normal operating latent mode loading vectors (8 sensors)
  let m1 = [4.2, 3.8, 0.35, 8.5, 2.4, 0.12, -0.08, 6.2]
  let m2 = [1.5, -2.2, 0.28, -4.0, 3.6, 0.22, 0.14, -3.5]
  let m3 = [-0.9, 1.1, -0.18, 2.2, -1.5, 0.18, 0.25, 1.9]
  let noise_sd = [0.22, 0.20, 0.025, 0.45, 0.18, 0.015, 0.014, 0.35]

  let train_data = Array::make(n_train * p, 0.0)
  for i in 0..<n_train {
    let z1 = rng.next_gaussian()
    let z2 = rng.next_gaussian()
    let z3 = rng.next_gaussian()
    for j in 0..<p {
      train_data[i * p + j] = baseline[j] +
        m1[j] * z1 +
        m2[j] * z2 +
        m3[j] * z3 +
        noise_sd[j] * rng.next_gaussian()
    }
  }

  let mon_data = Array::make(n_mon * p, 0.0)
  let labels : Array[String] = []
  for i in 0..<n_mon {
    let (z1, z2, z3, lbl) = if i < 6 {
      (
        0.55 * rng.next_gaussian(),
        0.55 * rng.next_gaussian(),
        0.55 * rng.next_gaussian(),
        "normal",
      )
    } else if i < 9 {
      // Load/operating-point shift along normal subspace -> Hotelling T^2 alarm
      (3.6 + 0.3 * (i - 6).to_double(), -2.9, 2.2, "load_shift_t2")
    } else {
      // Normal latent state + correlation-breaking sensor fault -> SPE/Q-residual alarm
      (0.4, -0.3, 0.2, "sensor_fault_spe")
    }
    labels.push(lbl)
    for j in 0..<p {
      mon_data[i * p + j] = baseline[j] +
        m1[j] * z1 +
        m2[j] * z2 +
        m3[j] * z3 +
        noise_sd[j] * rng.next_gaussian()
    }
    if i == 9 {
      // Fault on sensor index 5 (catalyst_conc)
      mon_data[i * p + 5] = mon_data[i * p + 5] + 0.95
    } else if i == 10 {
      // Fault on sensor index 7 (cooling_valve)
      mon_data[i * p + 7] = mon_data[i * p + 7] + 22.0
    } else if i == 11 {
      // Fault on sensor index 5 (catalyst_conc)
      mon_data[i * p + 5] = mon_data[i * p + 5] - 1.15
    }
  }

  let train : DatasetTable = {
    x: { rows: n_train, cols: p, data: train_data, },
    y: None,
    x_names: sensor_names,
    y_names: [],
    sample_ids: Array::makei(n_train, fn(i) { "TR_" + (i + 1).to_string() }),
    x_unit: "UNITLESS",
    y_unit: "UNITLESS",
    x_unit_scale: 1.0,
    y_unit_scale: 1.0,
  }
  let monitor : DatasetTable = {
    x: { rows: n_mon, cols: p, data: mon_data, },
    y: None,
    x_names: sensor_names,
    y_names: [],
    sample_ids: Array::makei(n_mon, fn(i) { "MON_" + (i + 1).to_string() }),
    x_unit: "UNITLESS",
    y_unit: "UNITLESS",
    x_unit_scale: 1.0,
    y_unit_scale: 1.0,
  }
  { train, monitor, expected_labels: labels, }
}

///|
/// Built-in Tier-1 synthetic **Multi-Analyte 3-Response NIR Spectral Calibration (`PLS2`)**
/// dataset (`n = 36, p = 32, m = 3`: `y_moisture`, `y_protein`, `y_fat` in `G_L`, `# X_UNIT: ABS`).
/// Models overlapping NIR absorption bands (`1200-2440 nm`) for moisture (`1450/1940 nm`),
/// protein (`1510/2180 nm`), and lipid/fat (`1725/2310 nm`) plus multiplicative baseline scatter.
pub fn nir_multi_analyte_3y_dataset() -> DatasetTable {
  let n = 36
  let p = 32
  let m = 3
  let rng = SplitMix64::new(2026122805UL)

  let x_names : Array[String] = []
  let wls = Array::make(p, 0.0)
  for j in 0..<p {
    let wl = 1200 + j * 40
    wls[j] = wl.to_double()
    x_names.push("wl_" + wl.to_string() + "nm")
  }
  let y_names = ["y_moisture", "y_protein", "y_fat"]
  let sample_ids = Array::makei(n, fn(i) { "MA_" + (i + 1).to_string() })

  let sp_m = Array::make(p, 0.0)
  let sp_p = Array::make(p, 0.0)
  let sp_f = Array::make(p, 0.0)
  let sp_b = Array::make(p, 0.0)
  for j in 0..<p {
    let wl = wls[j]
    let dm1 = (wl - 1450.0) / 80.0
    let dm2 = (wl - 1940.0) / 90.0
    sp_m[j] = 0.85 * @math.exp(-0.5 * dm1 * dm1) +
      1.2 * @math.exp(-0.5 * dm2 * dm2)
    let dp1 = (wl - 1510.0) / 70.0
    let dp2 = (wl - 2180.0) / 85.0
    sp_p[j] = 0.55 * @math.exp(-0.5 * dp1 * dp1) +
      1.1 * @math.exp(-0.5 * dp2 * dp2)
    let df1 = (wl - 1725.0) / 75.0
    let df2 = (wl - 2310.0) / 80.0
    sp_f[j] = 0.95 * @math.exp(-0.5 * df1 * df1) +
      1.05 * @math.exp(-0.5 * df2 * df2)
    sp_b[j] = 0.10 + 0.07 * (wl - 1200.0) / 1240.0
  }

  let x_data = Array::make(n * p, 0.0)
  let y_data = Array::make(n * m, 0.0)
  for i in 0..<n {
    let cm = 6.0 + 16.0 * rng.next_uniform()
    let cp = 5.0 + 12.0 * rng.next_uniform()
    let cf = 2.0 + 9.0 * rng.next_uniform()
    let sc = 0.85 + 0.30 * rng.next_uniform()
    y_data[i * m + 0] = cm + 0.18 * rng.next_gaussian()
    y_data[i * m + 1] = cp + 0.15 * rng.next_gaussian()
    y_data[i * m + 2] = cf + 0.12 * rng.next_gaussian()
    for j in 0..<p {
      x_data[i * p + j] = 0.04 * cm * sp_m[j] +
        0.045 * cp * sp_p[j] +
        0.05 * cf * sp_f[j] +
        sc * sp_b[j] +
        0.004 * rng.next_gaussian()
    }
  }
  {
    x: { rows: n, cols: p, data: x_data, },
    y: Some({ rows: n, cols: m, data: y_data, }),
    x_names,
    y_names,
    sample_ids,
    x_unit: "ABS",
    y_unit: "G_L",
    x_unit_scale: 1.0,
    y_unit_scale: 1.0,
  }
}

///|
/// Built-in Tier-1 synthetic **3-Class Spectral Cultivar Classification (`PLS-DA`)**
/// dataset (`n = 36` = 12 samples x 3 cultivars `Arabica`, `Robusta`, `Liberica`, `p = 18` NIR bands).
pub fn spectral_cultivars_plsda_dataset() -> LabeledDatasetTable {
  let n_per = 12
  let n = n_per * 3
  let p = 18
  let rng = SplitMix64::new(2026122806UL)

  let x_names = Array::makei(p, fn(j) {
    "wl_" + (1300 + j * 60).to_string() + "nm"
  })
  let class_names = ["Arabica", "Robusta", "Liberica"]
  let centers_a = [1480.0, 1740.0, 2140.0]
  let centers_b = [1540.0, 1920.0, 2240.0]
  let centers_c = [1640.0, 2020.0, 2320.0]

  let x_data = Array::make(n * p, 0.0)
  let labels : Array[String] = []
  let sample_ids : Array[String] = []

  for c in 0..<3 {
    let peaks = if c == 0 {
      centers_a
    } else if c == 1 {
      centers_b
    } else {
      centers_c
    }
    for rep in 0..<n_per {
      let row = c * n_per + rep
      labels.push(class_names[c])
      sample_ids.push("CV_" + (row + 1).to_string())
      let amp1 = 0.85 + 0.25 * rng.next_uniform()
      let amp2 = 0.75 + 0.25 * rng.next_uniform()
      let amp3 = 0.80 + 0.25 * rng.next_uniform()
      let base_off = 0.12 + 0.05 * rng.next_uniform()
      for j in 0..<p {
        let wl = (1300 + j * 60).to_double()
        let g1 = @math.exp(
          -0.5 * ((wl - peaks[0]) / 110.0) * ((wl - peaks[0]) / 110.0),
        )
        let g2 = @math.exp(
          -0.5 * ((wl - peaks[1]) / 120.0) * ((wl - peaks[1]) / 120.0),
        )
        let g3 = @math.exp(
          -0.5 * ((wl - peaks[2]) / 115.0) * ((wl - peaks[2]) / 115.0),
        )
        x_data[row * p + j] = base_off +
          0.55 * amp1 * g1 +
          0.65 * amp2 * g2 +
          0.50 * amp3 * g3 +
          0.035 * rng.next_gaussian()
      }
    }
  }
  {
    x: { rows: n, cols: p, data: x_data, },
    labels,
    x_names,
    label_col_name: "cultivar",
    sample_ids,
    x_unit: "ABS",
    x_unit_scale: 1.0,
  }
}

///|
/// Built-in Tier-1 synthetic **Binary Spectral Adulteration (`PLS-DA`)** dataset
/// (`n = 30` = 15 `Authentic` + 15 `Adulterated`, `p = 14` bands) for exact binary ROC-AUC verification.
pub fn binary_adulteration_plsda_dataset() -> LabeledDatasetTable {
  let n_per = 15
  let n = n_per * 2
  let p = 14
  let rng = SplitMix64::new(2026122807UL)
  let x_names = Array::makei(p, fn(j) { "band_" + (j + 1).to_string() })
  let x_data = Array::make(n * p, 0.0)
  let labels : Array[String] = []
  let sample_ids : Array[String] = []

  for cls in 0..<2 {
    let lbl = if cls == 0 { "Authentic" } else { "Adulterated" }
    for rep in 0..<n_per {
      let row = cls * n_per + rep
      labels.push(lbl)
      sample_ids.push("BIN_" + (row + 1).to_string())
      let common = rng.next_gaussian()
      let shift = if cls == 0 { -0.85 } else { 0.85 }
      for j in 0..<p {
        let jf = j.to_double()
        let load = if j < 7 { 0.45 } else { -0.35 }
        x_data[row * p + j] = 1.0 +
          0.35 * common * (0.6 + 0.05 * jf) +
          shift * load +
          0.35 * rng.next_gaussian()
      }
    }
  }
  {
    x: { rows: n, cols: p, data: x_data, },
    labels,
    x_names,
    label_col_name: "class",
    sample_ids,
    x_unit: "ABS",
    x_unit_scale: 1.0,
  }
}

///|
/// Built-in Tier-1 synthetic **Multi-Block Biometrics (`CCA` / `PLSSVD` / `PLSCanonical`)**
/// dataset (`n = 48` subjects, `p = 5` physiological predictors, `m = 4` metabolic/output responses)
/// driven by two shared latent canonical factors for verifying exact canonical correlations and Wilks' Lambda.
pub fn multiblock_biometrics_cca_dataset() -> DatasetTable {
  let n = 48
  let p = 5
  let m = 4
  let rng = SplitMix64::new(2026123001UL)
  let x_names = ["hr_rest", "vo2_max", "lactate_thr", "skin_temp", "resp_rate"]
  let y_names = ["glucose_idx", "atp_flux", "recovery_score", "output_power"]
  let x_data = Array::make(n * p, 0.0)
  let y_data = Array::make(n * m, 0.0)
  let sample_ids : Array[String] = []

  for i in 0..<n {
    sample_ids.push("SUBJ_" + (i + 1).to_string())
    let f1 = rng.next_gaussian()
    let f2 = rng.next_gaussian()
    let x_base = i * p
    x_data[x_base + 0] = 68.0 - 5.2 * f1 + 1.8 * f2 + 0.9 * rng.next_gaussian()
    x_data[x_base + 1] = 44.0 + 6.4 * f1 + 0.7 * f2 + 1.1 * rng.next_gaussian()
    x_data[x_base + 2] = 3.2 +
      0.85 * f1 -
      0.55 * f2 +
      0.18 * rng.next_gaussian()
    x_data[x_base + 3] = 36.4 +
      0.12 * f1 +
      0.65 * f2 +
      0.15 * rng.next_gaussian()
    x_data[x_base + 4] = 15.0 - 1.1 * f1 + 2.1 * f2 + 0.55 * rng.next_gaussian()

    let y_base = i * m
    y_data[y_base + 0] = 5.1 +
      0.72 * f1 +
      0.45 * f2 +
      0.16 * rng.next_gaussian()
    y_data[y_base + 1] = 120.0 +
      18.0 * f1 -
      6.5 * f2 +
      3.2 * rng.next_gaussian()
    y_data[y_base + 2] = 75.0 + 8.5 * f1 - 7.8 * f2 + 2.4 * rng.next_gaussian()
    y_data[y_base + 3] = 260.0 +
      32.0 * f1 +
      14.0 * f2 +
      5.8 * rng.next_gaussian()
  }
  {
    x: { rows: n, cols: p, data: x_data, },
    y: Some({ rows: n, cols: m, data: y_data, }),
    x_names,
    y_names,
    sample_ids,
    x_unit: "ABS",
    y_unit: "G_L",
    x_unit_scale: 1.0,
    y_unit_scale: 1.0,
  }
}

///|
/// Built-in Tier-1 synthetic **Metabolomics Orthogonal Drift (`OPLS` + S-Plot)** dataset
/// (`n = 36` samples, `p = 20` spectral/metabolite features, `m = 1` biomarker target)
/// containing a clear predictive biomarker signal alongside two strong orthogonal
/// batch/scattering interference modes orthogonal to `y`.
pub fn metabolomics_opls_drift_dataset() -> DatasetTable {
  let n = 36
  let p = 20
  let rng = SplitMix64::new(2026123002UL)
  let x_names = Array::makei(p, fn(j) { "metab_" + (j + 1).to_string() })
  let y_names = ["biomarker_conc"]
  let x_data = Array::make(n * p, 0.0)
  let y_data = Array::make(n, 0.0)
  let sample_ids : Array[String] = []

  // Build deterministic zero-mean predictive score z_p and two orthogonal drift scores z_o1, z_o2
  let zp = Array::makei(n, fn(_) { rng.next_gaussian() })
  let zo1 = Array::makei(n, fn(_) { rng.next_gaussian() })
  let zo2 = Array::makei(n, fn(_) { rng.next_gaussian() })
  // Center and Gram-Schmidt orthogonalize zo1, zo2 against zp
  let mut mp = 0.0
  let mut mo1 = 0.0
  let mut mo2 = 0.0
  for i in 0..<n {
    mp = mp + zp[i]
    mo1 = mo1 + zo1[i]
    mo2 = mo2 + zo2[i]
  }
  mp = mp / n.to_double()
  mo1 = mo1 / n.to_double()
  mo2 = mo2 / n.to_double()
  for i in 0..<n {
    zp[i] = zp[i] - mp
    zo1[i] = zo1[i] - mo1
    zo2[i] = zo2[i] - mo2
  }
  let mut zp_ss = 0.0
  let mut dot_1p = 0.0
  for i in 0..<n {
    zp_ss = zp_ss + zp[i] * zp[i]
    dot_1p = dot_1p + zo1[i] * zp[i]
  }
  let p1 = if zp_ss > 1.0e-30 { dot_1p / zp_ss } else { 0.0 }
  for i in 0..<n {
    zo1[i] = zo1[i] - p1 * zp[i]
  }
  let mut zo1_ss = 0.0
  let mut dot_2p = 0.0
  let mut dot_21 = 0.0
  for i in 0..<n {
    zo1_ss = zo1_ss + zo1[i] * zo1[i]
    dot_2p = dot_2p + zo2[i] * zp[i]
    dot_21 = dot_21 + zo2[i] * zo1[i]
  }
  let p2a = if zp_ss > 1.0e-30 { dot_2p / zp_ss } else { 0.0 }
  let p2b = if zo1_ss > 1.0e-30 { dot_21 / zo1_ss } else { 0.0 }
  for i in 0..<n {
    zo2[i] = zo2[i] - p2a * zp[i] - p2b * zo1[i]
  }

  // Predictive biomarker loadings concentrate on metab_3, metab_4, metab_12, metab_13;
  // strong orthogonal scattering/batch drift affects all channels
  for i in 0..<n {
    sample_ids.push("MET_" + (i + 1).to_string())
    y_data[i] = 12.5 + 3.4 * zp[i] + 0.14 * rng.next_gaussian()
    let base = i * p
    for j in 0..<p {
      let jf = j.to_double()
      let w_pred_j = if j == 2 || j == 3 {
        2.35
      } else if j == 11 || j == 12 {
        -2.25
      } else {
        0.04
      }
      let w_o1_j = 1.15 + 0.08 * jf
      let w_o2_j = if j % 2 == 0 { 0.85 } else { -0.75 }
      x_data[base + j] = 2.0 +
        w_pred_j * zp[i] +
        w_o1_j * zo1[i] +
        w_o2_j * zo2[i] +
        0.08 * rng.next_gaussian()
    }
  }
  {
    x: { rows: n, cols: p, data: x_data, },
    y: Some({ rows: n, cols: 1, data: y_data, }),
    x_names,
    y_names,
    sample_ids,
    x_unit: "ABS",
    y_unit: "G_L",
    x_unit_scale: 1.0,
    y_unit_scale: 1.0,
  }
}

///|
/// List names of all built-in benchmark datasets addressable via CLI `--dataset`.
pub fn available_datasets() -> Array[String] {
  [
    "nir_wide", "nir_3y", "pls1_calib", "cocktail_ica", "reactor_train", "reactor_monitor",
    "spectral_cultivars", "binary_adulteration", "multiblock_cca", "metabolomics_opls",
  ]
}

///|
/// Retrieve a built-in numeric regression/unmixing/monitoring dataset by canonical name.
pub fn dataset_by_name(name : String) -> Result[DatasetTable, PlsError] {
  match name.trim().to_lower() {
    "nir_wide" | "nir_wide_calibration" => Ok(nir_wide_calibration_dataset())
    "nir_3y" | "nir_multi_analyte_3y" => Ok(nir_multi_analyte_3y_dataset())
    "pls1_calib" | "pls1" => Ok(pls1_single_response_dataset())
    "cocktail_ica" | "cocktail_party" => Ok(cocktail_party_ica_dataset().mixed)
    "reactor_train" => Ok(reactor_msp_dataset().train)
    "reactor_monitor" => Ok(reactor_msp_dataset().monitor)
    "multiblock_cca" | "cca" => Ok(multiblock_biometrics_cca_dataset())
    "metabolomics_opls" | "opls" => Ok(metabolomics_opls_drift_dataset())
    _ =>
      Err(
        InvalidParameters(
          "Unknown dataset '" +
          name +
          "'; available: nir_wide, nir_3y, pls1_calib, cocktail_ica, reactor_train, reactor_monitor, multiblock_cca, metabolomics_opls",
        ),
      )
  }
}

///|
/// Retrieve a built-in labeled `PLS-DA` classification dataset by canonical name.
pub fn labeled_dataset_by_name(
  name : String,
) -> Result[LabeledDatasetTable, PlsError] {
  match name.trim().to_lower() {
    "spectral_cultivars" | "cultivars" => Ok(spectral_cultivars_plsda_dataset())
    "binary_adulteration" | "adulteration" =>
      Ok(binary_adulteration_plsda_dataset())
    _ =>
      Err(
        InvalidParameters(
          "Unknown PLS-DA dataset '" +
          name +
          "'; available: spectral_cultivars, binary_adulteration",
        ),
      )
  }
}
