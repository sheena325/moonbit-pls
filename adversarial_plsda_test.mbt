///|
fn encode_utf16_bom(text : String, little_endian : Bool) -> Bytes {
  let out : Array[Byte] = []
  if little_endian {
    out.push(b'\xFF')
    out.push(b'\xFE')
  } else {
    out.push(b'\xFE')
    out.push(b'\xFF')
  }
  for ch in text {
    let cp = ch.to_int()
    if cp <= 0xFFFF {
      let lo = (cp & 0xFF).to_byte()
      let hi = ((cp >> 8) & 0xFF).to_byte()
      if little_endian {
        out.push(lo)
        out.push(hi)
      } else {
        out.push(hi)
        out.push(lo)
      }
    } else {
      let adj = cp - 0x10000
      let h = 0xD800 + (adj >> 10)
      let l = 0xDC00 + (adj & 0x3FF)
      for unit in [h, l] {
        let lo = (unit & 0xFF).to_byte()
        let hi = ((unit >> 8) & 0xFF).to_byte()
        if little_endian {
          out.push(lo)
          out.push(hi)
        } else {
          out.push(hi)
          out.push(lo)
        }
      }
    }
  }
  Bytes::from_array(out)
}

///|
fn encode_utf8_bytes(text : String, with_bom : Bool) -> Bytes {
  let out : Array[Byte] = []
  if with_bom {
    out.push(b'\xEF')
    out.push(b'\xBB')
    out.push(b'\xBF')
  }
  for ch in text {
    let cp = ch.to_int()
    if cp <= 0x7F {
      out.push(cp.to_byte())
    } else if cp <= 0x7FF {
      out.push((0xC0 | (cp >> 6)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    } else if cp <= 0xFFFF {
      out.push((0xE0 | (cp >> 12)).to_byte())
      out.push((0x80 | ((cp >> 6) & 0x3F)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    } else {
      out.push((0xF0 | (cp >> 18)).to_byte())
      out.push((0x80 | ((cp >> 12) & 0x3F)).to_byte())
      out.push((0x80 | ((cp >> 6) & 0x3F)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    }
  }
  Bytes::from_array(out)
}

///|
test "bytes decoder: UTF-16 LE BOM + CRLF matches UTF-8 to < 1e-14 on PLS" {
  let ds = @pls.pls1_single_response_dataset()
  let csv_lf = @pls.format_dataset_csv(ds, crlf=false, utf8_bom=false).unwrap()
  let csv_crlf = @pls.format_dataset_csv(ds, crlf=true, utf8_bom=false).unwrap()
  let b_utf8 = encode_utf8_bytes(csv_lf, false)
  let b_u16le = encode_utf16_bom(csv_crlf, true)

  let t_u8 = @pls.parse_csv_bytes(b_utf8).unwrap()
  let t_le = @pls.parse_csv_bytes(b_u16le).unwrap()
  assert_true(t_u8.x.max_abs_diff(t_le.x).unwrap() < 1.0e-14)
  assert_true(t_u8.y.unwrap().max_abs_diff(t_le.y.unwrap()).unwrap() < 1.0e-14)

  let m_u8 = @pls.fit_pls_simpls(t_u8.x, t_u8.y.unwrap(), 3).unwrap()
  let m_le = @pls.fit_pls_simpls(t_le.x, t_le.y.unwrap(), 3).unwrap()
  assert_true(m_u8.coef.max_abs_diff(m_le.coef).unwrap() < 1.0e-14)
  assert_true(@pls.abs_f64(m_u8.r2_y - m_le.r2_y) < 1.0e-14)
}

///|
test "bytes decoder: UTF-16 BE BOM + CRLF matches UTF-8 to < 1e-14 on PLS" {
  let ds = @pls.pls1_single_response_dataset()
  let csv_lf = @pls.format_dataset_csv(ds, crlf=false, utf8_bom=false).unwrap()
  let csv_crlf = @pls.format_dataset_csv(ds, crlf=true, utf8_bom=false).unwrap()
  let b_utf8 = encode_utf8_bytes(csv_lf, true)
  let b_u16be = encode_utf16_bom(csv_crlf, false)

  let t_u8 = @pls.parse_csv_bytes(b_utf8).unwrap()
  let t_be = @pls.parse_csv_bytes(b_u16be).unwrap()
  assert_true(t_u8.x.max_abs_diff(t_be.x).unwrap() < 1.0e-14)
  assert_true(t_u8.y.unwrap().max_abs_diff(t_be.y.unwrap()).unwrap() < 1.0e-14)

  let m_u8 = @pls.fit_pls_nipals(t_u8.x, t_u8.y.unwrap(), 3).unwrap()
  let m_be = @pls.fit_pls_nipals(t_be.x, t_be.y.unwrap(), 3).unwrap()
  assert_true(m_u8.coef.max_abs_diff(m_be.coef).unwrap() < 1.0e-14)
}

///|
test "bytes decoder: UTF-16 LE/BE BOM invariance on FastICA and PCA-MSP (< 1e-14)" {
  let ica_b = @pls.cocktail_party_ica_dataset()
  let csv_ica = @pls.format_dataset_csv(ica_b.mixed, crlf=true).unwrap()
  let t_ica_le = @pls.parse_csv_bytes(encode_utf16_bom(csv_ica, true)).unwrap()
  let t_ica_be = @pls.parse_csv_bytes(encode_utf16_bom(csv_ica, false)).unwrap()
  let cfg = @pls.FastIcaConfig::default(
    3,
    algorithm=Parallel,
    contrast=LogCosh(1.0),
    seed=42UL,
  )
  let i1 = @pls.fit_fastica(ica_b.mixed.x, cfg).unwrap()
  let i2 = @pls.fit_fastica(t_ica_le.x, cfg).unwrap()
  let i3 = @pls.fit_fastica(t_ica_be.x, cfg).unwrap()
  assert_true(i1.unmixing.max_abs_diff(i2.unmixing).unwrap() < 1.0e-14)
  assert_true(i1.unmixing.max_abs_diff(i3.unmixing).unwrap() < 1.0e-14)

  let reactor = @pls.reactor_msp_dataset()
  let csv_pca = @pls.format_dataset_csv(reactor.train, crlf=true).unwrap()
  let t_pca_le = @pls.parse_csv_bytes(encode_utf16_bom(csv_pca, true)).unwrap()
  let p1 = @pls.fit_pca_msp(reactor.train.x, 3).unwrap()
  let p2 = @pls.fit_pca_msp(t_pca_le.x, 3).unwrap()
  assert_true(@pls.abs_f64(p1.t2_ucl_99 - p2.t2_ucl_99) < 1.0e-14)
  assert_true(@pls.abs_f64(p1.spe_ucl_99 - p2.spe_ucl_99) < 1.0e-14)
}

///|
test "bytes decoder: UTF-8 BOM + multi-byte Unicode & UTF-16 surrogate pair round-trip" {
  let sample = "# TITLE: 光谱校准 🧪\nx1,x2,y\n1.0,2.0,3.0\n4.0,5.0,6.0\n"
  let d_u8 = @pls.decode_text_bytes(encode_utf8_bytes(sample, true)).unwrap()
  let d_le = @pls.decode_text_bytes(encode_utf16_bom(sample, true)).unwrap()
  let d_be = @pls.decode_text_bytes(encode_utf16_bom(sample, false)).unwrap()
  assert_eq(d_u8, sample)
  assert_eq(d_le, sample)
  assert_eq(d_be, sample)
}

///|
test "bytes decoder: fail-closed on invalid UTF-8 sequences" {
  // Invalid lead byte 0xFF
  match @pls.decode_text_bytes(Bytes::from_array([b'a', b'\xFF', b'b'])) {
    Err(ParseError(_, _)) => ()
    _ => fail("Expected ParseError for invalid UTF-8 lead byte 0xFF")
  }
  // Overlong 2-byte encoding of '/' (C0 AF)
  match @pls.decode_text_bytes(Bytes::from_array([b'\xC0', b'\xAF'])) {
    Err(ParseError(_, _)) => ()
    _ => fail("Expected ParseError for overlong UTF-8 sequence")
  }
  // UTF-8 encoded surrogate U+D800 (ED A0 80)
  match @pls.decode_text_bytes(Bytes::from_array([b'\xED', b'\xA0', b'\x80'])) {
    Err(ParseError(_, _)) => ()
    _ => fail("Expected ParseError for UTF-8 surrogate code point")
  }
  // Truncated 3-byte UTF-8 sequence
  match @pls.decode_text_bytes(Bytes::from_array([b'\xE4', b'\xB8'])) {
    Err(ParseError(_, _)) => ()
    _ => fail("Expected ParseError for truncated UTF-8 sequence")
  }
}

///|
test "bytes decoder: fail-closed on truncated UTF-16 LE/BE and unpaired surrogates" {
  // Odd byte count after UTF-16 LE BOM
  match @pls.decode_text_bytes(Bytes::from_array([b'\xFF', b'\xFE', b'a'])) {
    Err(ParseError(_, _)) => ()
    _ => fail("Expected ParseError for truncated UTF-16 LE stream")
  }
  // Odd byte count after UTF-16 BE BOM
  match @pls.decode_text_bytes(Bytes::from_array([b'\xFE', b'\xFF', b'\x00'])) {
    Err(ParseError(_, _)) => ()
    _ => fail("Expected ParseError for truncated UTF-16 BE stream")
  }
  // Unpaired high surrogate (0xD800) followed by 'A' (0x0041) in UTF-16 LE
  match
    @pls.decode_text_bytes(
      Bytes::from_array([b'\xFF', b'\xFE', b'\x00', b'\xD8', b'\x41', b'\x00']),
    ) {
    Err(ParseError(_, _)) => ()
    _ => fail("Expected ParseError for unpaired high UTF-16 surrogate")
  }
  // Unpaired low surrogate (0xDC00) in UTF-16 BE
  match
    @pls.decode_text_bytes(
      Bytes::from_array([b'\xFE', b'\xFF', b'\xDC', b'\x00']),
    ) {
    Err(ParseError(_, _)) => ()
    _ => fail("Expected ParseError for unpaired low UTF-16 surrogate")
  }
}

///|
test "unit invariance: ABS/G_L vs MABS/MG_L vs MABS/UG_L twin parity on R^2, VIP, Q^2, coef (< 1e-12)" {
  let ds = @pls.pls1_single_response_dataset()
  let csv_si = @pls.format_dataset_csv(ds, x_unit_out="ABS", y_unit_out="G_L").unwrap()
  let csv_mgl = @pls.format_dataset_csv(
    ds,
    x_unit_out="mabs",
    y_unit_out="mg/L",
    crlf=true,
    utf8_bom=true,
  ).unwrap()
  let csv_ugl = @pls.format_dataset_csv(
    ds,
    x_unit_out="mabs",
    y_unit_out="ug/L",
    crlf=true,
  ).unwrap()

  let t_si = @pls.parse_dataset_csv(csv_si).unwrap()
  let t_mgl = @pls.parse_dataset_csv(csv_mgl).unwrap()
  let t_ugl = @pls.parse_csv_bytes(encode_utf16_bom(csv_ugl, true)).unwrap()

  let m_si = @pls.fit_pls_simpls(t_si.x, t_si.y.unwrap(), 3).unwrap()
  let m_mgl = @pls.fit_pls_simpls(t_mgl.x, t_mgl.y.unwrap(), 3).unwrap()
  let m_ugl = @pls.fit_pls_simpls(t_ugl.x, t_ugl.y.unwrap(), 3).unwrap()

  let cv_si = @pls.cross_validate_pls(
    t_si.x,
    t_si.y.unwrap(),
    3,
    algorithm=Simpls,
  ).unwrap()
  let cv_ugl = @pls.cross_validate_pls(
    t_ugl.x,
    t_ugl.y.unwrap(),
    3,
    algorithm=Simpls,
  ).unwrap()

  assert_true(m_si.coef.max_abs_diff(m_mgl.coef).unwrap() < 1.0e-12)
  assert_true(m_si.coef.max_abs_diff(m_ugl.coef).unwrap() < 1.0e-12)
  assert_true(@pls.abs_f64(m_si.r2_y - m_ugl.r2_y) < 1.0e-12)
  assert_true(@pls.abs_f64(cv_si.best_q2 - cv_ugl.best_q2) < 1.0e-12)
  assert_true(@pls.abs_f64(cv_si.best_rmsep - cv_ugl.best_rmsep) < 1.0e-12)
  for j in 0..<m_si.vip_scores.length() {
    assert_true(
      @pls.abs_f64(m_si.vip_scores[j] - m_ugl.vip_scores[j]) < 1.0e-12,
    )
  }
  let c_si = @pls.audit_pls(t_si.x, t_si.y.unwrap(), m_si, cv_opt=Some(cv_si)).unwrap()
  let c_ugl = @pls.audit_pls(
    t_ugl.x,
    t_ugl.y.unwrap(),
    m_ugl,
    cv_opt=Some(cv_ugl),
  ).unwrap()
  assert_true(c_si.certified && c_ugl.certified)
  assert_eq(c_si.fingerprint_sha256, c_ugl.fingerprint_sha256)
}

///|
test "pls2: multi-analyte 3-response NIR calibration (n=36, p=32, m=3)" {
  let ds = @pls.nir_multi_analyte_3y_dataset()
  let y = ds.y.unwrap()
  assert_eq(ds.x.rows, 36)
  assert_eq(ds.x.cols, 32)
  assert_eq(y.cols, 3)

  let ms = @pls.fit_pls_simpls(ds.x, y, 4, scaling=AutoScale).unwrap()
  let mn = @pls.fit_pls_nipals(ds.x, y, 4, scaling=AutoScale).unwrap()
  assert_true(ms.r2_y > 0.99)
  assert_true(mn.r2_y > 0.99)
  assert_eq(ms.r2_y_per_target.length(), 3)
  for r2 in ms.r2_y_per_target {
    assert_true(r2 > 0.99)
  }
  let cv = @pls.cross_validate_pls(
    ds.x,
    y,
    5,
    algorithm=Simpls,
    strategy=KFold(6, Some(7UL)),
  ).unwrap()
  assert_true(cv.best_q2 > 0.99)
  let cs = @pls.audit_pls(ds.x, y, ms, cv_opt=Some(cv)).unwrap()
  let cn = @pls.audit_pls(ds.x, y, mn).unwrap()
  assert_true(cs.certified && cn.certified)
}

///|
test "pls-da: 3-class spectral cultivar classification metrics and confusion matrix" {
  let ds = @pls.spectral_cultivars_plsda_dataset()
  let model = @pls.fit_pls_da(
    ds.x,
    ds.labels,
    3,
    algorithm=Simpls,
    scaling=AutoScale,
  ).unwrap()
  assert_eq(model.n_classes, 3)
  assert_eq(model.class_labels, ["Arabica", "Liberica", "Robusta"])

  let eval_res = @pls.evaluate_pls_da(model, ds.x, ds.labels).unwrap()
  assert_eq(eval_res.n_samples, 36)
  assert_true(eval_res.accuracy >= 0.94)
  assert_true(eval_res.macro_f1 >= 0.94)
  assert_true(eval_res.macro_ovr_roc_auc > 0.98)
  match eval_res.binary_roc_auc {
    None => ()
    Some(_) => fail("3-class PLS-DA binary_roc_auc should be None")
  }
  // Confusion matrix totals must sum to n_samples
  let mut total_cm = 0
  for row in eval_res.confusion_matrix {
    for cnt in row {
      total_cm = total_cm + cnt
    }
  }
  assert_eq(total_cm, 36)
  for c in 0..<3 {
    assert_true(eval_res.per_class_sensitivity[c] >= 0.9)
    assert_true(eval_res.per_class_specificity[c] >= 0.95)
  }
}

///|
test "pls-da: binary adulteration classification and exact binary ROC-AUC" {
  let ds = @pls.binary_adulteration_plsda_dataset()
  let model = @pls.fit_pls_da(
    ds.x,
    ds.labels,
    2,
    algorithm=Simpls,
    scaling=AutoScale,
  ).unwrap()
  assert_eq(model.n_classes, 2)
  assert_eq(model.class_labels, ["Adulterated", "Authentic"])

  let eval_res = @pls.evaluate_pls_da(model, ds.x, ds.labels).unwrap()
  assert_eq(eval_res.n_samples, 30)
  assert_true(eval_res.accuracy >= 0.93)
  assert_true(eval_res.per_class_sensitivity[0] >= 0.9)
  assert_true(eval_res.per_class_specificity[0] >= 0.9)
  match eval_res.binary_roc_auc {
    Some(auc) => {
      assert_true(auc > 0.97 && auc <= 1.0)
      assert_true(@pls.abs_f64(auc - eval_res.macro_ovr_roc_auc) < 1.0e-14)
    }
    None => fail("Expected Some(auc) for binary PLS-DA")
  }
}

///|
test "pls-da: NIPALS vs SIMPLS agreement and UTF-16 LE/BE CSV round-trip" {
  let ds = @pls.spectral_cultivars_plsda_dataset()
  let csv = @pls.format_pls_da_csv(ds, x_unit_out="MABS", crlf=true).unwrap()
  let parsed_le = @pls.parse_pls_da_csv_bytes(encode_utf16_bom(csv, true)).unwrap()
  let parsed_be = @pls.parse_pls_da_csv_bytes(encode_utf16_bom(csv, false)).unwrap()
  assert_true(ds.x.max_abs_diff(parsed_le.x).unwrap() < 1.0e-12)
  assert_true(ds.x.max_abs_diff(parsed_be.x).unwrap() < 1.0e-12)
  assert_eq(ds.labels, parsed_le.labels)

  let m_sim = @pls.fit_pls_da(
    parsed_le.x,
    parsed_le.labels,
    3,
    algorithm=Simpls,
  ).unwrap()
  let m_nip = @pls.fit_pls_da(
    parsed_be.x,
    parsed_be.labels,
    3,
    algorithm=Nipals,
  ).unwrap()
  let ev_s = @pls.evaluate_pls_da(m_sim, ds.x, ds.labels).unwrap()
  let ev_n = @pls.evaluate_pls_da(m_nip, ds.x, ds.labels).unwrap()
  assert_true(ev_s.accuracy >= 0.94 && ev_n.accuracy >= 0.94)
}

///|
test "pls-da: fail-closed single class, label length mismatch, and unknown eval label" {
  let ds = @pls.binary_adulteration_plsda_dataset()
  let single = Array::make(ds.x.rows, "OnlyOne")
  match @pls.fit_pls_da(ds.x, single, 1) {
    Err(InvalidParameters(_)) => ()
    _ => fail("Expected InvalidParameters for single-class PLS-DA")
  }
  match @pls.fit_pls_da(ds.x, ["A", "B"], 1) {
    Err(InvalidDimension(_)) => ()
    _ => fail("Expected InvalidDimension for label length mismatch")
  }
  let m = @pls.fit_pls_da(ds.x, ds.labels, 2).unwrap()
  let bad_eval = ds.labels.copy()
  bad_eval[0] = "MysteryClass"
  match @pls.evaluate_pls_da(m, ds.x, bad_eval) {
    Err(InvalidParameters(_)) => ()
    _ =>
      fail(
        "Expected InvalidParameters for unseen class label in evaluate_pls_da",
      )
  }
}

///|
test "fastica: exhaustive 6-combination matrix ({LogCosh, Exp, Cube} x {Parallel, Deflation})" {
  let bundle = @pls.cocktail_party_ica_dataset()
  let algos : Array[@pls.FastIcaAlgorithm] = [Parallel, Deflation]
  let contrasts : Array[@pls.FastIcaContrast] = [LogCosh(1.0), Exp, Cube]
  let mut combos = 0
  for algo in algos {
    for contrast in contrasts {
      combos = combos + 1
      let cfg = @pls.FastIcaConfig::default(
        3,
        algorithm=algo,
        contrast~,
        seed=42UL + combos.to_uint64(),
      )
      let ica = @pls.fit_fastica(bundle.mixed.x, cfg).unwrap()
      assert_true(ica.converged)
      let cert = @pls.audit_fastica(bundle.mixed.x, ica).unwrap()
      assert_true(cert.certified)
      assert_true(cert.whitening_cov_err < 1.0e-11)
      assert_true(cert.unmixing_ortho_err < 1.0e-11)
      assert_true(cert.reconstruction_err < 1.0e-11)
      let corrs = @pls.source_recovery_correlations(
        ica.sources,
        bundle.true_sources,
      ).unwrap()
      for r in corrs {
        assert_true(r > 0.995)
      }
    }
  }
  assert_eq(combos, 6)
}

///|
test "tamper audit (P0-5): corrupting SIMPLS x_scores orthogonality fails audit_pls" {
  let ds = @pls.nir_wide_calibration_dataset()
  let y = ds.y.unwrap()
  let clean = @pls.fit_pls_simpls(ds.x, y, 4).unwrap()
  assert_true(@pls.audit_pls(ds.x, y, clean).unwrap().certified)

  let bad_scores_data = clean.x_scores.data.copy()
  bad_scores_data[0] = bad_scores_data[0] + 0.05
  let tampered : @pls.PlsModel = {
    ..clean,
    x_scores: {
      rows: clean.x_scores.rows,
      cols: clean.x_scores.cols,
      data: bad_scores_data,
    },
  }
  let cert = @pls.audit_pls(ds.x, y, tampered).unwrap()
  assert_false(cert.certified)
  assert_true(cert.score_ortho_err > 1.0e-3)
  assert_true(cert.findings.length() >= 1)
}

///|
test "tamper audit (P0-5): corrupting VIP scores or PLS1 coef fails audit_pls" {
  let ds = @pls.pls1_single_response_dataset()
  let y = ds.y.unwrap()
  let clean = @pls.fit_pls_simpls(ds.x, y, 3).unwrap()

  // Tamper VIP normalization
  let bad_vip = clean.vip_scores.copy()
  bad_vip[0] = bad_vip[0] + 0.25
  let t_vip : @pls.PlsModel = { ..clean, vip_scores: bad_vip, }
  let c_vip = @pls.audit_pls(ds.x, y, t_vip).unwrap()
  assert_false(c_vip.certified)
  assert_true(c_vip.vip_mean_sq_err > 1.0e-2)

  // Tamper PLS1 regression coefficients (breaks both SIMPLS==NIPALS & physical prediction consistency)
  let bad_coef = clean.coef.data.copy()
  bad_coef[0] = bad_coef[0] + 0.1
  let t_coef : @pls.PlsModel = {
    ..clean,
    coef: { rows: clean.coef.rows, cols: clean.coef.cols, data: bad_coef, },
  }
  let c_coef = @pls.audit_pls(ds.x, y, t_coef).unwrap()
  assert_false(c_coef.certified)
  assert_true(c_coef.pls1_simpls_nipals_coef_diff > 1.0e-2)
}

///|
test "tamper audit (P0-5): corrupting FastICA whitening, w_orth, mixing, or converged fails audit_fastica" {
  let bundle = @pls.cocktail_party_ica_dataset()
  let clean = @pls.fit_fastica(
    bundle.mixed.x,
    @pls.FastIcaConfig::default(3, algorithm=Parallel, contrast=LogCosh(1.0)),
  ).unwrap()
  assert_true(@pls.audit_fastica(bundle.mixed.x, clean).unwrap().certified)

  // 1. Corrupt whitened matrix -> Cov(Z) != I
  let bad_z = clean.whitened.data.copy()
  bad_z[0] = bad_z[0] + 2.0
  let t1 : @pls.FastIcaModel = {
    ..clean,
    whitened: {
      rows: clean.whitened.rows,
      cols: clean.whitened.cols,
      data: bad_z,
    },
  }
  assert_false(@pls.audit_fastica(bundle.mixed.x, t1).unwrap().certified)

  // 2. Corrupt orthogonal unmixing W -> W W^T != I
  let bad_w = clean.w_orth.data.copy()
  bad_w[0] = bad_w[0] + 0.05
  let t2 : @pls.FastIcaModel = {
    ..clean,
    w_orth: { rows: clean.w_orth.rows, cols: clean.w_orth.cols, data: bad_w, },
  }
  assert_false(@pls.audit_fastica(bundle.mixed.x, t2).unwrap().certified)

  // 3. Corrupt mixing matrix A -> S A^T != X_c
  let bad_a = clean.mixing.data.copy()
  bad_a[0] = bad_a[0] + 0.05
  let t3 : @pls.FastIcaModel = {
    ..clean,
    mixing: { rows: clean.mixing.rows, cols: clean.mixing.cols, data: bad_a, },
  }
  assert_false(@pls.audit_fastica(bundle.mixed.x, t3).unwrap().certified)

  // 4. Non-converged model rejected
  let t4 : @pls.FastIcaModel = { ..clean, converged: false, }
  assert_false(@pls.audit_fastica(bundle.mixed.x, t4).unwrap().certified)
}

///|
test "tamper audit (P0-5): corrupting PCA loadings, scores variance, or Westerhuis operator fails audit_pca_msp" {
  let bundle = @pls.reactor_msp_dataset()
  let clean = @pls.fit_pca_msp(bundle.train.x, 3, scaling=AutoScale).unwrap()
  assert_true(@pls.audit_pca_msp(bundle.train.x, clean).unwrap().certified)

  // 1. Corrupt loadings P -> P^T P != I
  let bad_p = clean.loadings.data.copy()
  bad_p[0] = bad_p[0] + 0.05
  let t1 : @pls.PcaMspModel = {
    ..clean,
    loadings: {
      rows: clean.loadings.rows,
      cols: clean.loadings.cols,
      data: bad_p,
    },
  }
  assert_false(@pls.audit_pca_msp(bundle.train.x, t1).unwrap().certified)

  // 2. Corrupt training scores T -> Pythagorean variance decomposition broken
  let bad_t = clean.scores.data.copy()
  bad_t[0] = bad_t[0] + 3.0
  let t2 : @pls.PcaMspModel = {
    ..clean,
    scores: { rows: clean.scores.rows, cols: clean.scores.cols, data: bad_t, },
  }
  assert_false(@pls.audit_pca_msp(bundle.train.x, t2).unwrap().certified)

  // 3. Corrupt Westerhuis T^2 contribution operator -> sum(c_T2) != T^2
  let bad_op = clean.t2_contrib_operator.data.copy()
  bad_op[0] = bad_op[0] + 0.25
  let t3 : @pls.PcaMspModel = {
    ..clean,
    t2_contrib_operator: {
      rows: clean.t2_contrib_operator.rows,
      cols: clean.t2_contrib_operator.cols,
      data: bad_op,
    },
  }
  assert_false(@pls.audit_pca_msp(bundle.train.x, t3).unwrap().certified)
}

///|
test "pls-da parser: fail-closed unknown directive and empty class label with 1-based lines" {
  let bad_dir = "# X_UNIT: ABS\n# MODE: LOG\nx1,x2,class\n1,2,A\n3,4,B\n"
  match @pls.parse_pls_da_csv(bad_dir) {
    Err(UnsupportedDirective(line_no, _)) => assert_eq(line_no, 2)
    _ => fail("Expected UnsupportedDirective on line 2")
  }
  let empty_lbl = "x1,x2,class\n1,2,A\n3,4,\n"
  match @pls.parse_pls_da_csv(empty_lbl) {
    Err(ParseError(line_no, _)) => assert_eq(line_no, 3)
    _ => fail("Expected ParseError on line 3 for empty class label")
  }
}

///|
test "datasets: extended 10-dataset catalog including CCA, OPLS, 3-response NIR and PLS-DA benchmarks" {
  let names = @pls.available_datasets()
  assert_eq(names.length(), 10)
  let ma3 = @pls.dataset_by_name("nir_3y").unwrap()
  assert_eq(ma3.y.unwrap().cols, 3)
  let cult = @pls.labeled_dataset_by_name("spectral_cultivars").unwrap()
  assert_eq(cult.x.rows, 36)
  let bin = @pls.labeled_dataset_by_name("binary_adulteration").unwrap()
  assert_eq(bin.x.rows, 30)
}
