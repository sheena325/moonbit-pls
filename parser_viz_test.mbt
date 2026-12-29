///|
test "parser: physical unit invariance (ABS/G_L LF vs MABS/MG_L UTF-8 BOM CRLF)" {
  let ds = @pls.pls1_single_response_dataset()
  let csv_base = @pls.format_dataset_csv(
    ds,
    x_unit_out="ABS",
    y_unit_out="G_L",
    crlf=false,
    utf8_bom=false,
  ).unwrap()
  let csv_scaled = @pls.format_dataset_csv(
    ds,
    x_unit_out="MABS",
    y_unit_out="MG_L",
    crlf=true,
    utf8_bom=true,
  ).unwrap()

  let t1 = @pls.parse_dataset_csv(csv_base).unwrap()
  let t2 = @pls.parse_dataset_csv(csv_scaled).unwrap()
  assert_true(t1.x.max_abs_diff(t2.x).unwrap() < 1.0e-12)
  assert_true(t1.y.unwrap().max_abs_diff(t2.y.unwrap()).unwrap() < 1.0e-12)

  let m1 = @pls.fit_pls_simpls(t1.x, t1.y.unwrap(), 3).unwrap()
  let m2 = @pls.fit_pls_simpls(t2.x, t2.y.unwrap(), 3).unwrap()
  assert_true(m1.coef.max_abs_diff(m2.coef).unwrap() < 1.0e-12)
  let c1 = @pls.audit_pls(t1.x, t1.y.unwrap(), m1).unwrap()
  let c2 = @pls.audit_pls(t2.x, t2.y.unwrap(), m2).unwrap()
  assert_eq(c1.fingerprint_sha256, c2.fingerprint_sha256)
}

///|
test "parser: Fortran D-exponents, quoted headers, and Y_COLS selection" {
  let csv = "# TITLE: Fortran demo\n# X_UNIT: MV\n# Y_UNIT: PPM\n# Y_COLS: resp_a\n\"sample_id\",\"ch1\",\"ch2\",\"resp_a\"\nS1,1.5D+03,2.5d+03,4.0D+03\nS2,3.0D+03,1.0D+03,8.0D+03\n"
  let tbl = @pls.parse_dataset_csv(csv).unwrap()
  assert_eq(tbl.x.rows, 2)
  assert_eq(tbl.x.cols, 2)
  assert_eq(tbl.y.unwrap().cols, 1)
  assert_true(@pls.abs_f64(tbl.x.get(0, 0).unwrap() - 1.5) < 1.0e-12)
  assert_true(@pls.abs_f64(tbl.y.unwrap().get(1, 0).unwrap() - 8.0) < 1.0e-12)
}

///|
test "parser: fail-closed unknown semantic directives with 1-based line numbers" {
  let bad1 = "# X_UNIT: ABS\n# MODE: LOG10\nx1,x2,y\n1,2,3\n"
  match @pls.parse_dataset_csv(bad1) {
    Err(UnsupportedDirective(line_no, _)) => assert_eq(line_no, 2)
    _ => fail("Expected UnsupportedDirective on line 2 for # MODE: LOG10")
  }
  let bad2 = "# X_UNIT: PARSEC\nx1,x2,y\n1,2,3\n"
  match @pls.parse_dataset_csv(bad2) {
    Err(UnsupportedDirective(line_no, _)) => assert_eq(line_no, 1)
    _ => fail("Expected UnsupportedDirective on line 1 for # X_UNIT: PARSEC")
  }
  let bad3 = "# UNIT METERS\nx1,x2,y\n1,2,3\n"
  match @pls.parse_dataset_csv(bad3) {
    Err(UnsupportedDirective(line_no, _)) => assert_eq(line_no, 1)
    _ => fail("Expected UnsupportedDirective on line 1 for # UNIT METERS")
  }
}

///|
test "parser: fail-closed on NaN, Inf, ragged row, and empty table with 1-based lines" {
  let nan_csv = "x1,x2,y\n1.0,2.0,3.0\n4.0,NaN,6.0\n"
  match @pls.parse_dataset_csv(nan_csv) {
    Err(ParseError(line_no, _)) => assert_eq(line_no, 3)
    _ => fail("Expected ParseError on line 3 for NaN")
  }
  let inf_csv = "x1,x2,y\n1.0,Inf,3.0\n"
  match @pls.parse_dataset_csv(inf_csv) {
    Err(ParseError(line_no, _)) => assert_eq(line_no, 2)
    _ => fail("Expected ParseError on line 2 for Inf")
  }
  let ragged_csv = "x1,x2,y\n1.0,2.0,3.0\n4.0,5.0\n"
  match @pls.parse_dataset_csv(ragged_csv) {
    Err(ParseError(line_no, _)) => assert_eq(line_no, 3)
    _ => fail("Expected ParseError on line 3 for ragged row")
  }
  match @pls.parse_dataset_csv("x1,x2,y\n") {
    Err(ParseError(_, _)) => ()
    _ => fail("Expected ParseError on zero data rows")
  }
}

///|
test "viz: offline SVG charts for PLS, PCA-MSP, and FastICA" {
  let nir = @pls.nir_wide_calibration_dataset()
  let y = nir.y.unwrap()
  let pls = @pls.fit_pls_simpls(nir.x, y, 4).unwrap()
  let pred = pls.predict(nir.x).unwrap()
  let cv = @pls.cross_validate_pls(nir.x, y, 4, algorithm=Simpls).unwrap()
  let svg_pls = @pls.render_pls_svg(
    pls,
    y,
    pred,
    nir.x_names,
    target_name="Moisture",
    cv_opt=Some(cv),
  ).unwrap()
  assert_true(svg_pls.has_prefix("<svg "))
  assert_true(svg_pls.contains("VIP = 1.0"))
  assert_true(svg_pls.contains("</svg>"))

  let reactor = @pls.reactor_msp_dataset()
  let pca = @pls.fit_pca_msp(reactor.train.x, 3).unwrap()
  let mon = pca.monitor(reactor.monitor.x).unwrap()
  let svg_pca = @pls.render_pca_msp_svg(pca, mon, reactor.train.x_names).unwrap()
  assert_true(svg_pca.has_prefix("<svg "))
  assert_true(svg_pca.contains("UCL 95%"))
  assert_true(svg_pca.contains("UCL 99%"))

  let ica_b = @pls.cocktail_party_ica_dataset()
  let ica = @pls.fit_fastica(ica_b.mixed.x, @pls.FastIcaConfig::default(3)).unwrap()
  let svg_ica = @pls.render_fastica_svg(ica_b.mixed.x, ica).unwrap()
  assert_true(svg_ica.has_prefix("<svg "))
  assert_true(svg_ica.contains("Recovered Independent Sources"))
}

///|
test "viz: offline HTML5 chemometrics report embeds all 3 SVGs and escapes titles" {
  let nir = @pls.nir_wide_calibration_dataset()
  let y = nir.y.unwrap()
  let pls = @pls.fit_pls_simpls(nir.x, y, 4).unwrap()
  let pred = pls.predict(nir.x).unwrap()
  let cv = @pls.cross_validate_pls(nir.x, y, 4, algorithm=Simpls).unwrap()
  let pls_cert = @pls.audit_pls(nir.x, y, pls, cv_opt=Some(cv)).unwrap()

  let reactor = @pls.reactor_msp_dataset()
  let pca = @pls.fit_pca_msp(reactor.train.x, 3).unwrap()
  let mon = pca.monitor(reactor.monitor.x).unwrap()
  let pca_cert = @pls.audit_pca_msp(reactor.train.x, pca).unwrap()

  let ica_b = @pls.cocktail_party_ica_dataset()
  let ica = @pls.fit_fastica(ica_b.mixed.x, @pls.FastIcaConfig::default(3)).unwrap()
  let ica_cert = @pls.audit_fastica(ica_b.mixed.x, ica).unwrap()

  let html = @pls.render_chemometrics_html_report(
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
    title="Chemometrics <script>alert(1)</script> & Audit",
  ).unwrap()
  assert_true(html.has_prefix("<!DOCTYPE html>"))
  assert_true(html.contains("ALL CERTIFICATES CERTIFIED"))
  assert_false(html.contains("<script>alert(1)</script>"))
  assert_true(html.contains("&lt;script&gt;"))
  assert_false(html.contains("https://"))
}

///|
test "datasets: catalog lookup and fail-closed unknown dataset" {
  let names = @pls.available_datasets()
  assert_eq(names.length(), 10)
  for
    name in [
      "nir_wide", "nir_3y", "pls1_calib", "cocktail_ica", "reactor_train", "reactor_monitor",
      "multiblock_cca", "metabolomics_opls",
    ] {
    let ds = @pls.dataset_by_name(name).unwrap()
    assert_true(ds.x.rows >= 12)
  }
  for name in ["spectral_cultivars", "binary_adulteration"] {
    let lds = @pls.labeled_dataset_by_name(name).unwrap()
    assert_true(lds.x.rows >= 30)
  }
  match @pls.dataset_by_name("nonexistent_dataset") {
    Err(InvalidParameters(_)) => ()
    _ => fail("Expected InvalidParameters on unknown dataset name")
  }
  match @pls.labeled_dataset_by_name("nonexistent_plsda") {
    Err(InvalidParameters(_)) => ()
    _ => fail("Expected InvalidParameters on unknown PLS-DA dataset name")
  }
}
