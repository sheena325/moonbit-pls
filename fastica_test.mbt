///|
test "fastica: parallel LogCosh cocktail-party separation (>0.999 corr, Amari < 0.02)" {
  let bundle = @pls.cocktail_party_ica_dataset()
  let cfg = @pls.FastIcaConfig::default(
    3,
    algorithm=Parallel,
    contrast=LogCosh(1.0),
    seed=42UL,
  )
  let ica = @pls.fit_fastica(bundle.mixed.x, cfg).unwrap()
  assert_true(ica.converged)
  let cert = @pls.audit_fastica(bundle.mixed.x, ica).unwrap()
  assert_true(cert.certified)
  assert_true(cert.whitening_cov_err < 1.0e-12)
  assert_true(cert.unmixing_ortho_err < 1.0e-12)
  assert_true(cert.source_cov_err < 1.0e-12)
  assert_true(cert.reconstruction_err < 1.0e-12)

  let amari = @pls.amari_error(ica.unmixing, bundle.true_mixing).unwrap()
  assert_true(amari < 0.02)
  let corrs = @pls.source_recovery_correlations(
    ica.sources,
    bundle.true_sources,
  ).unwrap()
  for r in corrs {
    assert_true(r > 0.999)
  }
}

///|
test "fastica: deflationary LogCosh separation and audit certification" {
  let bundle = @pls.cocktail_party_ica_dataset()
  let cfg = @pls.FastIcaConfig::default(
    3,
    algorithm=Deflation,
    contrast=LogCosh(1.2),
    seed=77UL,
  )
  let ica = @pls.fit_fastica(bundle.mixed.x, cfg).unwrap()
  assert_true(ica.converged)
  let cert = @pls.audit_fastica(bundle.mixed.x, ica).unwrap()
  assert_true(cert.certified)
  let amari = @pls.amari_error(ica.unmixing, bundle.true_mixing).unwrap()
  assert_true(amari < 0.03)
  let corrs = @pls.source_recovery_correlations(
    ica.sources,
    bundle.true_sources,
  ).unwrap()
  for r in corrs {
    assert_true(r > 0.998)
  }
}

///|
test "fastica: Exp contrast on both Parallel and Deflation schedules" {
  let bundle = @pls.cocktail_party_ica_dataset()
  let algos : Array[@pls.FastIcaAlgorithm] = [Parallel, Deflation]
  for algo in algos {
    let cfg = @pls.FastIcaConfig::default(
      3,
      algorithm=algo,
      contrast=Exp,
      seed=101UL,
    )
    let ica = @pls.fit_fastica(bundle.mixed.x, cfg).unwrap()
    assert_true(ica.converged)
    let cert = @pls.audit_fastica(bundle.mixed.x, ica).unwrap()
    assert_true(cert.certified)
    let corrs = @pls.source_recovery_correlations(
      ica.sources,
      bundle.true_sources,
    ).unwrap()
    for r in corrs {
      assert_true(r > 0.998)
    }
  }
}

///|
test "fastica: Cube contrast on both Parallel and Deflation schedules" {
  let bundle = @pls.cocktail_party_ica_dataset()
  let algos : Array[@pls.FastIcaAlgorithm] = [Parallel, Deflation]
  for algo in algos {
    let cfg = @pls.FastIcaConfig::default(
      3,
      algorithm=algo,
      contrast=Cube,
      seed=202UL,
    )
    let ica = @pls.fit_fastica(bundle.mixed.x, cfg).unwrap()
    assert_true(ica.converged)
    let cert = @pls.audit_fastica(bundle.mixed.x, ica).unwrap()
    assert_true(cert.certified)
    let corrs = @pls.source_recovery_correlations(
      ica.sources,
      bundle.true_sources,
    ).unwrap()
    for r in corrs {
      assert_true(r > 0.995)
    }
  }
}

///|
test "fastica: reduced-rank ICA (c=2 < p=3) transform, inverse_transform, and audit" {
  let bundle = @pls.cocktail_party_ica_dataset()
  let cfg = @pls.FastIcaConfig::default(
    2,
    algorithm=Parallel,
    contrast=LogCosh(1.0),
  )
  let ica = @pls.fit_fastica(bundle.mixed.x, cfg).unwrap()
  assert_eq(ica.sources.cols, 2)
  assert_eq(ica.mixing.rows, 3)
  assert_eq(ica.mixing.cols, 2)
  let s_tr = ica.transform(bundle.mixed.x).unwrap()
  assert_true(s_tr.max_abs_diff(ica.sources).unwrap() < 1.0e-12)
  let x_rec = ica.inverse_transform(s_tr).unwrap()
  assert_eq(x_rec.rows, bundle.mixed.x.rows)
  assert_eq(x_rec.cols, bundle.mixed.x.cols)
  let cert = @pls.audit_fastica(bundle.mixed.x, ica).unwrap()
  assert_true(cert.certified)
}

///|
test "fastica: explicit w_init and SplitMix64 seed bit-identical reproducibility" {
  let bundle = @pls.cocktail_party_ica_dataset()
  let w0 = @pls.Matrix::from_rows([
    [0.8, 0.5, -0.3],
    [-0.4, 0.9, 0.2],
    [0.3, -0.2, 0.95],
  ]).unwrap()
  let cfg = @pls.FastIcaConfig::default(
    3,
    algorithm=Parallel,
    contrast=LogCosh(1.0),
  )
  let a = @pls.fit_fastica(bundle.mixed.x, cfg, w_init=Some(w0)).unwrap()
  let b = @pls.fit_fastica(bundle.mixed.x, cfg, w_init=Some(w0)).unwrap()
  assert_eq(a.n_iter, b.n_iter)
  assert_true(a.w_orth.max_abs_diff(b.w_orth).unwrap() == 0.0)
  assert_true(a.sources.max_abs_diff(b.sources).unwrap() == 0.0)
}

///|
test "fastica: fail-closed on rank-deficient matrix and invalid parameters" {
  let rank1 = @pls.Matrix::from_rows([
    [1.0, 2.0],
    [2.0, 4.0],
    [3.0, 6.0],
    [4.0, 8.0],
  ]).unwrap()
  match @pls.fit_fastica(rank1, @pls.FastIcaConfig::default(2)) {
    Err(SingularMatrix(_)) => ()
    _ => fail("Expected SingularMatrix on collinear 2-channel input")
  }
  let bad_cfg : @pls.FastIcaConfig = {
    n_components: 2,
    algorithm: Parallel,
    contrast: LogCosh(3.5),
    max_iter: 100,
    tol: 1.0e-8,
    seed: 1UL,
  }
  match @pls.fit_fastica(rank1, bad_cfg) {
    Err(InvalidParameters(_)) => ()
    _ => fail("Expected InvalidParameters for LogCosh alpha=3.5 > 2.0")
  }
}
