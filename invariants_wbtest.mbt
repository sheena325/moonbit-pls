///|
test "wb linalg: pivoted LU, inverse, and singular fail-closed" {
  let a = Matrix::from_rows([
    [4.0, 2.0, -1.0],
    [1.0, 5.0, 2.0],
    [-2.0, 1.0, 6.0],
  ]).unwrap()
  let lu = lu_factorize(a).unwrap()
  let b = [7.0, 17.0, 18.0]
  let x = lu.solve_vec(b).unwrap()
  let ax = mat_vec_mul(a, x).unwrap()
  for i in 0..<3 {
    assert_true(abs_f64(ax[i] - b[i]) < 1.0e-13)
  }
  let inv = mat_inverse(a).unwrap()
  let prod = mat_mul(a, inv).unwrap()
  let eye = Matrix::identity(3).unwrap()
  assert_true(prod.max_abs_diff(eye).unwrap() < 1.0e-13)

  let sing = Matrix::from_rows([[1.0, 2.0], [2.0, 4.0]]).unwrap()
  match lu_factorize(sing) {
    Err(SingularMatrix(_)) => ()
    _ => fail("Expected SingularMatrix on rank-1 matrix")
  }
}

///|
test "wb linalg: Cholesky decomposition and SPD solver" {
  let a = Matrix::from_rows([[6.0, 2.0, 1.0], [2.0, 5.0, 2.0], [1.0, 2.0, 4.0]]).unwrap()
  let l = cholesky_lower(a).unwrap()
  let llt = mat_mul_t(l, l).unwrap()
  assert_true(a.max_abs_diff(llt).unwrap() < 1.0e-13)
  let rhs = [9.0, 9.0, 7.0]
  let sol = cholesky_solve_vec(l, rhs).unwrap()
  let check = mat_vec_mul(a, sol).unwrap()
  for i in 0..<3 {
    assert_true(abs_f64(check[i] - rhs[i]) < 1.0e-13)
  }
  let non_spd = Matrix::from_rows([[1.0, 2.0], [2.0, 1.0]]).unwrap()
  match cholesky_lower(non_spd) {
    Err(SingularMatrix(_)) => ()
    _ => fail("Expected SingularMatrix on indefinite matrix")
  }
}

///|
test "wb linalg: symmetric cyclic Jacobi eigendecomposition" {
  let a = Matrix::from_rows([
    [5.0, 1.2, -0.7, 0.4],
    [1.2, 3.5, 0.9, -0.3],
    [-0.7, 0.9, 4.2, 1.1],
    [0.4, -0.3, 1.1, 2.8],
  ]).unwrap()
  let eig = symmetric_eigen(a).unwrap()
  // Eigenvalues sorted descending
  for i in 0..<3 {
    assert_true(eig.eigenvalues[i] >= eig.eigenvalues[i + 1])
  }
  // V^T V = I
  let vtv = mat_t_mul(eig.eigenvectors, eig.eigenvectors).unwrap()
  assert_true(vtv.max_abs_diff(Matrix::identity(4).unwrap()).unwrap() < 1.0e-13)
  // Reconstruction V * diag(lambda) * V^T == A
  let vl_data = Array::make(16, 0.0)
  for i in 0..<4 {
    for k in 0..<4 {
      vl_data[i * 4 + k] = eig.eigenvectors.data[i * 4 + k] * eig.eigenvalues[k]
    }
  }
  let recon = mat_mul_t({ rows: 4, cols: 4, data: vl_data, }, eig.eigenvectors).unwrap()
  assert_true(a.max_abs_diff(recon).unwrap() < 1.0e-13)
}

///|
test "wb linalg: one-sided Jacobi thin SVD on tall and wide matrices" {
  let tall = Matrix::from_rows([
    [1.0, 2.0, -1.0],
    [3.0, -1.0, 2.0],
    [0.5, 4.0, 1.5],
    [-2.0, 1.0, 3.0],
    [2.5, -0.5, -1.5],
  ]).unwrap()
  let svd_t = thin_svd(tall).unwrap()
  assert_eq(svd_t.u.rows, 5)
  assert_eq(svd_t.u.cols, 3)
  assert_eq(svd_t.vt.rows, 3)
  assert_eq(svd_t.vt.cols, 3)
  let utu = mat_t_mul(svd_t.u, svd_t.u).unwrap()
  assert_true(utu.max_abs_diff(Matrix::identity(3).unwrap()).unwrap() < 1.0e-13)
  let us_data = Array::make(15, 0.0)
  for i in 0..<5 {
    for k in 0..<3 {
      us_data[i * 3 + k] = svd_t.u.data[i * 3 + k] * svd_t.s[k]
    }
  }
  let recon_t = mat_mul({ rows: 5, cols: 3, data: us_data, }, svd_t.vt).unwrap()
  assert_true(tall.max_abs_diff(recon_t).unwrap() < 1.0e-13)

  // Wide spectral matrix (3 x 5)
  let wide = tall.transpose()
  let svd_w = thin_svd(wide).unwrap()
  assert_eq(svd_w.u.rows, 3)
  assert_eq(svd_w.u.cols, 3)
  assert_eq(svd_w.vt.rows, 3)
  assert_eq(svd_w.vt.cols, 5)
  let vvt = mat_mul_t(svd_w.vt, svd_w.vt).unwrap()
  assert_true(vvt.max_abs_diff(Matrix::identity(3).unwrap()).unwrap() < 1.0e-13)
  for k in 0..<3 {
    assert_true(abs_f64(svd_t.s[k] - svd_w.s[k]) < 1.0e-13)
  }
}

///|
test "wb linalg: clean-room lgamma, incomplete beta, F-dist and normal quantiles precision" {
  // Exact analytical lgamma checks: Gamma(0.5) = sqrt(pi), Gamma(5) = 24, Gamma(1) = 1
  assert_true(abs_f64(lgamma(0.5).unwrap() - 0.5 * @math.ln(PI)) < 1.0e-14)
  assert_true(abs_f64(lgamma(1.0).unwrap()) < 1.0e-14)
  assert_true(abs_f64(lgamma(5.0).unwrap() - @math.ln(24.0)) < 1.0e-14)
  // Reflection identity: lgamma(0.25) + lgamma(0.75) == ln(pi / sin(pi/4)) == ln(pi * sqrt(2))
  assert_true(
    abs_f64(
      lgamma(0.25).unwrap() + lgamma(0.75).unwrap() - @math.ln(PI * 2.0.sqrt()),
    ) <
    1.0e-14,
  )
  // Incomplete beta symmetry: I_x(a, b) + I_{1-x}(b, a) == 1
  let ib1 = regularized_incomplete_beta(0.37, 2.5, 6.5).unwrap()
  let ib2 = regularized_incomplete_beta(0.63, 6.5, 2.5).unwrap()
  assert_true(abs_f64(ib1 + ib2 - 1.0) < 1.0e-14)

  // Normal quantile round-trip & symmetry across tails (zero third-party coefficient tables)
  assert_eq(normal_quantile(0.5).unwrap(), 0.0)
  for p in [0.0001, 0.001, 0.01, 0.05, 0.25, 0.75, 0.95, 0.99, 0.999, 0.9999] {
    let z = normal_quantile(p).unwrap()
    assert_true(abs_f64(normal_cdf(z) - p) < 1.0e-13)
    let z_sym = normal_quantile(1.0 - p).unwrap()
    assert_true(abs_f64(z + z_sym) < 1.0e-13)
  }

  // Reference values from scipy.stats.norm.ppf & scipy.stats.f.ppf
  let z95 = normal_quantile(0.95).unwrap()
  let z99 = normal_quantile(0.99).unwrap()
  assert_true(abs_f64(z95 - 1.6448536269514722) < 1.0e-13)
  assert_true(abs_f64(z99 - 2.3263478740408408) < 1.0e-13)

  // Exact F(3, 37) quantiles from scipy.stats.f.ppf
  let f95 = f_dist_quantile(0.95, 3.0, 37.0).unwrap()
  let f99 = f_dist_quantile(0.99, 3.0, 37.0).unwrap()
  assert_true(abs_f64(f_dist_cdf(f95, 3.0, 37.0).unwrap() - 0.95) < 1.0e-12)
  assert_true(abs_f64(f_dist_cdf(f99, 3.0, 37.0).unwrap() - 0.99) < 1.0e-12)
  assert_true(abs_f64(f95 - 2.858796053950291) < 1.0e-12)
  assert_true(abs_f64(f99 - 4.359539785848905) < 1.0e-12)
}

///|
test "wb linalg: FIPS 180-4 SHA-256 vectors and SplitMix64 determinism" {
  assert_eq(
    sha256_hex(""),
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  )
  assert_eq(
    sha256_hex("abc"),
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
  )
  let r1 = SplitMix64::new(12345UL)
  let r2 = SplitMix64::new(12345UL)
  for _ in 0..<10 {
    assert_eq(r1.next_u64(), r2.next_u64())
  }
}
