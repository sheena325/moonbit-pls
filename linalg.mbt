///|
/// Dot product of two equal-length vectors.
pub fn vec_dot(
  a : Array[Double],
  b : Array[Double],
) -> Result[Double, PlsError] {
  if a.length() != b.length() {
    return Err(
      InvalidDimension(
        "vec_dot length mismatch: " +
        a.length().to_string() +
        " vs " +
        b.length().to_string(),
      ),
    )
  }
  let mut acc = 0.0
  for i in 0..<a.length() {
    acc = acc + a[i] * b[i]
  }
  Ok(acc)
}

///|
/// Euclidean L2 norm of a vector.
pub fn vec_norm2(v : Array[Double]) -> Double {
  let mut acc = 0.0
  for x in v {
    acc = acc + x * x
  }
  acc.sqrt()
}

///|
/// Dense matrix multiplication `A (m x k) * B (k x n) -> C (m x n)`.
pub fn mat_mul(a : Matrix, b : Matrix) -> Result[Matrix, PlsError] {
  if a.cols != b.rows {
    return Err(
      InvalidDimension(
        "mat_mul incompatible shapes: " +
        a.rows.to_string() +
        "x" +
        a.cols.to_string() +
        " and " +
        b.rows.to_string() +
        "x" +
        b.cols.to_string(),
      ),
    )
  }
  let m = a.rows
  let k = a.cols
  let n = b.cols
  let out = Array::make(m * n, 0.0)
  for i in 0..<m {
    let a_base = i * k
    let c_base = i * n
    for p in 0..<k {
      let aip = a.data[a_base + p]
      if aip != 0.0 {
        let b_base = p * n
        for j in 0..<n {
          out[c_base + j] = out[c_base + j] + aip * b.data[b_base + j]
        }
      }
    }
  }
  Ok({ rows: m, cols: n, data: out, })
}

///|
/// Compute `A^T * B` without explicitly allocating `A^T`.
pub fn mat_t_mul(a : Matrix, b : Matrix) -> Result[Matrix, PlsError] {
  if a.rows != b.rows {
    return Err(
      InvalidDimension(
        "mat_t_mul incompatible row counts: " +
        a.rows.to_string() +
        " vs " +
        b.rows.to_string(),
      ),
    )
  }
  let m = a.cols
  let k = a.rows
  let n = b.cols
  let out = Array::make(m * n, 0.0)
  for r in 0..<k {
    let a_base = r * m
    let b_base = r * n
    for i in 0..<m {
      let ari = a.data[a_base + i]
      if ari != 0.0 {
        let c_base = i * n
        for j in 0..<n {
          out[c_base + j] = out[c_base + j] + ari * b.data[b_base + j]
        }
      }
    }
  }
  Ok({ rows: m, cols: n, data: out, })
}

///|
/// Compute `A * B^T` without explicitly allocating `B^T`.
pub fn mat_mul_t(a : Matrix, b : Matrix) -> Result[Matrix, PlsError] {
  if a.cols != b.cols {
    return Err(
      InvalidDimension(
        "mat_mul_t incompatible col counts: " +
        a.cols.to_string() +
        " vs " +
        b.cols.to_string(),
      ),
    )
  }
  let m = a.rows
  let k = a.cols
  let n = b.rows
  let out = Array::make(m * n, 0.0)
  for i in 0..<m {
    let a_base = i * k
    let c_base = i * n
    for j in 0..<n {
      let b_base = j * k
      let mut acc = 0.0
      for p in 0..<k {
        acc = acc + a.data[a_base + p] * b.data[b_base + p]
      }
      out[c_base + j] = acc
    }
  }
  Ok({ rows: m, cols: n, data: out, })
}

///|
/// Matrix-vector product `A * v`.
pub fn mat_vec_mul(
  a : Matrix,
  v : Array[Double],
) -> Result[Array[Double], PlsError] {
  if a.cols != v.length() {
    return Err(
      InvalidDimension(
        "mat_vec_mul mismatch: matrix cols " +
        a.cols.to_string() +
        " vs vec len " +
        v.length().to_string(),
      ),
    )
  }
  let out = Array::make(a.rows, 0.0)
  for i in 0..<a.rows {
    let base = i * a.cols
    let mut acc = 0.0
    for j in 0..<a.cols {
      acc = acc + a.data[base + j] * v[j]
    }
    out[i] = acc
  }
  Ok(out)
}

///|
/// Transposed matrix-vector product `A^T * v`.
pub fn mat_t_vec_mul(
  a : Matrix,
  v : Array[Double],
) -> Result[Array[Double], PlsError] {
  if a.rows != v.length() {
    return Err(
      InvalidDimension(
        "mat_t_vec_mul mismatch: matrix rows " +
        a.rows.to_string() +
        " vs vec len " +
        v.length().to_string(),
      ),
    )
  }
  let out = Array::make(a.cols, 0.0)
  for i in 0..<a.rows {
    let vi = v[i]
    if vi != 0.0 {
      let base = i * a.cols
      for j in 0..<a.cols {
        out[j] = out[j] + a.data[base + j] * vi
      }
    }
  }
  Ok(out)
}

///|
/// Elementwise matrix subtraction `A - B`.
pub fn mat_sub(a : Matrix, b : Matrix) -> Result[Matrix, PlsError] {
  if a.rows != b.rows || a.cols != b.cols {
    return Err(InvalidDimension("mat_sub shape mismatch"))
  }
  let out = Array::make(a.data.length(), 0.0)
  for i in 0..<a.data.length() {
    out[i] = a.data[i] - b.data[i]
  }
  Ok({ rows: a.rows, cols: a.cols, data: out, })
}

///|
/// Elementwise matrix addition `A + B`.
pub fn mat_add(a : Matrix, b : Matrix) -> Result[Matrix, PlsError] {
  if a.rows != b.rows || a.cols != b.cols {
    return Err(InvalidDimension("mat_add shape mismatch"))
  }
  let out = Array::make(a.data.length(), 0.0)
  for i in 0..<a.data.length() {
    out[i] = a.data[i] + b.data[i]
  }
  Ok({ rows: a.rows, cols: a.cols, data: out, })
}

///|
/// Scalar multiplication `alpha * A`.
pub fn mat_scale(a : Matrix, alpha : Double) -> Result[Matrix, PlsError] {
  if !is_finite(alpha) {
    return Err(InvalidParameters("mat_scale scalar must be finite"))
  }
  let out = Array::make(a.data.length(), 0.0)
  for i in 0..<a.data.length() {
    out[i] = a.data[i] * alpha
  }
  Ok({ rows: a.rows, cols: a.cols, data: out, })
}

///|
/// Pre-factored dense `n x n` LU decomposition with partial pivoting (`P * A = L * U`).
#derive(Debug, Eq, ToJson)
pub(all) struct LuFactor {
  n : Int32
  lu : Array[Double]
  pivots : Array[Int32]
  min_pivot : Double
  max_pivot : Double
}

///|
/// Factorize a square dense matrix via Gaussian elimination with partial pivoting.
pub fn lu_factorize(a : Matrix) -> Result[LuFactor, PlsError] {
  if a.rows != a.cols || a.rows <= 0 {
    return Err(InvalidDimension("lu_factorize requires a square matrix"))
  }
  let n = a.rows
  let lu = a.data.copy()
  let mut max_entry = 0.0
  for v in lu {
    if !is_finite(v) {
      return Err(ConvergenceFailure("Non-finite entry in LU input matrix"))
    }
    let av = abs_f64(v)
    if av > max_entry {
      max_entry = av
    }
  }
  if max_entry == 0.0 {
    return Err(SingularMatrix("Zero matrix cannot be LU-factorized"))
  }
  let pivots = Array::makei(n, fn(i) { i })
  let tol = 1.0e-14 * max_entry
  let mut min_piv = max_entry
  let mut max_piv = 0.0

  for k in 0..<n {
    let mut best_row = k
    let mut best_abs = abs_f64(lu[k * n + k])
    for i in (k + 1)..<n {
      let av = abs_f64(lu[i * n + k])
      if av > best_abs {
        best_abs = av
        best_row = i
      }
    }
    if best_abs <= tol {
      return Err(
        SingularMatrix(
          "Singular matrix in LU factorization at column " + k.to_string(),
        ),
      )
    }
    if best_abs < min_piv {
      min_piv = best_abs
    }
    if best_abs > max_piv {
      max_piv = best_abs
    }
    if best_row != k {
      let tmp_p = pivots[k]
      pivots[k] = pivots[best_row]
      pivots[best_row] = tmp_p
      let r1 = k * n
      let r2 = best_row * n
      for j in 0..<n {
        let t = lu[r1 + j]
        lu[r1 + j] = lu[r2 + j]
        lu[r2 + j] = t
      }
    }
    let diag = lu[k * n + k]
    for i in (k + 1)..<n {
      let factor = lu[i * n + k] / diag
      lu[i * n + k] = factor
      let ri = i * n
      let rk = k * n
      for j in (k + 1)..<n {
        lu[ri + j] = lu[ri + j] - factor * lu[rk + j]
      }
    }
  }
  Ok({ n, lu, pivots, min_pivot: min_piv, max_pivot: max_piv, })
}

///|
/// Solve `A * x = rhs` using a pre-factored `LuFactor`.
pub fn LuFactor::solve_vec(
  self : LuFactor,
  rhs : Array[Double],
) -> Result[Array[Double], PlsError] {
  let n = self.n
  if rhs.length() != n {
    return Err(
      InvalidDimension(
        "LuFactor::solve_vec rhs length " +
        rhs.length().to_string() +
        " != " +
        n.to_string(),
      ),
    )
  }
  let y = Array::make(n, 0.0)
  for i in 0..<n {
    let mut s = rhs[self.pivots[i]]
    let ri = i * n
    for j in 0..<i {
      s = s - self.lu[ri + j] * y[j]
    }
    y[i] = s
  }
  let x = Array::make(n, 0.0)
  for idx in 0..<n {
    let i = n - 1 - idx
    let mut s = y[i]
    let ri = i * n
    for j in (i + 1)..<n {
      s = s - self.lu[ri + j] * x[j]
    }
    let xi = s / self.lu[ri + i]
    if !is_finite(xi) {
      return Err(
        ConvergenceFailure("Non-finite solution in LU back-substitution"),
      )
    }
    x[i] = xi
  }
  Ok(x)
}

///|
/// Solve `A * X = B` for dense right-hand side matrix `B`.
pub fn LuFactor::solve_mat(
  self : LuFactor,
  b : Matrix,
) -> Result[Matrix, PlsError] {
  if b.rows != self.n {
    return Err(InvalidDimension("LuFactor::solve_mat row count mismatch"))
  }
  let out = Array::make(self.n * b.cols, 0.0)
  for col_idx in 0..<b.cols {
    let rhs = Array::make(self.n, 0.0)
    for i in 0..<self.n {
      rhs[i] = b.data[i * b.cols + col_idx]
    }
    let sol = match self.solve_vec(rhs) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    for i in 0..<self.n {
      out[i * b.cols + col_idx] = sol[i]
    }
  }
  Ok({ rows: self.n, cols: b.cols, data: out, })
}

///|
/// Invert a nonsingular square matrix using pivoted LU factorization.
pub fn mat_inverse(a : Matrix) -> Result[Matrix, PlsError] {
  let lu = match lu_factorize(a) {
    Ok(f) => f
    Err(e) => return Err(e)
  }
  let eye = match Matrix::identity(a.rows) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  lu.solve_mat(eye)
}

///|
/// Cholesky decomposition `A = L * L^T` for a symmetric positive-definite matrix `A`.
pub fn cholesky_lower(a : Matrix) -> Result[Matrix, PlsError] {
  if a.rows != a.cols || a.rows <= 0 {
    return Err(InvalidDimension("cholesky_lower requires a square matrix"))
  }
  let n = a.rows
  let l = Array::make(n * n, 0.0)
  for i in 0..<n {
    for j in 0..<=i {
      let mut sum = a.data[i * n + j]
      for k in 0..<j {
        sum = sum - l[i * n + k] * l[j * n + k]
      }
      if i == j {
        if sum <= 1.0e-15 {
          return Err(
            SingularMatrix(
              "Matrix is not symmetric positive-definite in Cholesky at index " +
              i.to_string(),
            ),
          )
        }
        l[i * n + j] = sum.sqrt()
      } else {
        l[i * n + j] = sum / l[j * n + j]
      }
    }
  }
  Ok({ rows: n, cols: n, data: l, })
}

///|
/// Solve SPD linear system `A * x = b` via lower-triangular Cholesky factor `L`.
pub fn cholesky_solve_vec(
  l : Matrix,
  rhs : Array[Double],
) -> Result[Array[Double], PlsError] {
  let n = l.rows
  if l.rows != l.cols || rhs.length() != n {
    return Err(InvalidDimension("cholesky_solve_vec dimension mismatch"))
  }
  let y = Array::make(n, 0.0)
  for i in 0..<n {
    let mut s = rhs[i]
    for j in 0..<i {
      s = s - l.data[i * n + j] * y[j]
    }
    y[i] = s / l.data[i * n + i]
  }
  let x = Array::make(n, 0.0)
  for idx in 0..<n {
    let i = n - 1 - idx
    let mut s = y[i]
    for j in (i + 1)..<n {
      s = s - l.data[j * n + i] * x[j]
    }
    x[i] = s / l.data[i * n + i]
  }
  Ok(x)
}

///|
/// Symmetric eigendecomposition `A = V * diag(eigenvalues) * V^T` sorted descending.
#derive(Debug, Eq, ToJson)
pub(all) struct EigenResult {
  eigenvalues : Array[Double]
  eigenvectors : Matrix
}

///|
/// Real symmetric cyclic Jacobi eigendecomposition with descending eigenvalue ordering
/// and deterministic eigenvector sign canonicalization.
pub fn symmetric_eigen(a : Matrix) -> Result[EigenResult, PlsError] {
  if a.rows != a.cols || a.rows <= 0 {
    return Err(InvalidDimension("symmetric_eigen requires a square matrix"))
  }
  let n = a.rows
  let d = Array::make(n * n, 0.0)
  let mut max_asym = 0.0
  let mut scale = 0.0
  for i in 0..<n {
    for j in 0..<n {
      let aij = a.data[i * n + j]
      let aji = a.data[j * n + i]
      if !is_finite(aij) || !is_finite(aji) {
        return Err(ConvergenceFailure("Non-finite entry in symmetric_eigen"))
      }
      let asym = abs_f64(aij - aji)
      if asym > max_asym {
        max_asym = asym
      }
      let avg = 0.5 * (aij + aji)
      d[i * n + j] = avg
      let av = abs_f64(avg)
      if av > scale {
        scale = av
      }
    }
  }
  if scale > 0.0 && max_asym > 1.0e-7 * scale + 1.0e-11 {
    return Err(
      InvalidParameters(
        "Matrix passed to symmetric_eigen is not symmetric (max asymmetry = " +
        max_asym.to_string() +
        ")",
      ),
    )
  }

  let v = Array::make(n * n, 0.0)
  for i in 0..<n {
    v[i * n + i] = 1.0
  }

  if n > 1 && scale > 0.0 {
    let eps = 1.0e-15 * scale
    let max_sweeps = 120
    for _ in 0..<max_sweeps {
      let mut max_off = 0.0
      for p in 0..<(n - 1) {
        for q in (p + 1)..<n {
          let apq = abs_f64(d[p * n + q])
          if apq > max_off {
            max_off = apq
          }
        }
      }
      if max_off <= eps {
        break
      }
      for p in 0..<(n - 1) {
        for q in (p + 1)..<n {
          let apq = d[p * n + q]
          if abs_f64(apq) <= eps * 0.1 {
            continue
          }
          let app = d[p * n + p]
          let aqq = d[q * n + q]
          let tau = (aqq - app) / (2.0 * apq)
          let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
          } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
          }
          let c = 1.0 / (1.0 + t * t).sqrt()
          let s = t * c
          let h = t * apq
          d[p * n + p] = app - h
          d[q * n + q] = aqq + h
          d[p * n + q] = 0.0
          d[q * n + p] = 0.0

          for r in 0..<n {
            if r != p && r != q {
              let drp = d[r * n + p]
              let drq = d[r * n + q]
              let nrp = c * drp - s * drq
              let nrq = s * drp + c * drq
              d[r * n + p] = nrp
              d[p * n + r] = nrp
              d[r * n + q] = nrq
              d[q * n + r] = nrq
            }
            let vrp = v[r * n + p]
            let vrq = v[r * n + q]
            v[r * n + p] = c * vrp - s * vrq
            v[r * n + q] = s * vrp + c * vrq
          }
        }
      }
    }
  }

  let eigs = Array::makei(n, fn(i) { d[i * n + i] })
  let order = Array::makei(n, fn(i) { i })
  // Insertion sort descending by eigenvalue
  for i in 1..<n {
    let key = order[i]
    let key_val = eigs[key]
    let mut j = i - 1
    while j >= 0 && eigs[order[j]] < key_val {
      order[j + 1] = order[j]
      j = j - 1
    }
    order[j + 1] = key
  }

  let sorted_eigs = Array::make(n, 0.0)
  let sorted_v = Array::make(n * n, 0.0)
  for col_new in 0..<n {
    let col_old = order[col_new]
    sorted_eigs[col_new] = eigs[col_old]
    let mut max_abs = 0.0
    let mut sign_val = 1.0
    for row in 0..<n {
      let x = v[row * n + col_old]
      let ax = abs_f64(x)
      if ax > max_abs + 1.0e-15 {
        max_abs = ax
        sign_val = if x < 0.0 { -1.0 } else { 1.0 }
      }
    }
    for row in 0..<n {
      sorted_v[row * n + col_new] = v[row * n + col_old] * sign_val
    }
  }

  Ok({
    eigenvalues: sorted_eigs,
    eigenvectors: { rows: n, cols: n, data: sorted_v, },
  })
}

///|
/// Thin Singular Value Decomposition `A (m x n) = U (m x r) * diag(s) * Vt (r x n)`
/// with `r = min(m, n)` and singular values sorted descending.
#derive(Debug, Eq, ToJson)
pub(all) struct SvdResult {
  u : Matrix
  s : Array[Double]
  vt : Matrix
}

///|
/// Internal one-sided Hestenes-Jacobi thin SVD for tall/square matrices `m >= n`.
fn thin_svd_tall(a : Matrix) -> Result[SvdResult, PlsError] {
  let m = a.rows
  let n = a.cols
  // Column-major copies for fast inner products: b_cols[j][i] = A[i, j]
  let b_cols : Array[Array[Double]] = Array::makei(n, fn(j) {
    Array::makei(m, fn(i) { a.data[i * n + j] })
  })
  let v_cols : Array[Array[Double]] = Array::makei(n, fn(j) {
    Array::makei(n, fn(i) { if i == j { 1.0 } else { 0.0 } })
  })

  if n > 1 {
    let max_sweeps = 100
    let tol = 1.0e-14
    for _ in 0..<max_sweeps {
      let mut rotated = false
      for p in 0..<(n - 1) {
        for q in (p + 1)..<n {
          let bp = b_cols[p]
          let bq = b_cols[q]
          let mut aa = 0.0
          let mut bb = 0.0
          let mut ab = 0.0
          for i in 0..<m {
            let x = bp[i]
            let y = bq[i]
            aa = aa + x * x
            bb = bb + y * y
            ab = ab + x * y
          }
          let denom = (aa * bb).sqrt()
          if denom == 0.0 || abs_f64(ab) <= tol * denom {
            continue
          }
          rotated = true
          let tau = (bb - aa) / (2.0 * ab)
          let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
          } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
          }
          let c = 1.0 / (1.0 + t * t).sqrt()
          let s = t * c
          for i in 0..<m {
            let x = bp[i]
            let y = bq[i]
            bp[i] = c * x - s * y
            bq[i] = s * x + c * y
          }
          let vp = v_cols[p]
          let vq = v_cols[q]
          for i in 0..<n {
            let x = vp[i]
            let y = vq[i]
            vp[i] = c * x - s * y
            vq[i] = s * x + c * y
          }
        }
      }
      if !rotated {
        break
      }
    }
  }

  let norms = Array::makei(n, fn(j) { vec_norm2(b_cols[j]) })
  let order = Array::makei(n, fn(j) { j })
  for i in 1..<n {
    let key = order[i]
    let key_val = norms[key]
    let mut j = i - 1
    while j >= 0 && norms[order[j]] < key_val {
      order[j + 1] = order[j]
      j = j - 1
    }
    order[j + 1] = key
  }

  let s_out = Array::make(n, 0.0)
  let u_cols : Array[Array[Double]] = []
  let vt_data = Array::make(n * n, 0.0)
  let max_s = if n > 0 { norms[order[0]] } else { 0.0 }
  let zero_thresh = 1.0e-14 * max_f64(1.0, max_s)

  for k in 0..<n {
    let old_j = order[k]
    let sk = norms[old_j]
    s_out[k] = sk
    let vk = v_cols[old_j]
    let uk = Array::make(m, 0.0)
    if sk > zero_thresh {
      let bk = b_cols[old_j]
      for i in 0..<m {
        uk[i] = bk[i] / sk
      }
      // Two-pass Gram-Schmidt against previous u_cols for full machine precision
      for _ in 0..<2 {
        for prev in 0..<u_cols.length() {
          let up = u_cols[prev]
          let mut proj = 0.0
          for i in 0..<m {
            proj = proj + uk[i] * up[i]
          }
          for i in 0..<m {
            uk[i] = uk[i] - proj * up[i]
          }
        }
      }
      let un = vec_norm2(uk)
      if un > 0.0 {
        for i in 0..<m {
          uk[i] = uk[i] / un
        }
      }
    } else {
      // Complete orthonormal column from canonical basis
      let mut found = false
      for basis_idx in 0..<m {
        if found {
          break
        }
        for i in 0..<m {
          uk[i] = if i == basis_idx { 1.0 } else { 0.0 }
        }
        for _ in 0..<2 {
          for prev in 0..<u_cols.length() {
            let up = u_cols[prev]
            let mut proj = 0.0
            for i in 0..<m {
              proj = proj + uk[i] * up[i]
            }
            for i in 0..<m {
              uk[i] = uk[i] - proj * up[i]
            }
          }
        }
        let un = vec_norm2(uk)
        if un > 1.0e-8 {
          for i in 0..<m {
            uk[i] = uk[i] / un
          }
          found = true
        }
      }
    }

    // Deterministic sign canonicalization: largest-magnitude entry of uk positive
    let mut max_abs = 0.0
    let mut sgn = 1.0
    for i in 0..<m {
      let av = abs_f64(uk[i])
      if av > max_abs + 1.0e-15 {
        max_abs = av
        sgn = if uk[i] < 0.0 { -1.0 } else { 1.0 }
      }
    }
    for i in 0..<m {
      uk[i] = uk[i] * sgn
    }
    u_cols.push(uk)
    for j in 0..<n {
      vt_data[k * n + j] = vk[j] * sgn
    }
  }

  let u_data = Array::make(m * n, 0.0)
  for k in 0..<n {
    let uk = u_cols[k]
    for i in 0..<m {
      u_data[i * n + k] = uk[i]
    }
  }
  Ok({
    u: { rows: m, cols: n, data: u_data, },
    s: s_out,
    vt: { rows: n, cols: n, data: vt_data, },
  })
}

///|
/// Compute thin SVD `A = U * diag(s) * Vt` for arbitrary aspect ratio (`m >= n` or wide `m < n`)
/// via one-sided Hestenes-Jacobi without squaring the condition number.
pub fn thin_svd(a : Matrix) -> Result[SvdResult, PlsError] {
  if a.rows <= 0 || a.cols <= 0 {
    return Err(InvalidDimension("thin_svd requires positive matrix dimensions"))
  }
  if a.rows >= a.cols {
    thin_svd_tall(a)
  } else {
    // Wide matrix m < n: compute thin SVD of A^T = U_t * diag(s) * V_t^T
    // Then A = V_t * diag(s) * U_t^T
    let at = a.transpose()
    let svd_t = match thin_svd_tall(at) {
      Ok(r) => r
      Err(e) => return Err(e)
    }
    let m = a.rows
    let n = a.cols
    let u_mat = svd_t.vt.transpose()
    let vt_mat = svd_t.u.transpose()
    // Re-canonicalize signs on U columns so wide & tall follow identical sign rule
    let u_data = u_mat.data.copy()
    let vt_data = vt_mat.data.copy()
    for k in 0..<m {
      let mut max_abs = 0.0
      let mut sgn = 1.0
      for i in 0..<m {
        let val = u_data[i * m + k]
        let av = abs_f64(val)
        if av > max_abs + 1.0e-15 {
          max_abs = av
          sgn = if val < 0.0 { -1.0 } else { 1.0 }
        }
      }
      if sgn < 0.0 {
        for i in 0..<m {
          u_data[i * m + k] = -u_data[i * m + k]
        }
        for j in 0..<n {
          vt_data[k * n + j] = -vt_data[k * n + j]
        }
      }
    }
    Ok({
      u: { rows: m, cols: m, data: u_data, },
      s: svd_t.s,
      vt: { rows: m, cols: n, data: vt_data, },
    })
  }
}

///|
/// Deterministic SplitMix64 pseudo-random number generator (identical across JS, Wasm-GC, and Native).
#derive(Debug, Eq, ToJson)
pub(all) struct SplitMix64 {
  mut state : UInt64
}

///|
/// Create a new SplitMix64 PRNG from a 64-bit seed.
pub fn SplitMix64::new(seed : UInt64) -> SplitMix64 {
  { state: seed, }
}

///|
/// Advance SplitMix64 state and return the next 64-bit unsigned integer.
pub fn SplitMix64::next_u64(self : SplitMix64) -> UInt64 {
  self.state = self.state + 0x9e3779b97f4a7c15UL
  let mut z = self.state
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL
  z ^ (z >> 31)
}

///|
/// Draw a uniform floating-point deviate in `(0, 1)`.
pub fn SplitMix64::next_uniform(self : SplitMix64) -> Double {
  let u = self.next_u64() >> 11
  (u.to_double() + 0.5) / 9007199254740992.0
}

///|
/// Draw a standard normal `N(0, 1)` deviate via Box-Muller transform.
pub fn SplitMix64::next_gaussian(self : SplitMix64) -> Double {
  let u1 = clamp_f64(self.next_uniform(), 1.0e-15, 1.0 - 1.0e-15)
  let u2 = self.next_uniform()
  (-2.0 * @math.ln(u1)).sqrt() * @math.cos(2.0 * PI * u2)
}

///|
/// Clean-room computation of `ln(Gamma(x))` for `x > 0` via reflection (`x < 0.5`),
/// exact recurrence shifting (`z = x + m >= 10.0`), and the Euler-Maclaurin / Stirling
/// asymptotic series with exact rational Bernoulli numbers `B_{2k}` (accurate to `< 1e-15`).
pub fn lgamma(x : Double) -> Result[Double, PlsError] {
  if !is_finite(x) || x <= 0.0 {
    return Err(InvalidParameters("lgamma requires finite x > 0"))
  }
  if x < 0.5 {
    let lg1 = match lgamma(1.0 - x) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    return Ok(@math.ln(PI / @math.sin(PI * x)) - lg1)
  }
  // Shift upward via Gamma(z + 1) = z * Gamma(z) until z >= 10.0
  let mut z = x
  let mut shift_log = 0.0
  while z < 10.0 {
    shift_log = shift_log + @math.ln(z)
    z = z + 1.0
  }
  // Stirling asymptotic series: sum_{k=1}^8 B_{2k} / (2k * (2k - 1) * z^(2k - 1))
  // Exact rational coefficients: B_2/2=1/12, B_4/12=-1/360, B_6/30=1/1260, B_8/56=-1/1680,
  // B_10/90=1/1188, B_12/132=-691/360360, B_14/182=1/156, B_16/240=-3617/122400
  let inv_z = 1.0 / z
  let inv_z2 = inv_z * inv_z
  let tail = inv_z *
    (
      1.0 / 12.0 +
      inv_z2 *
      (
        -1.0 / 360.0 +
        inv_z2 *
        (
          1.0 / 1260.0 +
          inv_z2 *
          (
            -1.0 / 1680.0 +
            inv_z2 *
            (
              1.0 / 1188.0 +
              inv_z2 *
              (
                -691.0 / 360360.0 +
                inv_z2 * (1.0 / 156.0 + inv_z2 * (-3617.0 / 122400.0))
              )
            )
          )
        )
      )
    )
  let stirling = (z - 0.5) * @math.ln(z) - z + 0.5 * @math.ln(2.0 * PI) + tail
  Ok(stirling - shift_log)
}

///|
/// Return the `step`-th (`step >= 1`) numerator coefficient `d_step` in the public-domain
/// NIST DLMF 8.17.22 / Abramowitz & Stegun 26.5.8 continued fraction for `I_x(a, b)`.
fn dlmf_beta_cf_coeff(
  a : Double,
  b : Double,
  x : Double,
  step : Int32,
) -> Double {
  if step % 2 == 1 {
    let k = (step / 2).to_double()
    let two_k = 2.0 * k
    -((a + k) * (a + b + k) * x) / ((a + two_k) * (a + two_k + 1.0))
  } else {
    let k = (step / 2).to_double()
    let two_k = 2.0 * k
    k * (b - k) * x / ((a + two_k - 1.0) * (a + two_k))
  }
}

///|
/// Clean-room evaluation of the NIST DLMF 8.17.22 continued fraction `1 / (1 + d_1 / (1 + d_2 / ...))`
/// via standard Lentz (1976) / Thompson-Barnett (1986) convergent ratios.
fn incomplete_beta_cf(a : Double, b : Double, x : Double) -> Double {
  let tiny = 1.0e-300
  let eps = 1.0e-14
  // State after initial step (a_1 = 1, b_1 = 1) for 1 / (1 + d_1 / (1 + d_2 / ...)):
  // value = 1, conv_d = 1, conv_c = 1 / tiny (represents C_1 = 1 + 1 / tiny)
  let mut conv_d = 1.0
  let mut conv_c = 1.0 / tiny
  let mut value = 1.0
  for step in 1..<=600 {
    let coeff = dlmf_beta_cf_coeff(a, b, x, step)
    let next_d = 1.0 + coeff * conv_d
    conv_d = if abs_f64(next_d) < tiny { 1.0 / tiny } else { 1.0 / next_d }
    let next_c = 1.0 + coeff / conv_c
    conv_c = if abs_f64(next_c) < tiny { tiny } else { next_c }
    let factor = conv_c * conv_d
    value = value * factor
    if step >= 2 && abs_f64(factor - 1.0) < eps {
      break
    }
  }
  value
}

///|
/// Regularized incomplete beta function `I_x(a, b)` for `0 <= x <= 1`, `a > 0`, `b > 0`.
pub fn regularized_incomplete_beta(
  x : Double,
  a : Double,
  b : Double,
) -> Result[Double, PlsError] {
  if !is_finite(x) || !is_finite(a) || !is_finite(b) || a <= 0.0 || b <= 0.0 {
    return Err(
      InvalidParameters(
        "regularized_incomplete_beta requires finite a > 0, b > 0",
      ),
    )
  }
  if x <= 0.0 {
    return Ok(0.0)
  }
  if x >= 1.0 {
    return Ok(1.0)
  }
  let lg_ab = match lgamma(a + b) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let lg_a = match lgamma(a) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let lg_b = match lgamma(b) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let bt = @math.exp(
    lg_ab - lg_a - lg_b + a * @math.ln(x) + b * @math.ln(1.0 - x),
  )
  if x < (a + 1.0) / (a + b + 2.0) {
    Ok(bt * incomplete_beta_cf(a, b, x) / a)
  } else {
    Ok(1.0 - bt * incomplete_beta_cf(b, a, 1.0 - x) / b)
  }
}

///|
/// Cumulative distribution function of Fisher's `F(d1, d2)` distribution.
pub fn f_dist_cdf(
  x : Double,
  d1 : Double,
  d2 : Double,
) -> Result[Double, PlsError] {
  if !is_finite(x) || !is_finite(d1) || !is_finite(d2) || d1 <= 0.0 || d2 <= 0.0 {
    return Err(InvalidParameters("f_dist_cdf requires finite d1 > 0, d2 > 0"))
  }
  if x <= 0.0 {
    return Ok(0.0)
  }
  let u = d1 * x / (d1 * x + d2)
  regularized_incomplete_beta(u, 0.5 * d1, 0.5 * d2)
}

///|
/// Exact inverse CDF (quantile `F_p(d1, d2)`) of Fisher's `F(d1, d2)` distribution
/// via bracketed bisection on `I_u(d1/2, d2/2) = p` (accurate to `< 1e-12`).
pub fn f_dist_quantile(
  p : Double,
  d1 : Double,
  d2 : Double,
) -> Result[Double, PlsError] {
  if !is_finite(p) || p <= 0.0 || p >= 1.0 || d1 <= 0.0 || d2 <= 0.0 {
    return Err(
      InvalidParameters(
        "f_dist_quantile requires 0 < p < 1 and positive degrees of freedom",
      ),
    )
  }
  let a = 0.5 * d1
  let b = 0.5 * d2
  let mut lo = 0.0
  let mut hi = 1.0
  for _ in 0..<100 {
    let mid = 0.5 * (lo + hi)
    let cdf = match regularized_incomplete_beta(mid, a, b) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    if cdf < p {
      lo = mid
    } else {
      hi = mid
    }
    if hi - lo < 1.0e-15 {
      break
    }
  }
  let u = 0.5 * (lo + hi)
  if u >= 1.0 - 1.0e-15 {
    return Err(ConvergenceFailure("F-distribution quantile overflow"))
  }
  Ok(d2 * u / (d1 * (1.0 - u)))
}

///|
/// High-precision clean-room standard normal quantile `Phi^{-1}(p)` via symmetry,
/// monotone bracketed bisection on `normal_cdf`, and safeguarded Halley's method
/// (zero third-party polynomial coefficient tables; accurate to `< 1e-14`).
pub fn normal_quantile(p : Double) -> Result[Double, PlsError] {
  if !is_finite(p) || p <= 0.0 || p >= 1.0 {
    return Err(InvalidParameters("normal_quantile requires 0 < p < 1"))
  }
  if p == 0.5 {
    return Ok(0.0)
  }
  let sign = if p < 0.5 { -1.0 } else { 1.0 }
  let q = if p < 0.5 { 1.0 - p } else { p }

  // Bracket root of Phi(x) = q in [lo, hi] with lo >= 0
  let mut lo = 0.0
  let mut hi = 1.0
  while normal_cdf(hi) < q && hi < 40.0 {
    lo = hi
    hi = hi * 2.0
  }
  // Narrow bracket to < 1e-7 before cubic Halley refinement
  for _ in 0..<28 {
    let mid = 0.5 * (lo + hi)
    if normal_cdf(mid) < q {
      lo = mid
    } else {
      hi = mid
    }
  }
  let mut x = 0.5 * (lo + hi)
  let inv_sqrt_2pi = 1.0 / (2.0 * PI).sqrt()
  for _ in 0..<8 {
    let err = normal_cdf(x) - q
    if abs_f64(err) < 1.0e-15 {
      break
    }
    if err < 0.0 {
      lo = x
    } else {
      hi = x
    }
    let pdf = inv_sqrt_2pi * @math.exp(-0.5 * x * x)
    if pdf <= 1.0e-300 {
      x = 0.5 * (lo + hi)
      continue
    }
    let r = err / pdf
    let denom = 1.0 + 0.5 * x * r
    let step = if abs_f64(denom) > 1.0e-12 { r / denom } else { r }
    let cand = x - step
    x = if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) }
    if abs_f64(step) < 1.0e-15 * max_f64(1.0, abs_f64(x)) {
      break
    }
  }
  Ok(sign * x)
}

///|
/// High-precision error function `erf(x)` (series for `|x| < 3.5`, continued fraction for `|x| >= 3.5`).
fn erf_approx(x : Double) -> Double {
  let ax = abs_f64(x)
  let sgn = if x < 0.0 { -1.0 } else { 1.0 }
  if ax == 0.0 {
    return 0.0
  }
  let val = if ax < 3.5 {
    // Maclaurin series: erf(z) = (2/sqrt(pi)) * exp(-z^2) * sum_{k=0}^inf (2^k * z^(2k+1)) / (1*3*...*(2k+1))
    let z2 = ax * ax
    let mut term = ax
    let mut sum = term
    for k in 1..<=80 {
      term = term * 2.0 * z2 / (2 * k + 1).to_double()
      sum = sum + term
      if term <= 1.0e-16 * sum {
        break
      }
    }
    2.0 / PI.sqrt() * @math.exp(-z2) * sum
  } else {
    // Continued fraction for erfc(ax): erfc(z) = (exp(-z^2) / sqrt(pi)) * 1 / (z + (1/2)/(z + (2/2)/(z + ...)))
    let mut b = ax + 0.0
    let mut c = 1.0e30
    let mut d = 1.0 / b
    let mut h = d
    for k in 1..<=60 {
      let an = 0.5 * k.to_double()
      b = ax
      d = b + an * d
      if abs_f64(d) < 1.0e-300 {
        d = 1.0e-300
      }
      c = b + an / c
      if abs_f64(c) < 1.0e-300 {
        c = 1.0e-300
      }
      d = 1.0 / d
      let del = d * c
      h = h * del
      if abs_f64(del - 1.0) < 1.0e-15 {
        break
      }
    }
    1.0 - @math.exp(-ax * ax) * h / PI.sqrt()
  }
  sgn * val
}

///|
/// Standard normal CDF `Phi(x)` accurate to `< 1e-14`.
pub fn normal_cdf(x : Double) -> Double {
  0.5 * (1.0 + erf_approx(x / 2.0.sqrt()))
}
