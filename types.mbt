///|
/// Default numerical tolerance for rank/orthogonality checks.
pub const PLS_EPS : Double = 1.0e-12

///|
/// Mathematical constant pi.
pub const PI : Double = 3.14159265358979323846

///|
/// Structured error diagnostics returned across dense linear algebra,
/// preprocessing, SIMPLS/NIPALS PLS, FastICA, PCA process monitoring,
/// fail-closed CSV/chemometric table parsing, and audit gates.
#derive(Debug, Eq, ToJson)
pub(all) enum PlsError {
  /// Invalid matrix dimensions or incompatible shapes.
  InvalidDimension(String)
  /// Invalid hyperparameter, scaling, or algorithm configuration.
  InvalidParameters(String)
  /// Fail-closed CSV/table parse error with 1-based line number.
  ParseError(Int32, String)
  /// Fail-closed unrecognized or unsupported semantic directive with 1-based line number.
  UnsupportedDirective(Int32, String)
  /// Singular, rank-deficient, or non-positive-definite linear system.
  SingularMatrix(String)
  /// Iterative solver failed to converge within max_iter or produced non-finite values.
  ConvergenceFailure(String)
  /// Independent audit certificate or snapshot diff gate failure.
  AuditFailure(String)
}

///|
/// Return a human-readable diagnostic message for `PlsError`.
pub fn PlsError::to_string(self : PlsError) -> String {
  match self {
    InvalidDimension(msg) => "InvalidDimension: " + msg
    InvalidParameters(msg) => "InvalidParameters: " + msg
    ParseError(line, msg) => "ParseError(line " + line.to_string() + "): " + msg
    UnsupportedDirective(line, msg) =>
      "UnsupportedDirective(line " + line.to_string() + "): " + msg
    SingularMatrix(msg) => "SingularMatrix: " + msg
    ConvergenceFailure(msg) => "ConvergenceFailure: " + msg
    AuditFailure(msg) => "AuditFailure: " + msg
  }
}

///|
/// Return the absolute value of a `Double`.
pub fn abs_f64(x : Double) -> Double {
  if x < 0.0 {
    -x
  } else {
    x
  }
}

///|
/// Return `true` iff `x` is finite (neither NaN nor +/-Inf).
pub fn is_finite(x : Double) -> Bool {
  !x.is_nan() && !x.is_inf()
}

///|
/// Return the smaller of two finite `Double` values.
pub fn min_f64(a : Double, b : Double) -> Double {
  if a < b {
    a
  } else {
    b
  }
}

///|
/// Return the larger of two finite `Double` values.
pub fn max_f64(a : Double, b : Double) -> Double {
  if a > b {
    a
  } else {
    b
  }
}

///|
/// Clamp `x` into `[lo, hi]`.
pub fn clamp_f64(x : Double, lo : Double, hi : Double) -> Double {
  if x < lo {
    lo
  } else if x > hi {
    hi
  } else {
    x
  }
}

///|
/// Row-major dense real matrix (`rows x cols`).
#derive(Debug, Eq, ToJson)
pub(all) struct Matrix {
  rows : Int32
  cols : Int32
  data : Array[Double]
}

///|
/// Construct a validated dense matrix, rejecting non-positive dimensions,
/// mismatched buffer length, or non-finite entries (NaN / Inf).
pub fn Matrix::new(
  rows : Int32,
  cols : Int32,
  data : Array[Double],
) -> Result[Matrix, PlsError] {
  if rows <= 0 || cols <= 0 {
    return Err(
      InvalidDimension(
        "Matrix dimensions must be positive (got " +
        rows.to_string() +
        "x" +
        cols.to_string() +
        ")",
      ),
    )
  }
  if data.length() != rows * cols {
    return Err(
      InvalidDimension(
        "Matrix data length " +
        data.length().to_string() +
        " does not match " +
        rows.to_string() +
        "x" +
        cols.to_string(),
      ),
    )
  }
  for i in 0..<data.length() {
    if !is_finite(data[i]) {
      return Err(
        InvalidParameters(
          "Matrix contains non-finite value at flat index " + i.to_string(),
        ),
      )
    }
  }
  Ok({ rows, cols, data: data.copy(), })
}

///|
/// Construct a validated dense matrix from an array of equal-length rows.
pub fn Matrix::from_rows(
  rows_data : Array[Array[Double]],
) -> Result[Matrix, PlsError] {
  let r = rows_data.length()
  if r == 0 {
    return Err(InvalidDimension("Cannot construct Matrix from empty row list"))
  }
  let c = rows_data[0].length()
  if c == 0 {
    return Err(InvalidDimension("Cannot construct Matrix with 0 columns"))
  }
  let flat : Array[Double] = Array::make(r * c, 0.0)
  for i in 0..<r {
    let row = rows_data[i]
    if row.length() != c {
      return Err(
        InvalidDimension(
          "Ragged row " +
          i.to_string() +
          ": expected " +
          c.to_string() +
          " columns, got " +
          row.length().to_string(),
        ),
      )
    }
    for j in 0..<c {
      let v = row[j]
      if !is_finite(v) {
        return Err(
          InvalidParameters(
            "Non-finite value at (" + i.to_string() + ", " + j.to_string() + ")",
          ),
        )
      }
      flat[i * c + j] = v
    }
  }
  Ok({ rows: r, cols: c, data: flat, })
}

///|
/// Construct a `rows x cols` zero matrix (falls back to empty invalid check via Result).
pub fn Matrix::zeros(rows : Int32, cols : Int32) -> Result[Matrix, PlsError] {
  if rows <= 0 || cols <= 0 {
    return Err(InvalidDimension("Matrix::zeros requires positive dimensions"))
  }
  Ok({ rows, cols, data: Array::make(rows * cols, 0.0), })
}

///|
/// Construct an `n x n` identity matrix.
pub fn Matrix::identity(n : Int32) -> Result[Matrix, PlsError] {
  if n <= 0 {
    return Err(InvalidDimension("Matrix::identity requires n > 0"))
  }
  let data = Array::make(n * n, 0.0)
  for i in 0..<n {
    data[i * n + i] = 1.0
  }
  Ok({ rows: n, cols: n, data, })
}

///|
/// Construct a column vector (`n x 1` matrix) from an array of finite values.
pub fn Matrix::from_col(values : Array[Double]) -> Result[Matrix, PlsError] {
  Matrix::new(values.length(), 1, values)
}

///|
/// Bounds-checked element accessor `(r, c)`.
pub fn Matrix::get(
  self : Matrix,
  r : Int32,
  c : Int32,
) -> Result[Double, PlsError] {
  if r < 0 || r >= self.rows || c < 0 || c >= self.cols {
    return Err(
      InvalidDimension(
        "Index (" +
        r.to_string() +
        ", " +
        c.to_string() +
        ") out of bounds for " +
        self.rows.to_string() +
        "x" +
        self.cols.to_string(),
      ),
    )
  }
  Ok(self.data[r * self.cols + c])
}

///|
/// Extract row `r` as a newly allocated `Array[Double]`.
pub fn Matrix::row(self : Matrix, r : Int32) -> Result[Array[Double], PlsError] {
  if r < 0 || r >= self.rows {
    return Err(
      InvalidDimension(
        "Row index " +
        r.to_string() +
        " out of bounds for " +
        self.rows.to_string(),
      ),
    )
  }
  let out = Array::make(self.cols, 0.0)
  let base = r * self.cols
  for j in 0..<self.cols {
    out[j] = self.data[base + j]
  }
  Ok(out)
}

///|
/// Extract column `c` as a newly allocated `Array[Double]`.
pub fn Matrix::col(self : Matrix, c : Int32) -> Result[Array[Double], PlsError] {
  if c < 0 || c >= self.cols {
    return Err(
      InvalidDimension(
        "Column index " +
        c.to_string() +
        " out of bounds for " +
        self.cols.to_string(),
      ),
    )
  }
  let out = Array::make(self.rows, 0.0)
  for i in 0..<self.rows {
    out[i] = self.data[i * self.cols + c]
  }
  Ok(out)
}

///|
/// Extract a subset of rows by indices into a new `Matrix`.
pub fn Matrix::select_rows(
  self : Matrix,
  indices : Array[Int32],
) -> Result[Matrix, PlsError] {
  let n = indices.length()
  if n == 0 {
    return Err(InvalidDimension("select_rows requires at least one row index"))
  }
  let flat = Array::make(n * self.cols, 0.0)
  for k in 0..<n {
    let r = indices[k]
    if r < 0 || r >= self.rows {
      return Err(
        InvalidDimension(
          "Row index " + r.to_string() + " out of bounds in select_rows",
        ),
      )
    }
    let src_base = r * self.cols
    let dst_base = k * self.cols
    for j in 0..<self.cols {
      flat[dst_base + j] = self.data[src_base + j]
    }
  }
  Ok({ rows: n, cols: self.cols, data: flat, })
}

///|
/// Return the transpose `self^T`.
pub fn Matrix::transpose(self : Matrix) -> Matrix {
  let out = Array::make(self.rows * self.cols, 0.0)
  for i in 0..<self.rows {
    let base = i * self.cols
    for j in 0..<self.cols {
      out[j * self.rows + i] = self.data[base + j]
    }
  }
  { rows: self.cols, cols: self.rows, data: out, }
}

///|
/// Return the Frobenius norm `||self||_F`.
pub fn Matrix::frobenius_norm(self : Matrix) -> Double {
  let mut sum_sq = 0.0
  for v in self.data {
    sum_sq = sum_sq + v * v
  }
  sum_sq.sqrt()
}

///|
/// Return the squared Frobenius norm `||self||_F^2`.
pub fn Matrix::frobenius_norm_sq(self : Matrix) -> Double {
  let mut sum_sq = 0.0
  for v in self.data {
    sum_sq = sum_sq + v * v
  }
  sum_sq
}

///|
/// Return the maximum absolute entrywise difference `max_{i,j} |self[i,j] - other[i,j]|`.
pub fn Matrix::max_abs_diff(
  self : Matrix,
  other : Matrix,
) -> Result[Double, PlsError] {
  if self.rows != other.rows || self.cols != other.cols {
    return Err(
      InvalidDimension(
        "max_abs_diff shape mismatch: " +
        self.rows.to_string() +
        "x" +
        self.cols.to_string() +
        " vs " +
        other.rows.to_string() +
        "x" +
        other.cols.to_string(),
      ),
    )
  }
  let mut max_d = 0.0
  for i in 0..<self.data.length() {
    let d = abs_f64(self.data[i] - other.data[i])
    if d > max_d {
      max_d = d
    }
  }
  Ok(max_d)
}

///|
/// Feature scaling strategy applied before PLS or PCA modeling.
#derive(Debug, Eq, ToJson)
pub(all) enum ScalingMode {
  /// Subtract column mean only (`scale = 1.0`).
  MeanCenter
  /// Subtract column mean and divide by sample standard deviation (`ddof = 1`, matching scikit-learn `scale=True`).
  AutoScale
  /// Subtract column mean and divide by square root of sample standard deviation (`sqrt(std)`), standard in NMR/MS chemometrics.
  Pareto
}

///|
/// Partial Least Squares decomposition algorithm.
#derive(Debug, Eq, ToJson)
pub(all) enum PlsAlgorithm {
  /// Wold NIPALS regression-mode deflation (aligned with `scikit-learn` `PLSRegression`).
  Nipals
  /// de Jong (1993) SIMPLS with Gram-Schmidt deflated orthonormal X-scores (`T^T T = I`).
  Simpls
}

///|
/// Cross-validation splitting strategy for latent component selection.
#derive(Debug, Eq, ToJson)
pub(all) enum CvStrategy {
  /// Deterministic K-fold cross-validation (`k >= 2`, optional SplitMix64 shuffle seed).
  KFold(Int32, UInt64?)
  /// Exhaustive Leave-One-Out cross-validation (`k = n`).
  LeaveOneOut
}

///|
/// FastICA optimization schedule.
#derive(Debug, Eq, ToJson)
pub(all) enum FastIcaAlgorithm {
  /// Symmetric (parallel) fixed-point updates with `(W W^T)^(-1/2) W` decorrelation.
  Parallel
  /// Sequential (deflationary) component-by-component extraction with Gram-Schmidt orthogonalization.
  Deflation
}

///|
/// Non-quadratic negentropy contrast function `G(u)` with `g = G'` and `g' = G''`.
#derive(Debug, Eq, ToJson)
pub(all) enum FastIcaContrast {
  /// `g(u) = tanh(alpha * u)`, `g'(u) = alpha * (1 - tanh^2(alpha * u))`, with `1.0 <= alpha <= 2.0`.
  LogCosh(Double)
  /// `g(u) = u * exp(-u^2 / 2)`, `g'(u) = (1 - u^2) * exp(-u^2 / 2)`.
  Exp
  /// `g(u) = u^3`, `g'(u) = 3 * u^2`.
  Cube
}

///|
/// Human-readable label for `ScalingMode`.
pub fn ScalingMode::to_string(self : ScalingMode) -> String {
  match self {
    MeanCenter => "MeanCenter"
    AutoScale => "AutoScale"
    Pareto => "Pareto"
  }
}

///|
/// Human-readable label for `PlsAlgorithm`.
pub fn PlsAlgorithm::to_string(self : PlsAlgorithm) -> String {
  match self {
    Nipals => "NIPALS"
    Simpls => "SIMPLS"
  }
}

///|
/// Human-readable label for `FastIcaAlgorithm`.
pub fn FastIcaAlgorithm::to_string(self : FastIcaAlgorithm) -> String {
  match self {
    Parallel => "Parallel"
    Deflation => "Deflation"
  }
}

///|
/// Human-readable label for `FastIcaContrast`.
pub fn FastIcaContrast::to_string(self : FastIcaContrast) -> String {
  match self {
    LogCosh(a) => "LogCosh(" + format_fixed(a, 2) + ")"
    Exp => "Exp"
    Cube => "Cube"
  }
}

///|
/// Fitted column-wise centering and scaling parameters.
#derive(Debug, Eq, ToJson)
pub(all) struct ScalerParams {
  mode : ScalingMode
  mean : Array[Double]
  scale : Array[Double]
  ddof : Int32
}

///|
/// Parsed labeled multivariate dataset table with physical unit metadata.
#derive(Debug, Eq, ToJson)
pub(all) struct DatasetTable {
  x : Matrix
  y : Matrix?
  x_names : Array[String]
  y_names : Array[String]
  sample_ids : Array[String]
  x_unit : String
  y_unit : String
  x_unit_scale : Double
  y_unit_scale : Double
}

///|
/// Parsed labeled classification dataset table for `PLS-DA` (`X` predictors + string class labels).
#derive(Debug, Eq, ToJson)
pub(all) struct LabeledDatasetTable {
  x : Matrix
  labels : Array[String]
  x_names : Array[String]
  label_col_name : String
  sample_ids : Array[String]
  x_unit : String
  x_unit_scale : Double
}

///|
/// Format a finite `Double` to a fixed number of decimal places (0..8) for deterministic SVG/HTML labels.
pub fn format_fixed(value : Double, decimals : Int32) -> String {
  if !is_finite(value) {
    return "NaN"
  }
  let d = if decimals < 0 { 0 } else if decimals > 8 { 8 } else { decimals }
  let neg = value < 0.0
  let av = abs_f64(value)
  let mut mult = 1.0
  for _ in 0..<d {
    mult = mult * 10.0
  }
  let scaled = (av * mult + 0.5).floor().to_int64()
  let mut div : Int64 = 1L
  for _ in 0..<d {
    div = div * 10L
  }
  let int_part = scaled / div
  let frac_part = scaled % div
  let sb = StringBuilder()
  if neg && scaled > 0L {
    sb.write_char('-')
  }
  sb.write_string(int_part.to_string())
  if d > 0 {
    sb.write_char('.')
    let frac_str = frac_part.to_string()
    let pad = d - frac_str.length()
    for _ in 0..<pad {
      sb.write_char('0')
    }
    sb.write_string(frac_str)
  }
  sb.to_string()
}

///|
/// Escape XML/HTML special characters (`&`, `<`, `>`, `"`, `'`) to prevent injection in SVG/HTML output.
pub fn escape_xml(raw : String) -> String {
  let sb = StringBuilder()
  for ch in raw {
    match ch {
      '&' => sb.write_string("&amp;")
      '<' => sb.write_string("&lt;")
      '>' => sb.write_string("&gt;")
      '"' => sb.write_string("&quot;")
      '\'' => sb.write_string("&#39;")
      _ => sb.write_char(ch)
    }
  }
  sb.to_string()
}

///|
fn rotr32(x : UInt32, n : Int32) -> UInt32 {
  (x >> n) | (x << (32 - n))
}

///|
fn u32_to_hex(x : UInt32) -> String {
  let digits = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f',
  ]
  let sb = StringBuilder()
  for shift_idx in 0..<8 {
    let shift = (7 - shift_idx) * 4
    let nib = ((x >> shift) & 0xFU).reinterpret_as_int()
    sb.write_char(digits[nib])
  }
  sb.to_string()
}

///|
fn utf8_bytes(s : String) -> Array[Byte] {
  let out : Array[Byte] = []
  for ch in s {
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
  out
}

///|
/// Clean-room NIST FIPS 180-4 SHA-256 hex digest over UTF-8 encoding of `input`.
pub fn sha256_hex(input : String) -> String {
  let k_tbl : Array[UInt32] = [
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
    0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
    0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
    0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
    0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
  ]
  let msg = utf8_bytes(input)
  let bit_len = msg.length().to_uint64() * 8UL
  msg.push(b'\x80')
  while msg.length() % 64 != 56 {
    msg.push(b'\x00')
  }
  for shift_idx in 0..<8 {
    let shift = (7 - shift_idx) * 8
    msg.push(((bit_len >> shift) & 0xFFUL).to_byte())
  }

  let mut h0 = 0x6a09e667U
  let mut h1 = 0xbb67ae85U
  let mut h2 = 0x3c6ef372U
  let mut h3 = 0xa54ff53aU
  let mut h4 = 0x510e527fU
  let mut h5 = 0x9b05688cU
  let mut h6 = 0x1f83d9abU
  let mut h7 = 0x5be0cd19U

  let w : Array[UInt32] = Array::make(64, 0U)
  let n_blocks = msg.length() / 64
  for blk in 0..<n_blocks {
    let base = blk * 64
    for i in 0..<16 {
      let off = base + i * 4
      w[i] = (msg[off].to_uint() << 24) |
        (msg[off + 1].to_uint() << 16) |
        (msg[off + 2].to_uint() << 8) |
        msg[off + 3].to_uint()
    }
    for i in 16..<64 {
      let s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3)
      let s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10)
      w[i] = w[i - 16] + s0 + w[i - 7] + s1
    }
    let mut a = h0
    let mut b = h1
    let mut c = h2
    let mut d = h3
    let mut e = h4
    let mut f = h5
    let mut g = h6
    let mut h = h7
    for i in 0..<64 {
      let s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)
      let ch = (e & f) ^ (e.lnot() & g)
      let temp1 = h + s1 + ch + k_tbl[i] + w[i]
      let s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22)
      let maj = (a & b) ^ (a & c) ^ (b & c)
      let temp2 = s0 + maj
      h = g
      g = f
      f = e
      e = d + temp1
      d = c
      c = b
      b = a
      a = temp1 + temp2
    }
    h0 = h0 + a
    h1 = h1 + b
    h2 = h2 + c
    h3 = h3 + d
    h4 = h4 + e
    h5 = h5 + f
    h6 = h6 + g
    h7 = h7 + h
  }

  let sb = StringBuilder()
  sb.write_string(u32_to_hex(h0))
  sb.write_string(u32_to_hex(h1))
  sb.write_string(u32_to_hex(h2))
  sb.write_string(u32_to_hex(h3))
  sb.write_string(u32_to_hex(h4))
  sb.write_string(u32_to_hex(h5))
  sb.write_string(u32_to_hex(h6))
  sb.write_string(u32_to_hex(h7))
  sb.to_string()
}
