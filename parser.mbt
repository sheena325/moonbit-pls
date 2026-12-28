///|
/// Pure-MoonBit strict byte-stream text decoder supporting:
/// - UTF-16 LE with BOM (`0xFF 0xFE`)
/// - UTF-16 BE with BOM (`0xFE 0xFF`)
/// - UTF-8 with optional BOM (`0xEF 0xBB 0xBF`)
/// Fails closed with `PlsError::ParseError(1, ...)` on invalid UTF-8 sequences,
/// overlong encodings, truncated UTF-16 streams, or unpaired UTF-16 surrogates.
pub fn decode_text_bytes(raw : Bytes) -> Result[String, PlsError] {
  let len = raw.length()
  if len == 0 {
    return Ok("")
  }
  if len >= 2 && raw[0] == b'\xFF' && raw[1] == b'\xFE' {
    if (len - 2) % 2 != 0 {
      return Err(
        ParseError(
          1, "Truncated UTF-16 LE byte stream (odd byte length after BOM)",
        ),
      )
    }
    return decode_utf16_units(raw, 2, true)
  }
  if len >= 2 && raw[0] == b'\xFE' && raw[1] == b'\xFF' {
    if (len - 2) % 2 != 0 {
      return Err(
        ParseError(
          1, "Truncated UTF-16 BE byte stream (odd byte length after BOM)",
        ),
      )
    }
    return decode_utf16_units(raw, 2, false)
  }
  let start = if len >= 3 &&
    raw[0] == b'\xEF' &&
    raw[1] == b'\xBB' &&
    raw[2] == b'\xBF' {
    3
  } else {
    0
  }
  decode_strict_utf8_bytes(raw, start)
}

///|
fn decode_utf16_units(
  raw : Bytes,
  start : Int32,
  little_endian : Bool,
) -> Result[String, PlsError] {
  let len = raw.length()
  let sb = StringBuilder()
  let mut i = start
  while i < len {
    let b0 = raw[i].to_int()
    let b1 = raw[i + 1].to_int()
    let u = if little_endian { b0 | (b1 << 8) } else { (b0 << 8) | b1 }
    if u >= 0xD800 && u <= 0xDBFF {
      if i + 3 >= len {
        return Err(
          ParseError(1, "Truncated UTF-16 surrogate pair at end of stream"),
        )
      }
      let nb0 = raw[i + 2].to_int()
      let nb1 = raw[i + 3].to_int()
      let low = if little_endian { nb0 | (nb1 << 8) } else { (nb0 << 8) | nb1 }
      if low < 0xDC00 || low > 0xDFFF {
        return Err(
          ParseError(
            1,
            "Unpaired high UTF-16 surrogate at byte offset " + i.to_string(),
          ),
        )
      }
      let cp = 0x10000 + ((u - 0xD800) << 10) + (low - 0xDC00)
      match cp.to_char() {
        Some(ch) => sb.write_char(ch)
        None =>
          return Err(
            ParseError(
              1, "Invalid Unicode scalar value decoded from UTF-16 surrogate pair",
            ),
          )
      }
      i = i + 4
    } else if u >= 0xDC00 && u <= 0xDFFF {
      return Err(
        ParseError(
          1,
          "Unpaired low UTF-16 surrogate at byte offset " + i.to_string(),
        ),
      )
    } else {
      match u.to_char() {
        Some(ch) => sb.write_char(ch)
        None =>
          return Err(
            ParseError(
              1,
              "Invalid UTF-16 code unit at byte offset " + i.to_string(),
            ),
          )
      }
      i = i + 2
    }
  }
  Ok(sb.to_string())
}

///|
fn decode_strict_utf8_bytes(
  raw : Bytes,
  start : Int32,
) -> Result[String, PlsError] {
  let len = raw.length()
  let sb = StringBuilder()
  let mut i = start
  while i < len {
    let b0 = raw[i].to_int()
    if b0 <= 0x7F {
      match b0.to_char() {
        Some(ch) => sb.write_char(ch)
        None =>
          return Err(
            ParseError(1, "Invalid ASCII byte at offset " + i.to_string()),
          )
      }
      i = i + 1
    } else if b0 >= 0xC2 && b0 <= 0xDF {
      if i + 1 >= len {
        return Err(
          ParseError(
            1,
            "Truncated 2-byte UTF-8 sequence at offset " + i.to_string(),
          ),
        )
      }
      let b1 = raw[i + 1].to_int()
      if (b1 & 0xC0) != 0x80 {
        return Err(
          ParseError(
            1,
            "Invalid UTF-8 continuation byte at offset " + (i + 1).to_string(),
          ),
        )
      }
      let cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F)
      match cp.to_char() {
        Some(ch) => sb.write_char(ch)
        None => return Err(ParseError(1, "Invalid 2-byte UTF-8 scalar value"))
      }
      i = i + 2
    } else if b0 >= 0xE0 && b0 <= 0xEF {
      if i + 2 >= len {
        return Err(
          ParseError(
            1,
            "Truncated 3-byte UTF-8 sequence at offset " + i.to_string(),
          ),
        )
      }
      let b1 = raw[i + 1].to_int()
      let b2 = raw[i + 2].to_int()
      if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 {
        return Err(
          ParseError(
            1,
            "Invalid 3-byte UTF-8 continuation at offset " + i.to_string(),
          ),
        )
      }
      if (b0 == 0xE0 && b1 < 0xA0) || (b0 == 0xED && b1 >= 0xA0) {
        return Err(
          ParseError(
            1,
            "Overlong or UTF-16 surrogate UTF-8 sequence at offset " +
            i.to_string(),
          ),
        )
      }
      let cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
      match cp.to_char() {
        Some(ch) => sb.write_char(ch)
        None => return Err(ParseError(1, "Invalid 3-byte UTF-8 scalar value"))
      }
      i = i + 3
    } else if b0 >= 0xF0 && b0 <= 0xF4 {
      if i + 3 >= len {
        return Err(
          ParseError(
            1,
            "Truncated 4-byte UTF-8 sequence at offset " + i.to_string(),
          ),
        )
      }
      let b1 = raw[i + 1].to_int()
      let b2 = raw[i + 2].to_int()
      let b3 = raw[i + 3].to_int()
      if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80 {
        return Err(
          ParseError(
            1,
            "Invalid 4-byte UTF-8 continuation at offset " + i.to_string(),
          ),
        )
      }
      if (b0 == 0xF0 && b1 < 0x90) || (b0 == 0xF4 && b1 > 0x8F) {
        return Err(
          ParseError(
            1,
            "Overlong or out-of-range 4-byte UTF-8 sequence at offset " +
            i.to_string(),
          ),
        )
      }
      let cp = ((b0 & 0x07) << 18) |
        ((b1 & 0x3F) << 12) |
        ((b2 & 0x3F) << 6) |
        (b3 & 0x3F)
      match cp.to_char() {
        Some(ch) => sb.write_char(ch)
        None => return Err(ParseError(1, "Invalid 4-byte UTF-8 scalar value"))
      }
      i = i + 4
    } else {
      return Err(
        ParseError(
          1,
          "Invalid UTF-8 lead byte " +
          b0.to_string() +
          " at offset " +
          i.to_string(),
        ),
      )
    }
  }
  Ok(sb.to_string())
}

///|
/// Parse a strict finite floating-point token supporting standard scientific notation
/// (`1.23e-4`, `1.23E+4`) and Fortran `D`/`d` exponents (`1.23D-4`).
/// Rejects empty tokens, `NaN`, `Inf`, `-Inf`, and malformed characters with 1-based line diagnostics.
pub fn parse_strict_double(
  raw : String,
  line_no : Int32,
) -> Result[Double, PlsError] {
  let trimmed = raw.trim().to_owned()
  if trimmed.length() == 0 {
    return Err(ParseError(line_no, "Empty numeric cell"))
  }
  let upper = trimmed.to_upper()
  if upper == "NAN" ||
    upper == "+NAN" ||
    upper == "-NAN" ||
    upper == "INF" ||
    upper == "+INF" ||
    upper == "-INF" ||
    upper == "INFINITY" ||
    upper == "+INFINITY" ||
    upper == "-INFINITY" {
    return Err(
      ParseError(
        line_no,
        "Non-finite numeric literal '" + trimmed + "' is forbidden",
      ),
    )
  }
  // Normalize Fortran D/d exponent to e
  let sb = StringBuilder()
  let mut has_digit = false
  let mut has_exp = false
  let mut has_dot = false
  let chars = trimmed.to_array()
  for idx in 0..<chars.length() {
    let ch = chars[idx]
    if ch >= '0' && ch <= '9' {
      has_digit = true
      sb.write_char(ch)
    } else if ch == '.' {
      if has_dot || has_exp {
        return Err(
          ParseError(line_no, "Malformed numeric literal '" + trimmed + "'"),
        )
      }
      has_dot = true
      sb.write_char('.')
    } else if ch == 'e' || ch == 'E' || ch == 'd' || ch == 'D' {
      if has_exp || !has_digit || idx == chars.length() - 1 {
        return Err(
          ParseError(line_no, "Malformed exponent in '" + trimmed + "'"),
        )
      }
      has_exp = true
      sb.write_char('e')
    } else if ch == '+' || ch == '-' {
      let valid_pos = idx == 0 ||
        (
          idx > 0 &&
          (
            chars[idx - 1] == 'e' ||
            chars[idx - 1] == 'E' ||
            chars[idx - 1] == 'd' ||
            chars[idx - 1] == 'D'
          )
        )
      if !valid_pos || idx == chars.length() - 1 {
        return Err(
          ParseError(
            line_no,
            "Malformed sign in numeric literal '" + trimmed + "'",
          ),
        )
      }
      sb.write_char(ch)
    } else {
      return Err(
        ParseError(
          line_no,
          "Invalid character in numeric literal '" + trimmed + "'",
        ),
      )
    }
  }
  if !has_digit {
    return Err(
      ParseError(line_no, "No digits in numeric literal '" + trimmed + "'"),
    )
  }
  let normalized = sb.to_string()
  let parsed : Result[Double, Error] = Ok(@string.parse_double(normalized)) catch {
    e => Err(e)
  }
  match parsed {
    Ok(v) =>
      if !is_finite(v) {
        Err(
          ParseError(
            line_no,
            "Numeric literal '" + trimmed + "' overflowed to non-finite Double",
          ),
        )
      } else {
        Ok(v)
      }
    Err(_parse_err) =>
      Err(ParseError(line_no, "Failed to parse float '" + trimmed + "'"))
  }
}

///|
fn parse_positive_int(raw : String, line_no : Int32) -> Result[Int32, PlsError] {
  let trimmed = raw.trim().to_owned()
  if trimmed.length() == 0 {
    return Err(
      ParseError(line_no, "Expected positive integer, got empty value"),
    )
  }
  let mut acc = 0
  for ch in trimmed {
    if ch < '0' || ch > '9' {
      return Err(
        ParseError(line_no, "Invalid integer literal '" + trimmed + "'"),
      )
    }
    acc = acc * 10 + (ch.to_int() - '0'.to_int())
    if acc > 1000000 {
      return Err(ParseError(line_no, "Integer literal out of range"))
    }
  }
  if acc <= 0 {
    return Err(ParseError(line_no, "Integer directive must be >= 1"))
  }
  Ok(acc)
}

///|
fn split_csv_row(line : String) -> Array[String] {
  let fields : Array[String] = []
  let sb = StringBuilder()
  let mut in_quotes = false
  let chars = line.to_array()
  let n = chars.length()
  let mut i = 0
  while i < n {
    let ch = chars[i]
    if ch == '"' {
      if in_quotes && i + 1 < n && chars[i + 1] == '"' {
        sb.write_char('"')
        i = i + 2
        continue
      }
      in_quotes = !in_quotes
    } else if ch == ',' && !in_quotes {
      fields.push(sb.to_string().trim().to_owned())
      sb.reset()
    } else {
      sb.write_char(ch)
    }
    i = i + 1
  }
  fields.push(sb.to_string().trim().to_owned())
  fields
}

///|
fn split_lines_crlf(raw : String) -> Array[String] {
  let text = if raw.has_prefix("\u{FEFF}") {
    raw.clamped_view(start=1).to_owned()
  } else {
    raw
  }
  let lines : Array[String] = []
  let sb = StringBuilder()
  let chars = text.to_array()
  let n = chars.length()
  let mut i = 0
  while i < n {
    let ch = chars[i]
    if ch == '\r' {
      lines.push(sb.to_string())
      sb.reset()
      if i + 1 < n && chars[i + 1] == '\n' {
        i = i + 2
      } else {
        i = i + 1
      }
    } else if ch == '\n' {
      lines.push(sb.to_string())
      sb.reset()
      i = i + 1
    } else {
      sb.write_char(ch)
      i = i + 1
    }
  }
  if sb.to_string().length() > 0 || lines.length() == 0 {
    lines.push(sb.to_string())
  }
  lines
}

///|
fn find_char_index(s : String, target : Char) -> Int32 {
  let chars = s.to_array()
  for i in 0..<chars.length() {
    if chars[i] == target {
      return i
    }
  }
  -1
}

///|
fn is_id_column_name(name : String) -> Bool {
  match name.trim().to_lower() {
    "id" | "sample" | "sample_id" | "batch" | "batch_id" | "time" | "index" =>
      true
    _ => false
  }
}

///|
fn is_default_y_column_name(name : String) -> Bool {
  let low = name.trim().to_lower()
  low == "y" ||
  low.has_prefix("y_") ||
  low.has_prefix("y0") ||
  low.has_prefix("y1") ||
  low.has_prefix("y2") ||
  low.has_prefix("y3") ||
  low.has_prefix("target")
}

///|
fn is_semantic_directive_keyword(tok : String) -> Bool {
  match tok {
    "UNIT"
    | "UNITS"
    | "X_UNIT"
    | "Y_UNIT"
    | "MODE"
    | "SCALE"
    | "ENDIAN"
    | "DATATYPE"
    | "VERSION"
    | "COORD"
    | "TARGETS"
    | "Y_COLS" => true
    _ => false
  }
}

///|
/// Fail-closed CSV / chemometrics table parser supporting UTF-8 BOM, CRLF/LF,
/// Fortran `D` exponents, optional leading sample-ID column (`id`/`sample_id`/`batch_id`),
/// and semantic physical-unit / target directives:
/// - `# X_UNIT: ABS|AU|MABS|MAU|V|MV|UV|UNITLESS`
/// - `# Y_UNIT: G_L|MG_ML|KG_M3|MG_L|PPM|UG_L|PCT|UNITLESS`
/// - `# TARGETS: <k>` (last `k` numeric columns form `Y`)
/// - `# Y_COLS: colA,colB` (named columns form `Y`)
/// - `# TITLE:` / `# COMMENT:` / `# SOURCE:` (harmless descriptive metadata)
/// Any unrecognized `# KEY: VAL` or unsupported semantic directive fails closed with
/// `PlsError::UnsupportedDirective(line_no, ...)`.
pub fn parse_dataset_csv(
  raw : String,
  n_targets~ : Int32? = None,
) -> Result[DatasetTable, PlsError] {
  let lines = split_lines_crlf(raw)
  let mut x_unit_label = "UNITLESS"
  let mut x_unit_scale = 1.0
  let mut y_unit_label = "UNITLESS"
  let mut y_unit_scale = 1.0
  let mut dir_targets : Int32? = None
  let mut dir_y_cols : Array[String]? = None

  let mut header : Array[String]? = None
  let mut header_line = 0
  let data_rows : Array[(Int32, Array[String])] = []

  for idx in 0..<lines.length() {
    let line_no = idx + 1
    let trimmed = lines[idx].trim().to_owned()
    if trimmed.length() == 0 {
      continue
    }
    if trimmed.has_prefix("#") {
      let body = trimmed.clamped_view(start=1).to_owned().trim().to_owned()
      if body.length() == 0 {
        continue
      }
      let colon = find_char_index(body, ':')
      if colon >= 0 {
        let key = body
          .clamped_view(end=colon)
          .to_owned()
          .trim()
          .to_owned()
          .to_upper()
        let val = body
          .clamped_view(start=colon + 1)
          .to_owned()
          .trim()
          .to_owned()
        match key {
          "X_UNIT" => {
            let (lbl, sc) = match parse_x_unit(val, line_no) {
              Ok(p) => p
              Err(e) => return Err(e)
            }
            x_unit_label = lbl
            x_unit_scale = sc
          }
          "Y_UNIT" => {
            let (lbl, sc) = match parse_y_unit(val, line_no) {
              Ok(p) => p
              Err(e) => return Err(e)
            }
            y_unit_label = lbl
            y_unit_scale = sc
          }
          "TARGETS" | "N_TARGETS" => {
            let k = match parse_positive_int(val, line_no) {
              Ok(v) => v
              Err(e) => return Err(e)
            }
            dir_targets = Some(k)
          }
          "Y_COLS" => {
            let cols = split_csv_row(val)
            let cleaned : Array[String] = []
            for c in cols {
              if c.length() > 0 {
                cleaned.push(c)
              }
            }
            if cleaned.length() == 0 {
              return Err(
                ParseError(
                  line_no, "# Y_COLS directive must list at least one column",
                ),
              )
            }
            dir_y_cols = Some(cleaned)
          }
          "TITLE" | "COMMENT" | "SOURCE" | "DESCRIPTION" => {
            let _ = val
          }
          _ =>
            return Err(
              UnsupportedDirective(
                line_no,
                "Unsupported semantic directive '# " +
                key +
                ": " +
                val +
                "' (fail-closed)",
              ),
            )
        }
      } else {
        // Check first whitespace-delimited token for directive keywords without colon
        let first_space = find_char_index(body, ' ')
        let first_tok = if first_space >= 0 {
          body.clamped_view(end=first_space).to_owned().to_upper()
        } else {
          body.to_upper()
        }
        if is_semantic_directive_keyword(first_tok) {
          return Err(
            UnsupportedDirective(
              line_no,
              "Malformed or unsupported semantic directive '# " +
              body +
              "' (use '# X_UNIT:', '# Y_UNIT:', '# TARGETS:', or '# Y_COLS:')",
            ),
          )
        }
      }
      continue
    }

    let fields = split_csv_row(trimmed)
    match header {
      None => {
        if fields.length() < 2 {
          return Err(
            ParseError(
              line_no,
              "CSV header requires at least 2 columns (got " +
              fields.length().to_string() +
              ")",
            ),
          )
        }
        header = Some(fields)
        header_line = line_no
      }
      Some(hdr) => {
        if fields.length() != hdr.length() {
          return Err(
            ParseError(
              line_no,
              "Ragged CSV row: expected " +
              hdr.length().to_string() +
              " columns (matching header on line " +
              header_line.to_string() +
              "), got " +
              fields.length().to_string(),
            ),
          )
        }
        data_rows.push((line_no, fields))
      }
    }
  }

  let hdr = match header {
    Some(h) => h
    None => return Err(ParseError(1, "CSV table has no header row"))
  }
  let n_rows = data_rows.length()
  if n_rows == 0 {
    return Err(ParseError(header_line, "CSV table contains zero data rows"))
  }

  // Determine whether column 0 is a non-numeric sample-ID column
  let has_id_col = if is_id_column_name(hdr[0]) {
    true
  } else {
    match parse_strict_double(data_rows[0].1[0], data_rows[0].0) {
      Ok(_) => false
      Err(_not_num) => true
    }
  }
  let num_start = if has_id_col { 1 } else { 0 }
  let total_num_cols = hdr.length() - num_start
  if total_num_cols < 1 {
    return Err(
      ParseError(header_line, "CSV table has no numeric feature columns"),
    )
  }

  // Partition numeric columns into X and Y
  let is_y_col = Array::make(total_num_cols, false)
  let effective_n_targets = match n_targets {
    Some(k) => Some(k)
    None => dir_targets
  }

  match effective_n_targets {
    Some(k) => {
      if k < 0 || k >= total_num_cols {
        return Err(
          InvalidParameters(
            "Requested n_targets=" +
            k.to_string() +
            " invalid for " +
            total_num_cols.to_string() +
            " numeric columns",
          ),
        )
      }
      for j in (total_num_cols - k)..<total_num_cols {
        is_y_col[j] = true
      }
    }
    None =>
      match dir_y_cols {
        Some(wanted) =>
          for w in wanted {
            let mut found = false
            for j in 0..<total_num_cols {
              if hdr[num_start + j] == w {
                is_y_col[j] = true
                found = true
              }
            }
            if !found {
              return Err(
                ParseError(
                  header_line,
                  "Column '" +
                  w +
                  "' listed in # Y_COLS not found in CSV header",
                ),
              )
            }
          }
        None =>
          for j in 0..<total_num_cols {
            if is_default_y_column_name(hdr[num_start + j]) {
              is_y_col[j] = true
            }
          }
      }
  }

  let x_indices : Array[Int32] = []
  let y_indices : Array[Int32] = []
  let x_names : Array[String] = []
  let y_names : Array[String] = []
  for j in 0..<total_num_cols {
    let col_idx = num_start + j
    if is_y_col[j] {
      y_indices.push(col_idx)
      y_names.push(hdr[col_idx])
    } else {
      x_indices.push(col_idx)
      x_names.push(hdr[col_idx])
    }
  }
  if x_indices.length() == 0 {
    return Err(
      ParseError(header_line, "CSV table has zero predictor (X) columns"),
    )
  }

  let p = x_indices.length()
  let m = y_indices.length()
  let x_data = Array::make(n_rows * p, 0.0)
  let y_data = Array::make(n_rows * m, 0.0)
  let sample_ids : Array[String] = []

  for r in 0..<n_rows {
    let (line_no, fields) = data_rows[r]
    if has_id_col {
      sample_ids.push(fields[0])
    } else {
      sample_ids.push("S" + (r + 1).to_string())
    }
    for j in 0..<p {
      let v = match parse_strict_double(fields[x_indices[j]], line_no) {
        Ok(val) => val
        Err(e) => return Err(e)
      }
      x_data[r * p + j] = v * x_unit_scale
    }
    for k in 0..<m {
      let v = match parse_strict_double(fields[y_indices[k]], line_no) {
        Ok(val) => val
        Err(e) => return Err(e)
      }
      y_data[r * m + k] = v * y_unit_scale
    }
  }

  let x_mat : Matrix = { rows: n_rows, cols: p, data: x_data, }
  let y_mat : Matrix? = if m > 0 {
    Some({ rows: n_rows, cols: m, data: y_data, })
  } else {
    None
  }

  Ok({
    x: x_mat,
    y: y_mat,
    x_names,
    y_names,
    sample_ids,
    x_unit: x_unit_label,
    y_unit: y_unit_label,
    x_unit_scale,
    y_unit_scale,
  })
}

///|
/// Serialize a `DatasetTable` to canonical CSV text with optional unit conversion
/// (`x_unit_out` e.g. `"ABS"` or `"MABS"`, `y_unit_out` e.g. `"G_L"` or `"MG_L"`),
/// optional CRLF line endings, and optional UTF-8 BOM for round-trip & invariance tests.
pub fn format_dataset_csv(
  tbl : DatasetTable,
  x_unit_out~ : String = "",
  y_unit_out~ : String = "",
  crlf~ : Bool = false,
  utf8_bom~ : Bool = false,
) -> Result[String, PlsError] {
  let eol = if crlf { "\r\n" } else { "\n" }
  let x_u = if x_unit_out.length() == 0 { tbl.x_unit } else { x_unit_out }
  let y_u = if y_unit_out.length() == 0 { tbl.y_unit } else { y_unit_out }
  let (_, x_scale) = match parse_x_unit(x_u, 1) {
    Ok(p) => p
    Err(e) => return Err(e)
  }
  let (_, y_scale) = match parse_y_unit(y_u, 1) {
    Ok(p) => p
    Err(e) => return Err(e)
  }

  let sb = StringBuilder()
  if utf8_bom {
    sb.write_char('\u{FEFF}')
  }
  sb.write_string("# X_UNIT: " + x_u + eol)
  match tbl.y {
    Some(ym) => {
      sb.write_string("# Y_UNIT: " + y_u + eol)
      sb.write_string("# TARGETS: " + ym.cols.to_string() + eol)
    }
    None => ()
  }
  sb.write_string("sample_id")
  for xn in tbl.x_names {
    sb.write_string("," + xn)
  }
  for yn in tbl.y_names {
    sb.write_string("," + yn)
  }
  sb.write_string(eol)

  for i in 0..<tbl.x.rows {
    let sid = if i < tbl.sample_ids.length() {
      tbl.sample_ids[i]
    } else {
      "S" + (i + 1).to_string()
    }
    sb.write_string(sid)
    for j in 0..<tbl.x.cols {
      let v = tbl.x.data[i * tbl.x.cols + j] / x_scale
      sb.write_string("," + v.to_string())
    }
    match tbl.y {
      Some(ym) =>
        for r in 0..<ym.cols {
          let v = ym.data[i * ym.cols + r] / y_scale
          sb.write_string("," + v.to_string())
        }
      None => ()
    }
    sb.write_string(eol)
  }
  Ok(sb.to_string())
}

///|
/// Parse a chemometric CSV byte buffer supporting UTF-8 (with optional BOM),
/// UTF-16 LE BOM (`0xFF 0xFE`), and UTF-16 BE BOM (`0xFE 0xFF`) with strict fail-closed decoding.
pub fn parse_csv_bytes(
  raw : Bytes,
  n_targets~ : Int32? = None,
) -> Result[DatasetTable, PlsError] {
  let text = match decode_text_bytes(raw) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  parse_dataset_csv(text, n_targets~)
}

///|
fn is_default_label_col_name(name : String) -> Bool {
  match name.trim().to_lower() {
    "class" | "label" | "cultivar" | "group" | "category" | "y_class" => true
    _ => false
  }
}

///|
/// Fail-closed parser for `PLS-DA` labeled CSV tables (predictors `X` + string class label column).
/// Supports `# X_UNIT:`, `# CLASS_COL:` / `# LABEL_COL:`, `# TITLE:` / `# COMMENT:` / `# SOURCE:`,
/// UTF-8 BOM, CRLF/LF, and Fortran `D` exponents; rejects unknown semantic directives and invalid numbers.
pub fn parse_pls_da_csv(
  raw : String,
  label_col~ : String? = None,
) -> Result[LabeledDatasetTable, PlsError] {
  let lines = split_lines_crlf(raw)
  let mut x_unit_label = "UNITLESS"
  let mut x_unit_scale = 1.0
  let mut dir_label_col : String? = None
  let mut header : Array[String]? = None
  let mut header_line = 0
  let data_rows : Array[(Int32, Array[String])] = []

  for idx in 0..<lines.length() {
    let line_no = idx + 1
    let trimmed = lines[idx].trim().to_owned()
    if trimmed.length() == 0 {
      continue
    }
    if trimmed.has_prefix("#") {
      let body = trimmed.clamped_view(start=1).to_owned().trim().to_owned()
      if body.length() == 0 {
        continue
      }
      let colon = find_char_index(body, ':')
      if colon >= 0 {
        let key = body
          .clamped_view(end=colon)
          .to_owned()
          .trim()
          .to_owned()
          .to_upper()
        let val = body
          .clamped_view(start=colon + 1)
          .to_owned()
          .trim()
          .to_owned()
        match key {
          "X_UNIT" => {
            let (lbl, sc) = match parse_x_unit(val, line_no) {
              Ok(p) => p
              Err(e) => return Err(e)
            }
            x_unit_label = lbl
            x_unit_scale = sc
          }
          "CLASS_COL" | "LABEL_COL" => {
            if val.length() == 0 {
              return Err(
                ParseError(line_no, "# " + key + " directive cannot be empty"),
              )
            }
            dir_label_col = Some(val)
          }
          "TITLE" | "COMMENT" | "SOURCE" | "DESCRIPTION" => {
            let _ = val
          }
          _ =>
            return Err(
              UnsupportedDirective(
                line_no,
                "Unsupported semantic directive '# " +
                key +
                ": " +
                val +
                "' in PLS-DA CSV (fail-closed)",
              ),
            )
        }
      } else {
        let first_space = find_char_index(body, ' ')
        let first_tok = if first_space >= 0 {
          body.clamped_view(end=first_space).to_owned().to_upper()
        } else {
          body.to_upper()
        }
        if is_semantic_directive_keyword(first_tok) {
          return Err(
            UnsupportedDirective(
              line_no,
              "Malformed or unsupported semantic directive '# " + body + "'",
            ),
          )
        }
      }
      continue
    }

    let fields = split_csv_row(trimmed)
    match header {
      None => {
        if fields.length() < 2 {
          return Err(
            ParseError(line_no, "PLS-DA CSV header requires at least 2 columns"),
          )
        }
        header = Some(fields)
        header_line = line_no
      }
      Some(hdr) => {
        if fields.length() != hdr.length() {
          return Err(
            ParseError(
              line_no,
              "Ragged PLS-DA CSV row: expected " +
              hdr.length().to_string() +
              " columns, got " +
              fields.length().to_string(),
            ),
          )
        }
        data_rows.push((line_no, fields))
      }
    }
  }

  let hdr = match header {
    Some(h) => h
    None => return Err(ParseError(1, "PLS-DA CSV table has no header row"))
  }
  let n_rows = data_rows.length()
  if n_rows == 0 {
    return Err(
      ParseError(header_line, "PLS-DA CSV table contains zero data rows"),
    )
  }

  let has_id_col = is_id_column_name(hdr[0])
  let start_col = if has_id_col { 1 } else { 0 }

  let requested_col = match label_col {
    Some(name) => Some(name)
    None => dir_label_col
  }
  let mut lbl_idx = -1
  match requested_col {
    Some(wanted) => {
      for j in start_col..<hdr.length() {
        if hdr[j] == wanted {
          lbl_idx = j
          break
        }
      }
      if lbl_idx < 0 {
        return Err(
          ParseError(
            header_line,
            "Label column '" + wanted + "' not found in PLS-DA CSV header",
          ),
        )
      }
    }
    None => {
      for j in start_col..<hdr.length() {
        if is_default_label_col_name(hdr[j]) {
          lbl_idx = j
          break
        }
      }
      if lbl_idx < 0 {
        lbl_idx = hdr.length() - 1
      }
    }
  }

  let x_indices : Array[Int32] = []
  let x_names : Array[String] = []
  for j in start_col..<hdr.length() {
    if j != lbl_idx {
      x_indices.push(j)
      x_names.push(hdr[j])
    }
  }
  if x_indices.length() == 0 {
    return Err(
      ParseError(header_line, "PLS-DA CSV table has zero predictor columns"),
    )
  }

  let p = x_indices.length()
  let x_data = Array::make(n_rows * p, 0.0)
  let labels : Array[String] = []
  let sample_ids : Array[String] = []
  for r in 0..<n_rows {
    let (line_no, fields) = data_rows[r]
    if has_id_col {
      sample_ids.push(fields[0])
    } else {
      sample_ids.push("S" + (r + 1).to_string())
    }
    let cls = fields[lbl_idx].trim().to_owned()
    if cls.length() == 0 {
      return Err(ParseError(line_no, "Empty class label in PLS-DA CSV"))
    }
    labels.push(cls)
    for j in 0..<p {
      let v = match parse_strict_double(fields[x_indices[j]], line_no) {
        Ok(val) => val
        Err(e) => return Err(e)
      }
      x_data[r * p + j] = v * x_unit_scale
    }
  }

  Ok({
    x: { rows: n_rows, cols: p, data: x_data, },
    labels,
    x_names,
    label_col_name: hdr[lbl_idx],
    sample_ids,
    x_unit: x_unit_label,
    x_unit_scale,
  })
}

///|
/// Parse a `PLS-DA` labeled CSV byte buffer supporting UTF-8, UTF-16 LE BOM, and UTF-16 BE BOM.
pub fn parse_pls_da_csv_bytes(
  raw : Bytes,
  label_col~ : String? = None,
) -> Result[LabeledDatasetTable, PlsError] {
  let text = match decode_text_bytes(raw) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  parse_pls_da_csv(text, label_col~)
}

///|
/// Serialize a `LabeledDatasetTable` (`PLS-DA`) to canonical CSV text with optional unit conversion.
pub fn format_pls_da_csv(
  tbl : LabeledDatasetTable,
  x_unit_out~ : String = "",
  crlf~ : Bool = false,
  utf8_bom~ : Bool = false,
) -> Result[String, PlsError] {
  let eol = if crlf { "\r\n" } else { "\n" }
  let x_u = if x_unit_out.length() == 0 { tbl.x_unit } else { x_unit_out }
  let (_, x_scale) = match parse_x_unit(x_u, 1) {
    Ok(p) => p
    Err(e) => return Err(e)
  }
  let sb = StringBuilder()
  if utf8_bom {
    sb.write_char('\u{FEFF}')
  }
  sb.write_string("# X_UNIT: " + x_u + eol)
  sb.write_string("# CLASS_COL: " + tbl.label_col_name + eol)
  sb.write_string("sample_id")
  for xn in tbl.x_names {
    sb.write_string("," + xn)
  }
  sb.write_string("," + tbl.label_col_name + eol)
  for i in 0..<tbl.x.rows {
    let sid = if i < tbl.sample_ids.length() {
      tbl.sample_ids[i]
    } else {
      "S" + (i + 1).to_string()
    }
    sb.write_string(sid)
    for j in 0..<tbl.x.cols {
      let v = tbl.x.data[i * tbl.x.cols + j] / x_scale
      sb.write_string("," + v.to_string())
    }
    sb.write_string("," + tbl.labels[i] + eol)
  }
  Ok(sb.to_string())
}
