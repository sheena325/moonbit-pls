///|
/// Fitted Partial Least Squares Discriminant Analysis (`PLS-DA`) classifier using
/// one-hot encoded multi-response PLS (`SIMPLS` or `NIPALS`) over canonical sorted class labels.
#derive(Debug, Eq, ToJson)
pub(all) struct PlsDaModel {
  algorithm : PlsAlgorithm
  scaling : ScalingMode
  n_samples : Int32
  n_features : Int32
  n_classes : Int32
  n_components : Int32
  /// Canonical lexicographically sorted unique class labels (index `0 .. n_classes - 1`).
  class_labels : Array[String]
  /// Underlying one-hot multi-response `PlsModel` (`n_targets == n_classes`).
  pls : PlsModel
}

///|
/// Prediction output of `PLS-DA`: predicted class labels, indices, and continuous discriminant scores.
#derive(Debug, Eq, ToJson)
pub(all) struct PlsDaPrediction {
  predicted_labels : Array[String]
  predicted_indices : Array[Int32]
  /// Continuous discriminant score matrix `(n_new x n_classes)`.
  scores : Matrix
}

///|
/// Comprehensive `PLS-DA` classification evaluation metrics: confusion matrix, accuracy,
/// macro-F1, per-class sensitivity (recall), specificity, precision, F1, exact binary ROC-AUC,
/// and macro One-vs-Rest ROC-AUC.
#derive(Debug, Eq, ToJson)
pub(all) struct PlsDaEvaluation {
  class_labels : Array[String]
  /// `K x K` confusion matrix where `confusion_matrix[true_idx][pred_idx]` counts samples.
  confusion_matrix : Array[Array[Int32]]
  n_samples : Int32
  n_correct : Int32
  accuracy : Double
  macro_f1 : Double
  per_class_sensitivity : Array[Double]
  per_class_specificity : Array[Double]
  per_class_precision : Array[Double]
  per_class_f1 : Array[Double]
  /// Exact Mann-Whitney / trapezoidal ROC-AUC for binary classification (`n_classes == 2`), `None` for `K > 2`.
  binary_roc_auc : Double?
  /// Macro-averaged One-vs-Rest ROC-AUC across all classes (equals `binary_roc_auc` when `K == 2`).
  macro_ovr_roc_auc : Double
}

///|
fn string_lex_gt(a : String, b : String) -> Bool {
  let ac = a.to_array()
  let bc = b.to_array()
  let n = if ac.length() < bc.length() { ac.length() } else { bc.length() }
  for i in 0..<n {
    if ac[i] != bc[i] {
      return ac[i].to_int() > bc[i].to_int()
    }
  }
  ac.length() > bc.length()
}

///|
fn extract_sorted_unique_labels(labels : Array[String]) -> Array[String] {
  let uniq : Array[String] = []
  for raw in labels {
    let lbl = raw.trim().to_owned()
    let mut exists = false
    for u in uniq {
      if u == lbl {
        exists = true
        break
      }
    }
    if !exists {
      uniq.push(lbl)
    }
  }
  // Deterministic insertion sort in standard Unicode lexicographical order (matches Python sorted())
  for i in 1..<uniq.length() {
    let key = uniq[i]
    let mut j = i - 1
    while j >= 0 && string_lex_gt(uniq[j], key) {
      uniq[j + 1] = uniq[j]
      j = j - 1
    }
    uniq[j + 1] = key
  }
  uniq
}

///|
fn label_index(class_labels : Array[String], raw : String) -> Int32 {
  let lbl = raw.trim().to_owned()
  for i in 0..<class_labels.length() {
    if class_labels[i] == lbl {
      return i
    }
  }
  -1
}

///|
/// Compute exact One-vs-Rest binary ROC-AUC using Mann-Whitney U statistic with
/// exact mid-rank tie handling (equivalent to trapezoidal ROC area and `sklearn.metrics.roc_auc_score`).
fn binary_ovr_roc_auc(
  scores : Array[Double],
  positives : Array[Bool],
) -> Result[Double, PlsError] {
  let n = scores.length()
  if n != positives.length() || n == 0 {
    return Err(InvalidDimension("binary_ovr_roc_auc length mismatch"))
  }
  let mut n_pos = 0
  let mut n_neg = 0
  for p in positives {
    if p {
      n_pos = n_pos + 1
    } else {
      n_neg = n_neg + 1
    }
  }
  if n_pos == 0 || n_neg == 0 {
    return Err(
      InvalidParameters(
        "ROC-AUC requires at least one positive and one negative sample",
      ),
    )
  }
  // Pairwise Mann-Whitney U: sum_{i in pos, j in neg} (1 if s_i > s_j; 0.5 if s_i == s_j; 0 otherwise)
  let mut concordant = 0.0
  for i in 0..<n {
    if !positives[i] {
      continue
    }
    let si = scores[i]
    for j in 0..<n {
      if positives[j] {
        continue
      }
      let sj = scores[j]
      if si > sj {
        concordant = concordant + 1.0
      } else if si == sj {
        concordant = concordant + 0.5
      }
    }
  }
  Ok(concordant / (n_pos.to_double() * n_neg.to_double()))
}

///|
/// Fit a Partial Least Squares Discriminant Analysis (`PLS-DA`) model via one-hot encoded
/// `PLS2` (`SIMPLS` or `NIPALS`). Supports binary (`K = 2`) and multi-class (`K >= 3`) problems.
pub fn fit_pls_da(
  x : Matrix,
  labels : Array[String],
  n_components : Int32,
  algorithm~ : PlsAlgorithm = Simpls,
  scaling~ : ScalingMode = AutoScale,
) -> Result[PlsDaModel, PlsError] {
  let n = x.rows
  if labels.length() != n {
    return Err(
      InvalidDimension(
        "fit_pls_da label count (" +
        labels.length().to_string() +
        ") does not match X row count (" +
        n.to_string() +
        ")",
      ),
    )
  }
  for i in 0..<n {
    if labels[i].trim().length() == 0 {
      return Err(
        InvalidParameters(
          "fit_pls_da empty class label at sample index " + i.to_string(),
        ),
      )
    }
  }
  let class_labels = extract_sorted_unique_labels(labels)
  let k = class_labels.length()
  if k < 2 {
    return Err(
      InvalidParameters(
        "fit_pls_da requires at least 2 distinct classes (got " +
        k.to_string() +
        ")",
      ),
    )
  }
  // Build one-hot indicator matrix Y (n x k)
  let y_data = Array::make(n * k, 0.0)
  for i in 0..<n {
    let ci = label_index(class_labels, labels[i])
    y_data[i * k + ci] = 1.0
  }
  let y_onehot : Matrix = { rows: n, cols: k, data: y_data, }
  let cfg = PlsConfig::default(n_components, algorithm~, scaling~)
  let pls = match fit_pls(x, y_onehot, cfg) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  Ok({
    algorithm,
    scaling,
    n_samples: n,
    n_features: x.cols,
    n_classes: k,
    n_components: pls.n_components,
    class_labels,
    pls,
  })
}

///|
/// Compute continuous `PLS-DA` discriminant scores `(n_new x n_classes)` for `x_new`.
pub fn PlsDaModel::predict_scores(
  self : PlsDaModel,
  x_new : Matrix,
) -> Result[Matrix, PlsError] {
  self.pls.predict(x_new)
}

///|
/// Predict class labels, class indices, and continuous discriminant scores via argmax over one-hot PLS scores.
pub fn PlsDaModel::predict(
  self : PlsDaModel,
  x_new : Matrix,
) -> Result[PlsDaPrediction, PlsError] {
  let scores = match self.predict_scores(x_new) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let n = scores.rows
  let k = self.n_classes
  let pred_idx = Array::make(n, 0)
  let pred_lbl : Array[String] = []
  for i in 0..<n {
    let base = i * k
    let mut best_c = 0
    let mut best_v = scores.data[base]
    for c in 1..<k {
      let v = scores.data[base + c]
      if v > best_v {
        best_v = v
        best_c = c
      }
    }
    pred_idx[i] = best_c
    pred_lbl.push(self.class_labels[best_c])
  }
  Ok({ predicted_labels: pred_lbl, predicted_indices: pred_idx, scores, })
}

///|
/// Free-function wrapper for `PlsDaModel::predict`.
pub fn predict_pls_da(
  model : PlsDaModel,
  x_new : Matrix,
) -> Result[PlsDaPrediction, PlsError] {
  model.predict(x_new)
}

///|
/// Evaluate a fitted `PlsDaModel` against labeled observations `(x_eval, true_labels)`.
/// Returns the full `K x K` confusion matrix, accuracy, macro-F1, per-class sensitivity,
/// per-class specificity, per-class precision & F1, exact binary ROC-AUC (when `K == 2`),
/// and macro One-vs-Rest ROC-AUC.
pub fn evaluate_pls_da(
  model : PlsDaModel,
  x_eval : Matrix,
  true_labels : Array[String],
) -> Result[PlsDaEvaluation, PlsError] {
  let n = x_eval.rows
  if true_labels.length() != n {
    return Err(
      InvalidDimension(
        "evaluate_pls_da true_labels length (" +
        true_labels.length().to_string() +
        ") != x_eval rows (" +
        n.to_string() +
        ")",
      ),
    )
  }
  let k = model.n_classes
  let true_idx = Array::make(n, 0)
  for i in 0..<n {
    let ci = label_index(model.class_labels, true_labels[i])
    if ci < 0 {
      return Err(
        InvalidParameters(
          "Unknown class label '" +
          true_labels[i] +
          "' in evaluate_pls_da at sample " +
          i.to_string(),
        ),
      )
    }
    true_idx[i] = ci
  }
  let pred = match model.predict(x_eval) {
    Ok(p) => p
    Err(e) => return Err(e)
  }

  let cm : Array[Array[Int32]] = Array::makei(k, fn(_) { Array::make(k, 0) })
  let mut correct = 0
  for i in 0..<n {
    let t = true_idx[i]
    let p = pred.predicted_indices[i]
    cm[t][p] = cm[t][p] + 1
    if t == p {
      correct = correct + 1
    }
  }

  let sens = Array::make(k, 0.0)
  let spec = Array::make(k, 0.0)
  let prec = Array::make(k, 0.0)
  let f1s = Array::make(k, 0.0)
  let mut f1_sum = 0.0

  for c in 0..<k {
    let tp = cm[c][c]
    let mut fn_cnt = 0
    let mut fp_cnt = 0
    for j in 0..<k {
      if j != c {
        fn_cnt = fn_cnt + cm[c][j]
        fp_cnt = fp_cnt + cm[j][c]
      }
    }
    let tn = n - tp - fn_cnt - fp_cnt
    let tp_f = tp.to_double()
    let fn_f = fn_cnt.to_double()
    let fp_f = fp_cnt.to_double()
    let tn_f = tn.to_double()

    sens[c] = if tp + fn_cnt > 0 { tp_f / (tp_f + fn_f) } else { 0.0 }
    spec[c] = if tn + fp_cnt > 0 { tn_f / (tn_f + fp_f) } else { 0.0 }
    prec[c] = if tp + fp_cnt > 0 { tp_f / (tp_f + fp_f) } else { 0.0 }
    let denom = prec[c] + sens[c]
    f1s[c] = if denom > 0.0 { 2.0 * prec[c] * sens[c] / denom } else { 0.0 }
    f1_sum = f1_sum + f1s[c]
  }

  let accuracy = correct.to_double() / n.to_double()
  let macro_f1 = f1_sum / k.to_double()

  // Compute One-vs-Rest ROC-AUC per class and exact binary ROC-AUC when K == 2
  let mut binary_auc : Double? = None
  let mut ovr_sum = 0.0
  let mut ovr_cnt = 0
  if k == 2 {
    // Positive class = class index 1, discriminant score = score[:, 1] - score[:, 0]
    let diff_scores = Array::makei(n, fn(i) {
      pred.scores.data[i * 2 + 1] - pred.scores.data[i * 2 + 0]
    })
    let pos_flags = Array::makei(n, fn(i) { true_idx[i] == 1 })
    let auc = match binary_ovr_roc_auc(diff_scores, pos_flags) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    binary_auc = Some(auc)
    ovr_sum = auc
    ovr_cnt = 1
  } else {
    for c in 0..<k {
      let col_scores = Array::makei(n, fn(i) { pred.scores.data[i * k + c] })
      let pos_flags = Array::makei(n, fn(i) { true_idx[i] == c })
      match binary_ovr_roc_auc(col_scores, pos_flags) {
        Ok(v) => {
          ovr_sum = ovr_sum + v
          ovr_cnt = ovr_cnt + 1
        }
        Err(e) => return Err(e)
      }
    }
  }
  let macro_ovr_roc_auc = if ovr_cnt > 0 {
    ovr_sum / ovr_cnt.to_double()
  } else {
    0.0
  }

  Ok({
    class_labels: model.class_labels.copy(),
    confusion_matrix: cm,
    n_samples: n,
    n_correct: correct,
    accuracy,
    macro_f1,
    per_class_sensitivity: sens,
    per_class_specificity: spec,
    per_class_precision: prec,
    per_class_f1: f1s,
    binary_roc_auc: binary_auc,
    macro_ovr_roc_auc,
  })
}
