#!/usr/bin/env node
"use strict";

const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");

const HELP_TEXT = `moonbit-pls CLI (Pure MoonBit Multivariate Chemometrics, FastICA & PCA-MSP Suite)

Usage:
  node tools/pls.cjs --help
  node tools/pls.cjs pls-simpls  [options] [<input.csv | -> | --stdin | --dataset <name>]
  node tools/pls.cjs pls-nipals  [options] [<input.csv | -> | --stdin | --dataset <name>]
  node tools/pls.cjs cv          [options] [<input.csv | -> | --stdin | --dataset <name>]
  node tools/pls.cjs fastica     [options] [<input.csv | -> | --stdin | --dataset <name>]
  node tools/pls.cjs pca-msp     [options] [<train.csv | -> | --stdin | --dataset <name>]
  node tools/pls.cjs audit       [options] [<input.csv | -> | --stdin | --dataset <name>]
  node tools/pls.cjs diff        [options] <baseline.json> <candidate.json>
  node tools/pls.cjs render-svg  [options] [<input.csv | -> | --stdin | --dataset <name>] [output.svg]
  node tools/pls.cjs render-html [options] [output.html]

Options:
  --stdin                    Read primary CSV input from standard input (strict UTF-8; BOM/CRLF supported)
  --dataset <name>           Built-in benchmark (nir_wide, pls1_calib, cocktail_ica, reactor_train, reactor_monitor)
  --monitor <file>           Monitoring batch CSV file for pca-msp / render-svg --svg-mode pca
  --monitor-dataset <name>   Built-in monitoring dataset (e.g. reactor_monitor)
  --components, -a <n>       Number of latent components / PCs / ICs (default: 4 for PLS, 3 for PCA/ICA)
  --max-components <n>       Maximum component count for cv sweep (default: 6)
  --scaling <mode>           autoscale (default), meancenter, or pareto
  --targets <k>              Override trailing Y target column count (default: auto from header/# TARGETS)
  --algo <name>              PLS algorithm for cv (simpls|nipals) or FastICA (parallel|deflation)
  --contrast <name>          FastICA contrast: logcosh (default), exp, or cube
  --alpha <val>              LogCosh contrast alpha in [1.0, 2.0] (default: 1.0)
  --max-iter <n>             Maximum FastICA iterations (default: 400)
  --tol <val>                Convergence tolerance (FastICA) or diff metric tolerance
  --tol-vip <val>            Diff VIP entrywise tolerance (default: 1e-4)
  --top-k <n>                Top-k VIP ranking comparison depth for diff (default: 5)
  --max-rank-changes <n>     Allowed top-k VIP rank shifts for diff (default: 0)
  --folds <k>                Number of K-fold splits for cv (default: 5)
  --loo                      Use Leave-One-Out cross-validation for cv
  --seed <n>                 Deterministic SplitMix64 integer seed (default: 42 for FastICA, -1 sequential CV)
  --alpha-warn <val>         PCA-MSP warning significance level (default: 0.05 -> 95% UCL)
  --alpha-alarm <val>        PCA-MSP alarm significance level (default: 0.01 -> 99% UCL)
  --phase1                   Use Phase I Hotelling T^2 UCL instead of Phase II for pca-msp monitoring
  --mode <name>              Audit mode (pls-simpls|pls-nipals|fastica|pca-msp; default: pls-simpls)
  --min-q2 <val>             Audit gate minimum Q^2 / R^2_Y (exit 3 on breach)
  --max-rmsep <val>          Audit gate maximum RMSEP / RMSEC (exit 3 on breach)
  --svg-mode <pls|pca|fastica> SVG chart kind for render-svg (default: pls)
  --title <text>             Custom chart/report title for render-svg / render-html
  --out <file>               Write primary output to <file>
  --exclusive                Atomic publish via sibling temp file + fsync + hard link; fail if target exists

JSON Schema:
  All JSON responses include "schema": "moonbit.pls.v1".

Exit codes:
  0  Success / audit certified / diff passed
  2  Usage, file I/O, UTF-8 decoding, exclusive collision, or CSV/parameter validation error
  3  Audit certification failed or snapshot diff exceeded tolerance
`;

function loadCore() {
  const root = path.resolve(__dirname, "..");
  const candidates = [
    path.join(root, "_build", "js", "release", "build", "js", "js.js"),
    path.join(root, "_build", "js", "debug", "build", "js", "js.js"),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) {
      return require(p);
    }
  }
  console.error(
    "Compiled MoonBit JS bundle not found. Run: moon build --target js --release"
  );
  process.exit(2);
}

function decodeStrictUtf8(buf, label) {
  const dec = new TextDecoder("utf-8", { fatal: true, ignoreBOM: false });
  try {
    return dec.decode(buf);
  } catch (err) {
    console.error(`Invalid UTF-8 encoding in ${label}: ${err.message}`);
    process.exit(2);
  }
}

function readStrictFile(filePath) {
  let raw;
  try {
    raw = fs.readFileSync(filePath);
  } catch (err) {
    console.error(`Failed to read '${filePath}': ${err.message}`);
    process.exit(2);
  }
  return decodeStrictUtf8(raw, filePath);
}

function atomicWrite(outPath, content, exclusive) {
  const resolved = path.resolve(outPath);
  const dir = path.dirname(resolved);
  fs.mkdirSync(dir, { recursive: true });
  if (!exclusive) {
    fs.writeFileSync(resolved, content, "utf8");
    return;
  }
  if (fs.existsSync(resolved)) {
    console.error(`Refusing to overwrite existing target with --exclusive: ${outPath}`);
    process.exit(2);
  }
  const tmpName = `.pls-tmp-${process.pid}-${crypto.randomBytes(6).toString("hex")}`;
  const tmpPath = path.join(dir, tmpName);
  let fd;
  try {
    fd = fs.openSync(tmpPath, "wx", 0o600);
    fs.writeFileSync(fd, content, "utf8");
    fs.fsyncSync(fd);
    fs.closeSync(fd);
    fd = undefined;
    fs.linkSync(tmpPath, resolved);
  } catch (err) {
    if (fd !== undefined) {
      try {
        fs.closeSync(fd);
      } catch (_) {}
    }
    try {
      if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
    } catch (_) {}
    console.error(`Atomic --exclusive publish failed for '${outPath}': ${err.message}`);
    process.exit(2);
  }
  try {
    fs.unlinkSync(tmpPath);
  } catch (_) {}
}

function parseIntArg(flag, val) {
  if (val === undefined || !/^-?\d+$/.test(val)) {
    console.error(`Invalid integer value for ${flag}: ${val}`);
    process.exit(2);
  }
  return Number.parseInt(val, 10);
}

function parseFloatArg(flag, val) {
  const n = Number(val);
  if (val === undefined || val.trim() === "" || !Number.isFinite(n)) {
    console.error(`Invalid numeric value for ${flag}: ${val}`);
    process.exit(2);
  }
  return n;
}

function parseArgs(argv) {
  if (argv.length === 0 || argv.includes("--help") || argv.includes("-h")) {
    process.stdout.write(HELP_TEXT);
    process.exit(0);
  }
  const cmd = argv[0];
  const validCmds = new Set([
    "pls-simpls",
    "pls-nipals",
    "cv",
    "fastica",
    "pca-msp",
    "audit",
    "diff",
    "render-svg",
    "render-html",
  ]);
  if (!validCmds.has(cmd)) {
    console.error(`Unknown subcommand '${cmd}'. Run --help for usage.`);
    process.exit(2);
  }

  const opts = {
    cmd,
    useStdin: false,
    dataset: null,
    monitor: null,
    monitorDataset: null,
    components: null,
    maxComponents: 6,
    scaling: "autoscale",
    targets: -1,
    algo: "",
    contrast: "logcosh",
    alpha: 1.0,
    maxIter: 400,
    tol: null,
    tolVip: 1e-4,
    topK: 5,
    maxRankChanges: 0,
    folds: 5,
    loo: false,
    seed: null,
    alphaWarn: 0.05,
    alphaAlarm: 0.01,
    phase2: true,
    mode: "pls-simpls",
    minQ2: -1e200,
    maxRmsep: -1.0,
    svgMode: "pls",
    title: "",
    out: null,
    exclusive: false,
    positional: [],
  };

  for (let i = 1; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--stdin") {
      opts.useStdin = true;
    } else if (arg === "--loo") {
      opts.loo = true;
    } else if (arg === "--phase1") {
      opts.phase2 = false;
    } else if (arg === "--exclusive") {
      opts.exclusive = true;
    } else if (arg === "--dataset") {
      opts.dataset = argv[++i];
    } else if (arg === "--monitor") {
      opts.monitor = argv[++i];
    } else if (arg === "--monitor-dataset") {
      opts.monitorDataset = argv[++i];
    } else if (arg === "--components" || arg === "-a") {
      opts.components = parseIntArg(arg, argv[++i]);
    } else if (arg === "--max-components") {
      opts.maxComponents = parseIntArg(arg, argv[++i]);
    } else if (arg === "--scaling") {
      opts.scaling = argv[++i] || "";
    } else if (arg === "--targets") {
      opts.targets = parseIntArg(arg, argv[++i]);
    } else if (arg === "--algo") {
      opts.algo = argv[++i] || "";
    } else if (arg === "--contrast") {
      opts.contrast = argv[++i] || "";
    } else if (arg === "--alpha") {
      opts.alpha = parseFloatArg(arg, argv[++i]);
    } else if (arg === "--max-iter") {
      opts.maxIter = parseIntArg(arg, argv[++i]);
    } else if (arg === "--tol") {
      opts.tol = parseFloatArg(arg, argv[++i]);
    } else if (arg === "--tol-vip") {
      opts.tolVip = parseFloatArg(arg, argv[++i]);
    } else if (arg === "--top-k") {
      opts.topK = parseIntArg(arg, argv[++i]);
    } else if (arg === "--max-rank-changes") {
      opts.maxRankChanges = parseIntArg(arg, argv[++i]);
    } else if (arg === "--folds") {
      opts.folds = parseIntArg(arg, argv[++i]);
    } else if (arg === "--seed") {
      opts.seed = parseIntArg(arg, argv[++i]);
    } else if (arg === "--alpha-warn") {
      opts.alphaWarn = parseFloatArg(arg, argv[++i]);
    } else if (arg === "--alpha-alarm") {
      opts.alphaAlarm = parseFloatArg(arg, argv[++i]);
    } else if (arg === "--mode") {
      opts.mode = argv[++i] || "";
    } else if (arg === "--min-q2") {
      opts.minQ2 = parseFloatArg(arg, argv[++i]);
    } else if (arg === "--max-rmsep") {
      opts.maxRmsep = parseFloatArg(arg, argv[++i]);
    } else if (arg === "--svg-mode") {
      opts.svgMode = argv[++i] || "";
    } else if (arg === "--title") {
      opts.title = argv[++i] || "";
    } else if (arg === "--out") {
      opts.out = argv[++i];
    } else if (arg === "-") {
      opts.positional.push(arg);
    } else if (arg.startsWith("-")) {
      console.error(`Unknown option '${arg}'. Run --help for usage.`);
      process.exit(2);
    } else {
      opts.positional.push(arg);
    }
  }
  if (opts.exclusive && !opts.out) {
    console.error("--exclusive requires --out <file>");
    process.exit(2);
  }
  return opts;
}

function readPrimaryCsv(opts, core) {
  if (opts.dataset !== null) {
    const res = JSON.parse(core.dataset_csv_json(opts.dataset));
    if (!res.ok) {
      process.stdout.write(JSON.stringify(res) + "\n");
      process.exit(2);
    }
    return { csv: res.csv, consumedPositional: 0 };
  }
  if (opts.useStdin || (opts.positional.length >= 1 && opts.positional[0] === "-")) {
    let raw;
    try {
      raw = fs.readFileSync(0);
    } catch (err) {
      console.error(`Failed to read stdin: ${err.message}`);
      process.exit(2);
    }
    if (raw.length === 0) {
      console.error("Empty stdin CSV input");
      process.exit(2);
    }
    return {
      csv: decodeStrictUtf8(raw, "stdin"),
      consumedPositional: opts.positional[0] === "-" ? 1 : 0,
    };
  }
  if (opts.positional.length >= 1) {
    return {
      csv: readStrictFile(opts.positional[0]),
      consumedPositional: 1,
    };
  }
  console.error("Missing CSV input (provide <file.csv>, -, --stdin, or --dataset <name>)");
  process.exit(2);
}

function readMonitorCsv(opts, core) {
  if (opts.monitorDataset !== null) {
    const res = JSON.parse(core.dataset_csv_json(opts.monitorDataset));
    if (!res.ok) {
      process.stdout.write(JSON.stringify(res) + "\n");
      process.exit(2);
    }
    return res.csv;
  }
  if (opts.monitor !== null) {
    return readStrictFile(opts.monitor);
  }
  return "";
}

function emitResult(text, opts, exitCode) {
  if (opts.out) {
    atomicWrite(opts.out, text, opts.exclusive);
  }
  process.stdout.write(text);
  process.exit(exitCode);
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  const core = loadCore();

  if (opts.cmd === "pls-simpls" || opts.cmd === "pls-nipals") {
    const { csv } = readPrimaryCsv(opts, core);
    const algo = opts.cmd === "pls-nipals" ? "nipals" : "simpls";
    const comps = opts.components !== null ? opts.components : 3;
    const raw = core.pls_run_json(csv, algo, comps, opts.scaling, opts.targets);
    const parsed = JSON.parse(raw);
    emitResult(raw + "\n", opts, parsed.ok ? 0 : 2);
  }

  if (opts.cmd === "cv") {
    const { csv } = readPrimaryCsv(opts, core);
    const algo = opts.algo || "simpls";
    const seed = opts.seed !== null ? opts.seed : -1;
    const raw = core.pls_cv_json(
      csv,
      algo,
      opts.maxComponents,
      opts.scaling,
      opts.targets,
      opts.folds,
      seed,
      opts.loo
    );
    const parsed = JSON.parse(raw);
    emitResult(raw + "\n", opts, parsed.ok ? 0 : 2);
  }

  if (opts.cmd === "fastica") {
    const { csv } = readPrimaryCsv(opts, core);
    const algo = opts.algo || "parallel";
    const comps = opts.components !== null ? opts.components : 0;
    const tol = opts.tol !== null ? opts.tol : 1e-10;
    const seed = opts.seed !== null ? opts.seed : 42;
    const raw = core.fastica_run_json(
      csv,
      algo,
      opts.contrast,
      opts.alpha,
      comps,
      opts.maxIter,
      tol,
      seed
    );
    const parsed = JSON.parse(raw);
    emitResult(raw + "\n", opts, parsed.ok ? 0 : 2);
  }

  if (opts.cmd === "pca-msp") {
    const { csv } = readPrimaryCsv(opts, core);
    const monCsv = readMonitorCsv(opts, core);
    const comps = opts.components !== null ? opts.components : 3;
    const raw = core.pca_msp_run_json(
      csv,
      monCsv,
      comps,
      opts.scaling,
      opts.alphaWarn,
      opts.alphaAlarm,
      opts.phase2
    );
    const parsed = JSON.parse(raw);
    emitResult(raw + "\n", opts, parsed.ok ? 0 : 2);
  }

  if (opts.cmd === "audit") {
    const { csv } = readPrimaryCsv(opts, core);
    const comps = opts.components !== null ? opts.components : 3;
    const seed = opts.seed !== null ? opts.seed : 42;
    const raw = core.audit_run_json(
      opts.mode,
      csv,
      comps,
      opts.scaling,
      opts.targets,
      opts.minQ2,
      opts.maxRmsep,
      opts.contrast,
      seed
    );
    const parsed = JSON.parse(raw);
    if (!parsed.ok) {
      emitResult(raw + "\n", opts, 2);
    }
    emitResult(raw + "\n", opts, parsed.certified ? 0 : 3);
  }

  if (opts.cmd === "diff") {
    if (opts.positional.length < 2) {
      console.error("diff requires <baseline.json> <candidate.json>");
      process.exit(2);
    }
    const baseTxt = readStrictFile(opts.positional[0]);
    const candTxt = readStrictFile(opts.positional[1]);
    const tolMetric = opts.tol !== null ? opts.tol : 1e-6;
    const raw = core.diff_snapshots_json(
      baseTxt,
      candTxt,
      tolMetric,
      opts.tolVip,
      opts.topK,
      opts.maxRankChanges
    );
    const parsed = JSON.parse(raw);
    if (!parsed.ok) {
      emitResult(raw + "\n", opts, 2);
    }
    emitResult(raw + "\n", opts, parsed.passed ? 0 : 3);
  }

  if (opts.cmd === "render-svg") {
    const { csv, consumedPositional } = readPrimaryCsv(opts, core);
    const monCsv = readMonitorCsv(opts, core);
    const comps = opts.components !== null ? opts.components : 3;
    const outArg = opts.out || (opts.positional.length > consumedPositional ? opts.positional[consumedPositional] : null);
    const raw = core.render_svg_text(
      opts.svgMode,
      csv,
      monCsv,
      comps,
      opts.scaling,
      opts.targets,
      opts.title
    );
    if (raw.startsWith("{")) {
      process.stdout.write(raw + "\n");
      process.exit(2);
    }
    if (outArg) {
      atomicWrite(outArg, raw, opts.exclusive);
    } else {
      process.stdout.write(raw);
    }
    process.exit(0);
  }

  if (opts.cmd === "render-html") {
    const outArg = opts.out || (opts.positional.length >= 1 ? opts.positional[0] : null);
    const raw = core.render_html_report_text(opts.title);
    if (raw.startsWith("{")) {
      process.stdout.write(raw + "\n");
      process.exit(2);
    }
    if (outArg) {
      atomicWrite(outArg, raw, opts.exclusive);
    } else {
      process.stdout.write(raw);
    }
    process.exit(0);
  }
}

main();
