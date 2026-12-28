# MoonBit PLS 项目申报书

## 1. 项目名称

MoonBit PLS：面向化学计量学、判别分类、多变量过程监控与盲源分离的纯 MoonBit 偏最小二乘（SIMPLS / NIPALS / PLS-DA）、FastICA 与 PCA Hotelling $T^2$ / SPE 库（模块名 `sheena325/pls`）

## 2. 项目简介

MoonBit PLS（`sheena325/pls@0.1.0`）是与 **`scikit-learn`（`cross_decomposition.PLSRegression` / `decomposition.FastICA` / `sklearn.metrics`，BSD-3-Clause 许可证）** 数学约定对齐，并融合经典 de Jong (1993) SIMPLS、Wold NIPALS、Hyvärinen & Oja (2000) FastICA 与 Jackson & Mudholkar (1979) 统计过程监控理论的 **Clean-Room 纯 MoonBit 1.0 忠实移植与多变量分析核心库**。项目在零第三方运行时依赖（仅依赖标准库 `moonbitlang/core`）、零 C/Python FFI、非测试 `.mbt` 代码零 `unwrap()`/`panic()`/`abort()`/`todo()`/`Err(_)`/`_ => ()` 通配符的前提下，完整实现了：高稳健稠密线性代数内核（不平方条件数的单边 Hestenes-Jacobi 瘦 SVD、对称循环 Jacobi 特征分解、部分主元 LU、Cholesky 及精确不完全 Beta $F$/正态分位数函数）、三类预处理缩放（`MeanCenter` / `AutoScale` / `Pareto`）、**NIPALS 与 SIMPLS 偏最小二乘回归（`PLS1` / `PLS2`）**、**偏最小二乘判别分析（`PLS-DA`，输出混淆矩阵、准确率、宏 F1、逐类灵敏度/特异度与精确 Mann-Whitney 二分类及宏 OvR ROC-AUC）**、**VIP 特征重要性评分**、无数据泄漏的确定性 **$K$-折与留一交叉验证（PRESS / RMSEP / $Q^2$ 自动选阶）**、**并行（Symmetric）与逐次（Deflationary）FastICA**（全覆盖 `LogCosh`、`Exp`、`Cube` 三类非二次对比函数及确定性 SplitMix64 初始化）、**PCA Hotelling $T^2$ 与 Jackson-Mudholkar SPE/$Q$-残差多变量统计过程监控**（含 Westerhuis 非负变量故障贡献度精确分解）、带纯 MoonBit **UTF-8 / UTF-16 LE BOM / UTF-16 BE BOM** 字节解码（`parse_csv_bytes` / `parse_pls_da_csv_bytes`）、物理单位归一化与 1-based 行号诊断的 fail-closed CSV 解析器、抗篡改独立数学完整性审计证书（`PlsAuditCertificate` / `FastIcaAuditCertificate` / `PcaMspAuditCertificate`，含 NIST FIPS 180-4 SHA-256 指纹）、CI 快照回归比对门禁（`diff`）、带 `16 MiB` 输入上限保护的零依赖 Node CLI 以及零外链纯 MoonBit **SVG 与单文件离线 HTML5 化学计量学诊断报告**。项目完整支持 JS、Wasm-GC、Native 三个后端，在最新 **`moonc v1.0.0-rc3+59b6157b9`** 上全量 **60 项** 测试三后端全绿；经独立 Python + NumPy/SciPy 基准验证全部 **14 类** 核心场景最大绝对误差仅 **`5.329e-14`**，三后端浮点最大漂移仅 **`3.553e-14`**。

## 3. 项目方向与通用性说明

- **方向**：开源基础科学计算与化学计量学库移植 / 多变量统计建模、判别分类、盲源分离与工业过程监控核心引擎 / 工程审计与离线可视化工具链。
- **通用性**：近红外/拉曼光谱定量校准与品种鉴别（典型“宽矩阵”高共线性问题 $p \gg n$）、多通道生物电/声学混合信号盲源分离（如脑电/心电伪迹剔除与鸡尾酒会问题）以及工业反应釜/半导体多传感器批次质量监控（Hotelling $T^2$ 与 SPE 控制图）是分析化学、生物医学工程与智能制造中的核心共性数学问题。`sheena325/pls` 提供不绑定单一业务领域的通用张量与建模抽象（`Matrix`、`DatasetTable`、`LabeledDatasetTable`、`PlsModel`、`PlsDaModel`、`PlsCvResult`、`FastIcaModel`、`PcaMspModel`、`PcaMspMonitorResult`），既可作为纯 MoonBit 依赖库编译为浏览器 Wasm-GC、Node.js 或原生可执行文件，也可通过 `js/` CommonJS 导出与零依赖 Node CLI `tools/pls.cjs`（versioned JSON schema `"moonbit.pls.v1"`，支持 UTF-8/UTF-16 LE/BE BOM 与 16 MiB 防护上限）直接嵌入自动化实验校准流水线与 CI 回归验收门禁。
- **生态查重与相邻包对比说明（2026-12-28 全量概念核查）**：于 **2026-12-28** 对 `mooncakes.io` 全量 **4,936** 个已发布包（`.moonbit-sdk-rc3` 实时索引）及 GitHub `language:MoonBit` 公开仓库，按概念与同义词集合 `fastica, simpls, nipals, pls, pls1, pls2, hotelling, varimax, blind-source, chemometrics` 执行系统查重。核查结果：`mooncakes.io` 上命中 **0** 个偏最小二乘（SIMPLS/NIPALS/PLS-DA）包、**0** 个 FastICA 盲源分离包、**0** 个 PCA Hotelling $T^2$/SPE 多变量过程监控包；GitHub `language:MoonBit` 公开仓库中同样为 **0** 个。下表明确界定 `sheena325/pls` 与现有 4 个相邻 Mooncakes 生态包的职责差异与上下游协同流水线：

| 相邻 Mooncakes 包（版本） | 现有核心能力 | 与 `sheena325/pls` 的核心差异 | 具体生态协同落地场景 |
| --- | --- | --- | --- |
| `Qjoy127/moonspectralprep@0.3.5` | 实验室连续光谱基线校正、Savitzky-Golay 平滑与散射预处理（SNV/MSC） | 专注单谱/谱矩阵前处理，不提供 SIMPLS/NIPALS 多变量定量校准、`PLS-DA` 分类、VIP 波段选择或交叉验证选阶 | **直接上游生态伙伴**：先由 `Qjoy127/moonspectralprep` 对原始近红外/拉曼光谱完成基线与散射校正，校正后的宽光谱矩阵直接送入 `sheena325/pls` 执行 SIMPLS/NIPALS 多组分定量建模、`PLS-DA` 品种判别、VIP 关键吸收波段筛选与 $Q^2$ 交叉验证审计 |
| `zbhzs1/moonjcamp@0.4.0` | JCAMP-DX 实验室标准光谱文件解析器 | 专注仪器数据容器解码，不包含多变量回归、潜变量分解或统计监控算法 | **直接上游光谱数据入口**：由 `zbhzs1/moonjcamp` 读取 FT-IR/NIR/NMR 仪器导出的 JCAMP-DX 光谱表，衔接 `moonspectralprep` 与 `sheena325/pls` 构成全栈纯 MoonBit/Wasm-GC 端到端光谱分析流水线 |
| `moonbitstack/moonstat@0.2.4` | 通用描述统计、参数检验与单变量/常规回归工具 | 面向常规低维样本（$n \gg p$），在宽光谱高共线性矩阵（$p \gg n$，$X^T X$ 奇异）下常规 OLS 不可逆，亦无 FastICA 或 Hotelling $T^2$/SPE 过程控制图 | 在基础统计摘要上可互补使用；面对宽矩阵共线性回归、盲源分离与工业批次 $T^2$/SPE 诊断时由 `sheena325/pls` 的潜变量正交分解与残差控制限引擎承接 |
| `Quietcatalpa/regdiag@0.4.0` | OLS/WLS/GLM 线性回归诊断与残差检验 | 基于满秩设计矩阵假设，不适用于 $p > n$ 宽矩阵光谱建模、多响应 `PLS2`/`PLS-DA`、VIP 筛选或独立成分分析 | `Quietcatalpa/regdiag` 服务于常规满秩计量回归诊断；`sheena325/pls` 专攻高维共线性潜变量校准（SIMPLS/NIPALS）、光谱判别分类（`PLS-DA`）、盲源分离（FastICA）与多变量统计过程监控（PCA-MSP） |

## 4. 预期使用场景（3 个端到端可复现案例）

1. **宽矩阵近红外（NIR）光谱多组分定量校准、`PLS-DA` 品种判别与物理单位不变性流水线**
   - **为谁解决什么问题**：分析化学与食品/制药过程分析技术（PAT）工程师常面临“样本少、波长通道多”（$p > n$）的高度共线性光谱矩阵（上游可来自 `zbhzs1/moonjcamp` 与 `Qjoy127/moonspectralprep`），普通最小二乘因 $X^T X$ 奇异而失效，且需要同时完成多组分定量回归、品种/掺假判别分类、最佳潜变量阶数选择，并保障 Windows 仪器软件导出的 UTF-16 LE/BE BOM 与不同量纲单位（`mabs` + `ug/L` vs `ABS` + `G_L`）下的结果严格一致。
   - **可复现命令与实测输出**：运行 `node tools/pls.cjs pls-simpls -a 4 examples/nir_wide_calibration.csv`、`node tools/pls.cjs pls-simpls -a 4 examples/nir_multi_analyte_3y.csv`、`node tools/pls.cjs pls-da -a 3 examples/spectral_cultivars_plsda.csv` 与 `node tools/pls.cjs cv --algo simpls --max-components 6 --folds 5 --seed 2026 examples/nir_wide_calibration.csv`：在 28 样本 × 40 波长双响应数据集上 4 阶 SIMPLS 取得 **`R^2_X = 0.9756`**、**`R^2_Y = 0.9950`**、**`RMSEC = 0.2483 g/L`**、得分正交误差 **`2.22e-16`**、5 折交叉验证 **`best_q2 = 0.9924`**；在 36 样本 × 32 波长 3 组分数据集（`examples/nir_multi_analyte_3y.csv`）上取得 **`R^2_Y = 0.9977`**（水分 0.9979、蛋白 0.9979、脂肪 0.9969）；在 3 类咖啡品种光谱（`examples/spectral_cultivars_plsda.csv`）上 `PLS-DA` 取得 **`accuracy = 1.0`**、**`macro_f1 = 1.0`**、**`macro_ovr_roc_auc = 1.0`**；而在 `examples/nir_unit_twin_mabs_ugl.csv`（`# X_UNIT: mabs` + `# Y_UNIT: ug/L`）及 UTF-16 LE/BE BOM 输入下系数与 $R^2$/$Q^2$/VIP 相对标准 SI 偏差 **`< 1e-12`** 且 SHA-256 审计指纹完全一致。
2. **多通道生物电 / 鸡尾酒会混合信号 FastICA 盲源分离与白化正交性审计**
   - **为谁解决什么问题**：生物医学信号处理（ECG/EEG 工频与运动伪迹分离）与前端 Wasm-GC 声学分析开发者需要在浏览器或无 Python 环境中对混合观测通道执行可复现的盲源分离，并定量证明白化协方差、解混矩阵正交性与重构保真度满足严格数学约束。
   - **可复现命令与实测输出**：运行 `node tools/pls.cjs fastica --algo parallel --contrast logcosh --seed 42 examples/cocktail_party_mixed.csv` 与 `node tools/pls.cjs render-svg --svg-mode fastica examples/cocktail_party_mixed.csv --out ica.svg`，在 600 采样点 × 3 通道正弦/锯齿/超稀疏类 ECG 双相脉冲混合信号上，Parallel LogCosh 仅用 **`5` 次迭代**收敛，独立审计证书 `audit_fastica` 实测白化误差 **`5.21e-15`**、解混正交误差 **`8.88e-16`**、重构误差 **`4.44e-15`**，Amari 分离性能指数 **`0.00538`**，三路独立源相关恢复度全部 **`> 0.999`**（全套 6 种 `{LogCosh, Exp, Cube} × {Parallel, Deflation}` 组合均验证收敛、正交且三后端一致）。
3. **化工反应釜多传感器 PCA Hotelling $T^2$ & SPE/$Q$-残差实时故障监控与根因定位**
   - **为谁解决什么问题**：流程工业与批次制造工程师需基于正常工况历史传感器数据建立 PCA 统计控制限，实时区分“正常潜空间负荷漂移（Hotelling $T^2$ 报警）”与“传感器漂移/相关结构破坏（SPE/$Q$-残差报警）”，并立即定位肇事传感器、输出可审计的离线报告与 CI 门禁。
   - **可复现命令与实测输出**：运行 `node tools/pls.cjs pca-msp -a 3 --monitor examples/reactor_monitor.csv examples/reactor_train.csv` 与 `node tools/pls.cjs render-html --out report.html --exclusive`，基于 40 批次 × 8 传感器训练数据（3 主元累计解释方差 **`99.89%`**），精确计算 Phase II Hotelling **`T^2 UCL_95 = 9.27`** / **`UCL_99 = 14.13`** 与 Jackson-Mudholkar **`SPE UCL_95 = 0.0200`** / **`UCL_99 = 0.0279`**（与 `scipy.stats.f.ppf` / `norm.ppf` 偏差 `< 5.4e-14`）；对 12 个在线监控批次精准检出 **`6` 个正常批次**、**`3` 个 $T^2$ 负荷漂移报警**与 **`3` 个 SPE 传感器故障报警**，Westerhuis 故障贡献度分解精确锁定第 10、11、12 批次的故障传感器分别为 **`catalyst_conc`**、**`cooling_valve`** 与 **`catalyst_conc`**，方差勾股分解误差仅 **`2.55e-15`**，并一键生成零外链离线 HTML5 完整审计报告。

## 5. 已实现的核心功能、验证结果与非目标边界

### 5.1 规范内核心实现范围（In-Spec Core Scope — 100% 已实现并验证）

- **稠密线性代数与预处理内核（`types.mbt`、`linalg.mbt`、`preprocess.mbt`）**：结构化 1-based 诊断错误 `PlsError`、单边 Hestenes-Jacobi 瘦 SVD（原生支持高矩阵与宽光谱矩阵 $p > n$ 且不平方条件数）、实对称循环 Jacobi 特征分解、部分主元 LU 与 Cholesky 分解、高精度 Lanczos `lgamma` / 修正 Lentz 规则不完全 Beta $F$-分布分位数 `f_dist_quantile` 与标准正态分位数 `normal_quantile`、跨后端位确定 SplitMix64 PRNG、纯 MoonBit NIST FIPS 180-4 SHA-256 指纹，以及 `MeanCenter` / `AutoScale`（`ddof=1`）/ `Pareto` 缩放与 `# X_UNIT:` / `# Y_UNIT:` 物理单位归一化。
- **偏最小二乘校准、判别分类与交叉验证引擎（`pls.mbt`、`pls_da.mbt`）**：完整实现 `fit_pls_nipals`（`PLS1` / `PLS2`，回归模式缩减，与 `scikit-learn` `PLSRegression` 对齐）、`fit_pls_simpls`（de Jong 1993，双次修正 Gram-Schmidt 确保 $\|T^T T - I\|_\infty < 10^{-14}$ 且 `PLS1` 系数与 NIPALS 等价至 `< 1e-11`）、抗大偏置抵消预测 `PlsModel::predict`、`PlsModel::transform_x`、VIP 特征重要性评分（精确满足 $\frac{1}{p}\sum \text{VIP}_j^2 = 1$）、无折间泄漏的确定性 `cross_validate_pls`（`KFold` 与 `LeaveOneOut`），以及完整 `PLS-DA` 分类器（`fit_pls_da` / `predict_pls_da` / `evaluate_pls_da`，输出混淆矩阵、准确率、宏 F1、逐类灵敏度/特异度、精确 Mann-Whitney 二分类 ROC-AUC 与宏 OvR ROC-AUC）。
- **FastICA 盲源分离引擎（`fastica.mbt`）**：中心化 + SVD 单位方差白化（$\frac{1}{n} Z^T Z = I$）、对称去相关 $(W W^T)^{-1/2} W$、**Parallel（对称并行）** 与 **Deflation（逐次正交抽取）** 两种调度、全套 **`LogCosh(alpha)` / `Exp` / `Cube`** 对比函数、支持确定性 SplitMix64 种子与自定义 `w_init`、`transform` / `inverse_transform`、Amari 分离误差 `amari_error` 与最佳配对相关恢复度 `source_recovery_correlations`。
- **PCA 多变量过程监控引擎（`pca_msp.mbt`）**：`fit_pca_msp` 与 `PcaMspModel::monitor`，精确计算 Phase I / Phase II Hotelling $T^2$ 95%/99% 控制限、Jackson-Mudholkar (1979) SPE/$Q$-残差 95%/99% 控制限、三态告警分类（`Normal`/`Warning`/`Alarm`）及非负精确加和的 Westerhuis 变量故障贡献度分解。
- **Fail-Closed 多编码解析、抗篡改审计证书、快照门禁、可视化与 CLI（`parser.mbt`、`datasets.mbt`、`audit.mbt`、`viz.mbt`、`js/api.mbt`、`tools/pls.cjs`）**：纯 MoonBit `decode_text_bytes` / `parse_csv_bytes` / `parse_pls_da_csv_bytes` 严格解码 UTF-8（可选 BOM）、UTF-16 LE BOM、UTF-16 BE BOM 与 CRLF/Fortran `D` 指数（拒绝非法 UTF-8、过长编码、截断 UTF-16、孤立代理项、未知语义指令、`NaN`/`Inf`、参差行并给出 1-based 行号）；三类抗篡改独立审计证书（`audit_pls`、`audit_fastica`、`audit_pca_msp`）与 `diff_pls_snapshots` 门禁；3 类纯 MoonBit XML 安全转义 SVG 与单文件离线 HTML5 报告；4 个 `cmd/*` 演示程序、7 份 `examples/*.csv` 基准数据、独立外部消费者 `examples/public_consumer/` 与带 `16 MiB` 输入上限防护的零依赖 Node CLI `tools/pls.cjs`。

### 5.2 实测验证结果

- **编译器与三后端测试**：`tools/check-moonc-version.py` 强制校验 `moonc >= 1.0.0-rc1`（已于最新 **`moonc v1.0.0-rc3+59b6157b9`** 全绿）、`moon fmt --check`、`.mbti` 冻结检查、`moon check --target all --deny-warn` 全绿；共 **60 项** MoonBit 测试（6 项白盒线性代数/分位数测试 `invariants_wbtest.mbt`、9 项 PLS/VIP/CV/Diff 测试 `pls_test.mbt`、7 项 FastICA 测试 `fastica_test.mbt`、6 项 PCA-MSP 测试 `pca_msp_test.mbt`、7 项解析/单位不变性/可视化测试 `parser_viz_test.mbt`、19 项 UTF-16/单位双胞胎/`PLS-DA`/6 组合 FastICA/P0-5 抗篡改审计对抗测试 `adversarial_plsda_test.mbt` 及 6 项 `README.mbt.md` 可执行文档测试）在 `js` / `wasm-gc` / `native` 三后端 `--deny-warn` 全部 **60 / 60 通过**。
- **独立 Python + NumPy/SciPy 基准验证（`verification/verify_oracle.py`）与上游 `scikit-learn` 直接交叉验证（`verification/verify_sklearn.py`）**：覆盖全部 **14 类** `cmd/audit_suite` 场景（含 3 组分 NIR `PLS2`、`PLS-DA` 多分类/二分类 ROC-AUC 与 `mabs` + `ug/L` 物理单位双胞胎），独立 NumPy/SciPy 整体最大绝对误差 **`5.329e-14`**（单项误差 `1.665e-16` ~ `5.329e-14`），JS / Wasm-GC / Native 三后端最大漂移 **`3.553e-14`**；同时在 `.github/workflows/ci.yml`（绿灯 Run `52338695507`）中直连 PyPI 上游 `scikit-learn` 完成 `PLSRegression`、`FastICA` 与 `sklearn.metrics` 全部 6 项交叉验证，最大绝对误差 **`2.132e-14`**（FastICA 迭代步数完全一致、解混误差 `6.217e-15`、`PLS-DA` 混淆矩阵/宏 F1/ROC-AUC 误差 `0.000e+00`）。
- **打包归档、CLI 契约与外部消费者门禁**：`moon package --list` + `tools/ci-package.py` 验证真包（覆盖全量核心模块、`PROPOSAL.md`、`tools/bench_perf.py`、全部 7 份示例 CSV、OSI Apache-2.0 `LICENSE` SHA-256 及上游 `scikit-learn` BSD-3-Clause `NOTICE`），并成功拦截全部 **9 / 9 对抗变异包**；`tools/ci-consumers.py` 通过 **37 / 37** Node CLI 真实子进程契约测试（含 UTF-16 LE/BE BOM、`> 16 MiB` 上限拦截、`pls-da` 与 `mabs`/`ug/L` 双胞胎）；`tools/ci-public-consumer.py` 在隔离 `moon work` 工作区跨 `js` / `wasm-gc` / `native` 三后端验证 `examples/public_consumer/` 结果一致。
- **Release 实测性能（`tools/bench_perf.py`，`moonc v1.0.0-rc3` 下 14 场景全量 `cmd/audit_suite`，5 次运行中位数）**：Native **`22.58 ms`**、Wasm-GC **`77.93 ms`**、JS **`141.67 ms`**。

### 5.3 规范外非目标边界（Out-of-Spec Non-Goals）

以下能力属于多变量化学计量学核心矩阵算法之外的外部扩展或应用层功能，明确列为本项目范围之外（与 §2/§3 核心目标无任何冲突）：
- 深度学习非线性自编码器、核方法（Kernel-PLS / Kernel-PCA）与稀疏 $\ell_1$ 正则化求解器（SPLS）；
- 二进制仪器专有格式解包（如 JCAMP-DX、SPC、OPUS 等，推荐直接组合上游 Mooncakes 生态包 `zbhzs1/moonjcamp` 与 `Qjoy127/moonspectralprep`）；
- GPU/CUDA 分布式计算后端、交互式桌面 GUI 光谱软件或 Python `scikit-learn` Pipeline 估算器包装层。

## 6. 项目原创性说明

核心数学定义与接口约定以 Clean-Room 方式对齐 `scikit-learn`（`PLSRegression` / `FastICA` / `sklearn.metrics`）及同行评审经典文献（de Jong 1993、Wold et al. 2001、Chong & Jun 2005、Hyvärinen & Oja 2000、Jackson & Mudholkar 1979、Westerhuis et al. 2000）从零以纯 MoonBit 1.0 编写，未拷贝任何上游 Python/Cython/C 源码。项目中的单边 Hestenes-Jacobi 瘦 SVD、对称循环 Jacobi 特征分解、修正 Lentz 规则不完全 Beta $F$-分位数求解器、双次 MGS 正交稳定 SIMPLS、抗抵消缩放预测、`PLS-DA` 分类与精确 Mann-Whitney ROC-AUC、纯 MoonBit UTF-8/UTF-16 LE/BE BOM 字节解码器与带 1-based 行号/物理单位归一化的 fail-closed CSV 解析器、三类抗篡改 FIPS 180-4 SHA-256 独立审计证书、快照回归门禁、零外链 SVG/HTML5 诊断报告、带 16 MiB 防护的 Node CLI 契约套件及独立 NumPy/SciPy 验证框架均为本项目独立原创工程实现。

## 7. 依赖与开源合规说明

- **运行时依赖**：零第三方运行时依赖（仅依赖 MoonBit 标准库 `moonbitlang/core`），零 C/Python FFI。
- **上游算法与许可归属**：API 约定与算法规范参考自 `scikit-learn`（`https://github.com/scikit-learn/scikit-learn`，`BSD-3-Clause` 许可证，`Copyright (c) 2007-2024 The scikit-learn developers.`）。完整上游 BSD-3-Clause 版权与免责声明已逐字保留于仓库 `NOTICE` 与 `SOURCES.md`。
- **三级基准数据溯源（详见 `SOURCES.md`）**：
  - Tier 1 原创合成（Apache-2.0）：`nir_wide_calibration_dataset`（`examples/nir_wide_calibration.csv`）、`nir_multi_analyte_3y_dataset`（`examples/nir_multi_analyte_3y.csv`）、`pls1_single_response_dataset`（`examples/nir_unit_twin_mabs_ugl.csv`）、`spectral_cultivars_plsda_dataset`（`examples/spectral_cultivars_plsda.csv`）、`binary_adulteration_plsda_dataset`、`cocktail_party_ica_dataset`（`examples/cocktail_party_mixed.csv`）、`reactor_msp_dataset`（`examples/reactor_train.csv`、`examples/reactor_monitor.csv`）均为本项目解析数学模型生成的原创合成数据集；
  - Tier 2 公有领域法规依据：纯 MoonBit SHA-256 依据美国联邦标准 NIST FIPS PUB 180-4（17 U.S.C. § 105 公有领域）；
  - Tier 3 学术文献与上游规范对齐：数学公式源自上述同行评审化学计量学与信号处理论文及 `scikit-learn` 公开算法规范。仓库未拷贝任何第三方受版权保护实测数据集。
- **离线独立对照工具**：`verification/verify_oracle.py`（Python 3 + NumPy/SciPy）与 `verification/verify_sklearn.py`（对照上游 `scikit-learn`）严格隔离于离线验证目录与 GitHub Actions CI，未链接、未拷贝、亦不随 MoonBit 包归档分发。
- **本项目许可证**：`Apache-2.0`（根目录 `LICENSE` 通过脚本安装 OSI 官方 11,358 字节 LF 原文，`.gitattributes` 锁定 `LICENSE text eol=lf`，SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`，由 `tools/verify-package.py` 与 `verification/verify_oracle.py` 持续校验）。

## 8. GitHub 仓库、Mooncakes 包与提交记录

- **公开 GitHub 仓库与绿灯 CI**：`https://github.com/sheena325/moonbit-pls`（公开仓库，完整可克隆，远端 GitHub Actions 全量 19 步 CI 流水线已在 `moonc v1.0.0-rc3` 上全绿通过，绿灯 Run ID：**`52338695507`**，`https://github.com/sheena325/moonbit-pls/actions/runs/52338695507`，包含三后端 `--deny-warn` 60 项测试、9 变异打包门禁、37 项 CLI 契约、外部公开消费者三后端验证、14 场景 NumPy/SciPy Oracle 及上游 `scikit-learn` 直连交叉验证）。
- **已上线 `mooncakes.io` 核心包**：已通过官方一致账号 `sheena325` 正式发布 **`sheena325/pls@0.1.0`** 至 `mooncakes.io`（在线文档与包主页：`https://mooncakes.io/docs/sheena325/pls`，实测 `HTTP 200`，支持直接 `moon add sheena325/pls@0.1.0`，归档 SHA-256 `0ab4cdfbfcb7643a48cb7d9d6e86323a0d503d2ee71f3e5f8c4adde731a79570`）。
- **本地打包与提交记录**：本地及远端均已通过 `moon package --list` 与 9 项对抗变异归档门禁、`examples/public_consumer/` 三后端隔离工作区验证、37 项 Node CLI 契约测试、14 场景独立 NumPy/SciPy 验证及 `pre-acceptance --check-live` 全量预检（`35 PASS / 0 WARN / 0 FAIL`）；`main` 分支按架构、算法、测试、账号绑定与上线证据分阶段清晰提交，本地 `HEAD` 与远端 `origin/main` 严格同步。
