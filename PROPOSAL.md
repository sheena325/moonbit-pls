# moonbit-pls 项目申报书

## 基本信息
- 项目名称：MoonBit PLS：纯 MoonBit 多变量统计、交叉分解与化学计量学核心库（`sheena325/pls`）
- 参赛者：sheena325
- 联系方式：3465477557@qq.com
- GitHub 仓库链接：https://github.com/sheena325/moonbit-pls
- 项目方向：MoonBit 科学计算基础库 / 多变量统计与交叉分解基础设施
- 是否为移植项目：是（算法与约定洁净室移植并对齐 `scikit-learn` 的 `cross_decomposition` / `FastICA` / `metrics` 及经典化学计量学文献）

## 项目简介
MoonBit PLS（`sheena325/pls@0.2.2`）是零第三方运行时依赖（仅依赖 `moonbitlang/core`）、原生支持 `js` / `wasm-gc` / `native` 三后端的纯 MoonBit 1.0 多变量统计与交叉分解库。面向需要在浏览器 Wasm-GC、Node.js 或原生 CLI 中处理高维共线性矩阵（$p \gg n$）、双块关联分析、盲源分离与工业过程监控的开发者，项目提供 `Matrix`、`DatasetTable`、`LabeledDatasetTable` 抽象，以及 `SIMPLS`/`NIPALS` 偏最小二乘（`PLS1`/`PLS2`/`PLS-DA`）、正交偏最小二乘 `OPLS`（含 S-Plot）、`PLSSVD`、`PLSCanonical`、经典及岭正则 `CCA`、`FastICA`、PCA Hotelling $T^2$/SPE 过程监控、ASTM E1655 诊断与 Eriksson $Y$-置换检验。

## 通用性说明
- 核心算法覆盖光谱定量、代谢组学标志物筛选、多模态生理指标关联、EEG/ECG 盲源分离与工业多传感器质控等跨行业场景；库内公开的瘦 SVD、对称 Jacobi 特征分解、$F$/正态/$\chi^2$ 分位数、缩放器与 UTF-8/UTF-16 BOM 解析器均可被下游 MoonBit 库直接复用。
- **2026-12-30 生态查重与相邻包说明**：检索最新 `mooncakes.io` 全量 **5,035** 包索引与 GitHub `language:MoonBit` 仓库，除本项目已发布的 `sheena325/pls` 外无偏最小二乘、OPLS、CCA、FastICA 或 Hotelling $T^2$/SPE 同类库。相邻包分工：`zbhzs1/moonjcamp@0.4.0`（JCAMP-DX 读取）与 `Qjoy127/moonspectralprep@0.3.5`（单谱基线/散射预处理）作为直接上游衔接本库；`moonbitstack/moonstat@0.2.4`、`Quietcatalpa/regdiag@0.4.1` 面向常规满秩（$n > p$）回归，`L1r0gn/NMFlib@0.1.6` 侧重无监督非负矩阵分解，本库专攻宽矩阵有监督交叉分解、盲源分离与过程监控。

## 预期使用场景（3 个完整场景）
1. **实验室光谱定量、品种判别与代谢组学漂移过滤（Web Wasm-GC / CLI）**：读取 UTF-8/UTF-16 BOM 与 `mabs`/`ug/L` 自动单位归一化表格，调用 `fit_pls_simpls`、`cross_validate_pls`、`fit_pls_da`、`fit_opls` 完成宽矩阵定量校准、分类评估（混淆矩阵/宏 F1/精确 ROC-AUC）、正交漂移剥离与 `render_opls_splot_svg` 标志物定位，并用 `diagnose_pls_samples` 与 `permutation_test_pls` 防止过拟合。
2. **多模态数据关联与生物电混合信号盲源分离（浏览器端零 Python 依赖）**：在纯 JS/Wasm-GC 中调用 `fit_cca`、`fit_pls_svd`、`fit_pls_canonical` 计算双块典型相关与 Wilks' $\Lambda$/Bartlett $\chi^2$ 检验，或用 `fit_fastica` 分离混合生理/声学通道并输出 `render_fastica_svg`。
3. **工业反应釜多传感器监控与 CI 回归门禁**：通过 `fit_pca_msp` 与 `PcaMspModel::monitor` 计算 Hotelling $T^2$/SPE 控制限并利用 Westerhuis 贡献度定位故障传感器，通过 `tools/pls.cjs`（`audit` / `diff` / `perm-test` / `render-html`，退出码 `0`/`2`/`3` 与 `--out --exclusive` 原子写入）接入自动化 CI 验收门禁。

## 核心功能范围
- 线性代数与分位数内核（`types.mbt`、`linalg.mbt`、`preprocess.mbt`）：单边 Hestenes-Jacobi 瘦 SVD、对称 Jacobi 特征分解、LU/Cholesky、精确 $F$/正态/$\chi^2$ 分位数、SplitMix64 与 NIST FIPS 180-4 SHA-256；
- 偏最小二乘与判别分析（`pls.mbt`、`pls_da.mbt`）：`fit_pls_nipals`、`fit_pls_simpls`、`VIP`、`KFold`/`LeaveOneOut` 交叉验证、`fit_pls_da`/`evaluate_pls_da`（含精确 Mann-Whitney ROC-AUC）；
- 完整交叉分解与正交 PLS（`cross_decomp.mbt`、`opls.mbt`）：`fit_pls_svd`、`fit_pls_canonical`、经典与岭正则 `fit_cca`（含 `audit_cca`）、Trygg & Wold `fit_opls`（严格等价于 `PLS1(K+1)`，含 S-Plot 与 `audit_opls`）；
- 域外诊断与置换验证（`pls_diag.mbt`）：ASTM E1655 杠杆值 $h_i$、得分 $T^2$、$X$-SPE、学生化残差诊断（`diagnose_pls_samples`）及 Eriksson $Y$-置换检验（`permutation_test_pls`）；
- 盲源分离与统计过程监控（`fastica.mbt`、`pca_msp.mbt`）：6 组合 FastICA 与 PCA Hotelling $T^2$/SPE 监控及 Westerhuis 故障贡献度分解；
- Fail-Closed I/O 与可视化（`parser.mbt`、`audit.mbt`、`viz.mbt`、`js/api.mbt`、`tools/pls.cjs`）：纯 MoonBit UTF-8/UTF-16 LE/BE BOM 解码、1-based 行号报错、`16 MiB` CLI 上限、独立审计证书、4 类离线 SVG 与单文件 HTML5 报告；
- 完整测试与双对照验证：`moonc >= 1.0.0-rc3`（实测 `moonc v1.0.0-rc3+59b6157b9`）下 **77 项** MoonBit 测试（含 8 项 `README.mbt.md` 文档测试）三后端 debug 与 `--release` `--deny-warn` 全绿（共 462 项通过）、46 项 CLI 契约、10 项变异包拒绝（含 `verification/` 防泄漏）、独立消费端 `examples/public_consumer/` 三后端一致；18 场景独立 NumPy/SciPy 验证（`verification/verify_oracle.py`，最大误差 `8.171e-14`）及 10 项直连上游 `scikit-learn` 验证（`verification/verify_sklearn.py`，最大误差 `5.684e-14`）；详表见 `VALIDATION.md` 与 `SOURCES.md`；
- 规范外非目标边界：不含深度学习自编码器、Kernel-PLS/PCA、稀疏 $\ell_1$ SPLS、专有二进制仪器格式解包及 GPU/GUI。

## 移植或参考说明
- 原项目名称：scikit-learn（`cross_decomposition` / `FastICA` / `metrics`）及经典化学计量学论文
- 原项目链接：https://github.com/scikit-learn/scikit-learn
- 原项目许可证：BSD-3-Clause（上游版权声明逐字保留于 `NOTICE`）
- 本项目许可证：Apache-2.0（逐字节 OSI 原文 `LICENSE`，CI 校核 SHA-256）

与原项目相比，本项目会做以下简化和重新设计：
- 采用 MoonBit 1.0 原生包结构（`moon.mod` + `moon.pkg`）与 `Result[T, PlsError]` 错误处理，非测试源码零 `unwrap()`/`panic()`/`_ => ()`，剥离 Python/Cython/LAPACK 依赖；
- 纯 MoonBit 收口核心数值求解、UTF-16 字节解码与离线 SVG/HTML 渲染，保证 `js`/`wasm-gc`/`native` 三后端一致并通过 `tools/pls.cjs` 服务 Web 与 CI；
- 补齐上游未内置的 SIMPLS、OPLS/S-Plot、VIP、Hotelling $T^2$/SPE 过程监控、ASTM E1655 诊断与独立数学审计证书；
- 发布与 CI 状态：公开仓 `https://github.com/sheena325/moonbit-pls` 保持 23 个分阶段提交与全绿 CI（绿灯 Run `52773479156`，`https://github.com/sheena325/moonbit-pls/actions/runs/52773479156`，覆盖 `moonc >= 1.0.0-rc3` 及三后端 debug + `--release` 测试）；核心库 **`sheena325/pls@0.2.2`** 已正式发布至 `mooncakes.io`（`https://mooncakes.io/docs/sheena325/pls`，`HTTP 200`，`.moonignore` 严格排除离线 `verification/`、`_build/`、`target/` 与 `.mooncakes/`，支持 `moon add sheena325/pls@0.2.2` 并已通过外部独立工程安装实跑）。
