# Trajectory Semantic Understanding & Cross-Modal Retrieval

面向不规则多模态航迹数据的**时空语义理解与跨模态检索**系统（东北大学计算机科学与工程学院《机器学习》课程项目公开复查代码库）。本项目基于中国电科“网信杯”人工智能创新大赛 B01 赛题工程实践整理脱敏，并补充了可控组件消融实验与面向不规则采样的连续时间液态神经网络（BiCfC）对照实验。

---

## 1. 数据合规与保密边界声明

严格遵循赛事赛后数据保密要求，本公开仓库执行**最小必要暴露原则**：

- **已包含（100% 原创与可复现资产）**：
  - 完整系统源码（`src/`）：时空跳变清洗、多尺度物理特征提取、空间几何引擎、多任务语义分割与 ADS-B 飞行阶段推理、Task 1 分型路由与缓解位置偏置的循环移位复核、Task 2 三阶段跨模态检索与两轮精排、生成截断检测与结构化输出恢复网关；
  - 纯合成训练脚本与轻量权重（`training/`、`weights/`）：`weights/traj_sem_net.pt`（11,912,991 参数，45.5 MiB，SHA-256 `4c30703a...bb49c`）基于 `training/synth_generator.py` 通用多任务合成轨迹生成器训练，`weights/adsb_phase_net.pt`（2,529,416 参数，9.7 MiB，SHA-256 `91a9163d...84c1`）基于 `training/train_adsb_phase.py` 独立 ADS-B 飞行阶段仿真器（最多 768 帧均匀网格）训练，合计 14,442,407 参数（占赛事 4B 专用模型上限的 0.3611%）。注：仓库训练脚本现已补全清洗起止时间原点偏移补偿，而 `weights/` 中分发的竞赛权重检查点及其内部验证指标来自修复前原训练流程（尚未重训）；第 2/5 章全部独立消融均在评测侧显式执行时钟原点对齐；
  - 纯离线单元测试（`tests/`，616 项）、确定性合成端到端演示（`demo_synthetic/`）、课程报告可控实验脚本与原始 JSON 快照（`experiments/`），以及脱敏后的竞赛聚合遥测汇总（`experiments/anonymized_competition_summary.json`）与数据合规声明（`DATA_STATEMENT.md`）；
  - 容器化与运行配置（`Dockerfile`、`run.sh`、`requirements.txt`、`.env.example`）。
- **严禁且未包含**：任何赛事官方初赛（Stage 1）或 A 榜评测（Stage 2）原始航迹/题目数据、官方赛题任务书 PDF、真实提交产物（`submission.jsonl` / `submission.zip`）、线上评测运行日志、平台访问令牌或本机私有路径。仓库内置 `scripts/pre_push_security_audit.py` 模式筛查脚本，对常见敏感文件、私有路径与凭证模式实施自动筛查（详见 `DATA_STATEMENT.md`）。

---

## 2. 教师快速复查与离线复现指南（无需赛事数据与外部 API）

环境要求：**Python 3.12+**（`src/main.py` 强制校验 `>= 3.12`）。安装基础数值依赖与 PyTorch / Pytest：

```bash
pip install -r requirements.txt
pip install torch pytest
```

（本地实测环境：Python 3.12 / 3.13 + PyTorch 2.11.0+cu128 + NumPy 2.3.4 + SciPy 1.16.3 + Shapely 2.2.0 + Pydantic 2.14.4 + Pytest 9.2.0 + RTX 4060；无 GPU 环境下 CPU 亦可完整复现步骤一与步骤二。）

### 步骤一：运行 616 项纯离线单元测试（约 6–15 秒）

```bash
pytest -p no:cacheprovider tests/ -q
```

预期结果：`616 passed`（覆盖清洗算法、几何精确边界插值、神经特征与 Viterbi 解码、Task 1 证据构建与缓解位置偏置的循环移位投票、Task 2 解析与三阶段检索、生成截断补全及严格 JSON Schema 校验）。

### 步骤二：运行端到端合成航迹演示（参考耗时约 4.4 秒，CPU 离线模式）

```bash
# Linux / macOS / Git Bash
python demo_synthetic/generate_demo.py
LLM_SIMULATE=1 B01_TORCH_DEVICE=cpu python src/main.py \
    --input-dir demo_synthetic/input \
    --out-dir demo_synthetic/output \
    --task all
```

```powershell
# Windows PowerShell（运行完毕请清理临时环境变量，避免后续步骤三意外回落至 CPU）
python demo_synthetic/generate_demo.py
$env:LLM_SIMULATE="1"; $env:B01_TORCH_DEVICE="cpu"
python src/main.py --input-dir demo_synthetic/input --out-dir demo_synthetic/output --task all
Remove-Item Env:LLM_SIMULATE -ErrorAction SilentlyContinue
Remove-Item Env:B01_TORCH_DEVICE -ErrorAction SilentlyContinue
```

预期结果：在 `demo_synthetic/output/submission.jsonl` 生成 9/9 条通过输出格式与结构校验的预测记录（含 6 题 Task 1 与 3 题 Task 2），0 校验错误。

### 步骤三：复现课程报告可控实验与安全审计

```bash
# 1) 仓库合规与敏感模式自动筛查
python scripts/pre_push_security_audit.py

# 2) 核心组件消融与 0%–70% 随机丢点压力测试（RTX 4060 快照实测 153.6 s / 约 2.6 分钟；具体耗时受设备与是否指定 --v8-weights 影响）
# 建议输出至新文件名，避免覆盖已提交的完整快照（复现历史 v8 对照行需额外提供 --v8-weights）
python experiments/run_component_ablations.py --out experiments/repro_ablations.json

# 3) 不规则采样液态神经网络（MS-TCN vs BiGRU-dt vs BiCfC）对照实验（RTX 4060 约 13–14 分钟）
python experiments/run_cfc_irregular_benchmark.py --out experiments/repro_cfc_benchmark.json
```

---

## 3. 核心架构与实测指标摘要

### 3.1 仓库结构

```text
trajectory-semantic-understanding/
├── src/                        # 核心算法与推理系统（v10fix 终版）
│   ├── track_cleaner.py        # 重复时戳合并、瞬移突发检测、Hampel 清洗与 ENU 投影
│   ├── physics_segmenter.py    # 确定性物理语义分段与运动学特征计算
│   ├── geo_engine.py           # STRtree 空间索引与多边形边界线性插值进出时段
│   ├── neural_segmenter.py     # Model #1: 86 维物理特征 + MS-TCN + 2层 BiGRU + Viterbi
│   ├── adsb_phase_net.py       # Model #2: 44 维最多 768 帧 ADS-B 飞行阶段网络
│   ├── task1_solver.py         # Task 1 分型路由(1A/1B/1C/1D)、DP 对齐、硬守卫与循环移位投票
│   ├── task2_parser.py         # Task 2 自然语言多约束结构化解析
│   ├── task2_retriever.py      # Task 2 Stage A/B/C 三阶段检索、Allen 时序与两轮精排
│   ├── llm_client.py           # 严格 JSON Schema 网关与生成截断补全恢复
│   └── main.py                 # 统一离线执行与校验入口
├── training/                   # 纯合成数据生成器与 Model #1 / Model #2 训练脚本
├── weights/                    # 自训练双轻量专用模型权重（合计 14.44M）
├── experiments/                # 可控组件消融、BiCfC 对照快照与匿名竞赛聚合遥测
├── DATA_STATEMENT.md           # 数据合规来源与赛后保密边界声明
├── demo_synthetic/             # 确定性合成演示数据生成器（9 题端到端验证）
├── scripts/                    # 合成反作弊审计与推送前安全合规审计脚本
├── tests/                      # 616 项纯离线自动化单元测试
├── Dockerfile / run.sh         # 离线容器化部署入口
└── requirements.txt / .env.example
```

### 3.2 可控离线实验核心结果（RTX 4060 Laptop GPU, PyTorch 2.11.0+cu128）

| 实验模块 | 关键对比配置 | 核心实测指标 | 原始结果文件 |
|---|---|---|---|
| 数据清洗消融（$N=400$，时钟对齐） | 未清洗原始航迹 → 完整时空清洗 | 四头均值 Macro-F1：`81.86% → 97.87%`（`+16.01 pp`）；平面 Seg-F1：`66.76% → 99.00%` | `experiments/results_component_ablations.json` |
| Model #1 容量与解码（$N=400$） | v9 (11.91M+Viterbi) vs 无 Viterbi vs v8 (4.66M) vs 同架构随机初始化对照 | 均值 Seg-F1：`98.26%` vs `97.68%` vs `96.00%` vs `4.67%` | `experiments/results_component_ablations.json` |
| Stage B 检索消融（90 轨×6 族） | 完整融合 vs 去物理 vs 去 Allen vs 清空修饰词 vs 随机初始化网络 | Recall@10：`95.00%` → `93.33%` → `85.00%` → `83.33%` → `50.00%` | `experiments/results_component_ablations.json` |
| 400 轨合成序列问答与累计时长检索（关闭 LLM） | Model #1 v9 vs v8 vs 同架构随机初始化对照（95% 配对自助法 CI） | Task 1：`88.0% / 86.0% / 70.0%`；Task 2 nDCG@10：`98.76% / 94.44% / 9.30%` | `experiments/results_component_ablations.json` |
| 不规则采样液态网络对照（单种子 42，逐帧归一化+逐层掩码） | MS-TCN (0.54M) vs BiGRU-$\Delta t$ (0.64M) vs BiCfC (0.75M) | 70% 缺失 Macro-F1：`83.92%` / `85.45%` / `82.48%`；BiCfC 解耦 $\Delta t$ 探针：联合 `-0.83 pp`（仅门控 `-0.48 pp` / 仅输入 `-0.25 pp`） | `experiments/results_cfc_benchmark.json` |

### 3.3 竞赛真实迭代与口径说明（严格区分已提交线上得分与未提交离线版本）

| 版本 | 线上状态 | 线上 A 榜得分 | 运行平台与并发 | 总耗时 | 关键演进 |
|---|---|---:|---|---:|---|
| `v1` | 已提交 | **61.49** | Kaggle 2×T4 (`Qwen3-8B-AWQ`) | 81.8 min | 初始规则分段与单路检索基线 |
| `v6` | 已提交 | **74.28** | ModelScope A10 (`Qwen3.5-9B-AWQ`, 4 并发) | 65.8 min | 双轻量网络（7.19M）、三阶段检索与 JSON Schema 约束 |
| `v7` | 未提交（离线） | — | ModelScope A10 (4 并发) | 69.1 min | 补全 Task 1 120 题路由覆盖（保留提交机会未作线上提交） |
| `v8` | 已提交 | **81.84** | ModelScope A10 (4 并发) | 92.2 min | 双模型分歧核验、2–3 票缓解位置偏置的循环移位投票与硬几何守卫 |
| `v9` | 未提交（离线） | — | ModelScope A10 (4 并发) | 125.5 min | Model #1 扩容至 11.91M，全量开启 Task 2 思维链精排 |
| `v10fix` | 未提交（超时 54 s） | — | ModelScope A10 (并发数为 6) | 154.0 min | 两轮 Top-K 边界精排（77 题）与生成截断补全（触发 366 次补全请求，选择常规重试 0 次、排序修复 0 次，300/300 合法输出）；程序内部计时 9,237.7 s，墙钟 21:26:55 至次日 00:00:54 打包完成（约 9,239 s），晚于 2026-12-16 00:00:00（北京时间）竞赛截止时间 54 秒未提交 |

---

## 4. 开源协议

本项目代码采用 [MIT License](LICENSE) 发布。系统推理依赖的外部基础编排大模型（如 `Qwen3.5-9B-AWQ`）及第三方开源库（PyTorch、NumPy、SciPy、Shapely、Pydantic、vLLM）均遵循各自原有开源协议，本仓库不二次分发任何第三方模型权重。
