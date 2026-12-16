# Data Compliance & Confidentiality Statement

本文档明确说明本公开仓库（`trajectory-semantic-understanding`）的数据来源、权重溯源与赛后保密边界，以便任课教师在不接触任何受限赛事数据的前提下完成全链路代码与实验复查。

## 1. 公开资产来源与合规性

1. **纯合成训练与评测数据（`training/synth_generator.py`、`training/train_adsb_phase.py`、`demo_synthetic/generate_demo.py`）**
   - Model #1 使用 `training/synth_generator.py` 通用多任务航迹仿真器训练，Model #2 使用 `training/train_adsb_phase.py` 内置的独立 ADS-B 飞行阶段仿真器（最多 768 帧均匀时间网格）训练。所有合成航迹、行为标签与检索基准均由作者在比赛公开物理定义与任务规范下独立编写的参数化运动学仿真器生成，不包含任何中国电科“网信杯”官方 Stage 1 或 Stage 2 原始航迹点、真实题干或官方标注。
   - 所有单元测试样例（`tests/`，616 项）均为手工构造的小规模数值与协议测试用例。

2. **自训练轻量模型权重（`weights/`）与训练标签对齐边界说明**
   - `weights/traj_sem_net.pt`（Model #1 v9，`11,912,991` 参数，45.5 MiB，SHA-256 `4c30703a1db8dcf992f24c4472bcfb64e5a932dc5ac3c13954224a3eb32bb49c`）与 `weights/adsb_phase_net.pt`（Model #2，`2,529,416` 参数，9.7 MiB，SHA-256 `91a9163dc848d11d4b264d92881d46620f8f0e0e6a9fab5364ff53313b8384c1`）均仅使用纯合成数据训练生成，未包含任何赛事真实样本记忆，亦未对第三方开源大语言模型权重进行二次分发或微调。
   - 复查发现原训练数据生成路径在清洗移除首部异常点引起 `start_epoch` 变化时未对训练标签执行同步时钟偏移补偿。本仓库现已在 `training/synth_generator.py`（升级至 `DATA_VERSION=5` / `train_val_tensors_v5.pt`）与 `training/train_adsb_phase.py` 中修复该问题；但 `weights/` 中已分发的竞赛权重检查点及其内部保存验证指标（97.70% / 98.31%）仍来自修复前的原训练流程，尚未重新训练。第 2 章与第 5 章全部独立消融（400 轨 Model #1、200 轨 Model #2 与不规则采样 BiCfC 对照）已在评测侧显式执行时钟原点对齐（且 200 轨 Model #2 消融集发生原点偏移的轨数为 0）。

3. **可控实验与匿名聚合遥测（`experiments/`）**
   - `experiments/results_component_ablations.json` 与 `experiments/results_cfc_benchmark.json` 为本机 RTX 4060 运行纯合成可控实验生成的原始 JSON 快照。公开仓库可复查终版模型及其可控实验流程；历史 v8 对照行保留于原始快照，重新运行对应对照需额外通过 `--v8-weights` 提供历史权重；另需说明，`experiments/run_component_ablations.py` 在快照生成后补充了 `execution_device` 运行环境记录字段。
   - `experiments/anonymized_competition_summary.json` 仅汇总公开报告中已披露的脱敏聚合统计量（数据集总规模、版本耗时、线上公开 A 榜得分与汇总遥测计数），不含任何个体航迹、坐标、题号、题干文本或原始运行日志。

## 2. 严格禁止且未包含的受限资产

依据赛事赛后保密要求，本公开仓库严禁并已核查确认不含以下任何内容：

- 赛事官方初赛（Stage 1）及 A 榜正式评测（Stage 2）原始航迹 CSV/JSONL、多边形坐标与题目文件；
- 赛题任务详情文档与评审内部说明 PDF；
- 历次线上真实提交产物（`submission.jsonl` / `submission.zip`）与逐题预测记录；
- 包含真实题号或中间推理文本的原始运行日志（`runner.log` / `metrics.jsonl`）；
- 任何平台访问令牌、API 密钥或本机私有绝对路径。

上述受限原始证据由作者本地封存；如任课教师需要对竞赛实测汇总表（如表 2.1、表 5.6）执行进一步合规核验，作者可在满足赛事保密条款的前提下配合线下查验。

## 3. 自动化模式筛查说明

推送前均运行 `python scripts/pre_push_security_audit.py`，对仓库全量文件的敏感文件名、常见密钥正则、私有路径模式及 50 MiB 单文件体积上限执行自动化筛查。需要说明的是，模式筛查用于降低意外泄密风险，并不替代人工对数据来源与保密边界的实质审核。
