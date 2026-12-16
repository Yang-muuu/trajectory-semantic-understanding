# Data Compliance & Confidentiality Statement

本文档明确说明本公开仓库（`trajectory-semantic-understanding`）的数据来源、权重溯源与赛后保密边界，以便任课教师在不接触任何受限赛事数据的前提下完成全链路代码与实验复查。

## 1. 公开资产来源与合规性

1. **纯合成训练与评测数据（`training/synth_generator.py`、`demo_synthetic/generate_demo.py`）**
   - 所有合成航迹、行为标签与检索基准均由作者在比赛公开物理定义与任务规范下独立编写的参数化运动学仿真器生成，不包含任何中国电科“网信杯”官方 Stage 1 或 Stage 2 原始航迹点、真实题干或官方标注。
   - 所有单元测试样例（`tests/`，616 项）均为手工构造的小规模数值与协议测试用例。

2. **自训练轻量模型权重（`weights/`）**
   - `weights/traj_sem_net.pt`（Model #1 v9，`11,912,991` 参数，45.5 MiB）与 `weights/adsb_phase_net.pt`（Model #2，`2,529,416` 参数，9.7 MiB）均仅使用本仓库纯合成数据训练生成，未包含任何赛事真实样本记忆，亦未对第三方开源大语言模型权重进行二次分发或微调。

3. **可控实验与匿名聚合遥测（`experiments/`）**
   - `experiments/results_component_ablations.json` 与 `experiments/results_cfc_benchmark.json` 为本机 RTX 4060 运行纯合成可控实验生成的原始 JSON 快照，均可由任课教师使用本仓库脚本独立复现。
   - `experiments/anonymized_competition_summary.json` 仅汇总公开报告中已披露的脱敏聚合统计量（数据集总规模、版本耗时、线上公开 A 榜得分与汇总遥测计数），不含任何个体航迹、坐标、题号、题干文本或原始运行日志。

## 2. 严格禁止且未包含的受限资产

依据赛事赛后保密要求，本公开仓库严禁并已核查确认不含以下任何内容：

- 赛事官方初赛（Stage 1）及 A 榜正式评测（Stage 2）原始航迹 CSV/JSONL、多边形坐标与题目文件；
- 赛题任务详情文档与评审内部说明 PDF；
- 历次线上真实提交产物（`submission.jsonl` / `submission.zip`）与逐题预测记录；
- 包含真实题号或中间推理文本的原始运行日志（`runner.log` / `metrics.jsonl`）；
- 任何平台访问令牌、API 密钥或本机私有绝对路径。

上述受限原始证据由作者本地封存；如任课教师需要对竞赛实测汇总表（如表 2.1、表 5.5）执行进一步合规核验，作者可在满足赛事保密条款的前提下配合线下查验。

## 3. 自动化模式筛查说明

推送前均运行 `python scripts/pre_push_security_audit.py`，对仓库全量文件的敏感文件名、常见密钥正则、私有路径模式及 50 MiB 单文件体积上限执行自动化筛查。需要说明的是，模式筛查用于降低意外泄密风险，并不替代人工对数据来源与保密边界的实质审核。
