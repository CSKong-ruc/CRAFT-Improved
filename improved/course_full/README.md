# CRAFT 完整消融与超参数敏感性实验

**新实验请使用[从零复现](../../REPRODUCE.md)。** 本页保留旧版代码与归档复核说明。新入口可以从新权重重算所有配置，无需原实验的验证记录或测试分数。

阅读 [REPORT.md](REPORT.md)。课堂展示可直接用 [八组消融表](figures/ablation.svg)、[α 曲线](figures/alpha.svg)、[λ 曲线](figures/lambda.svg)、[原版采样热力图](figures/heatmap_recent.svg) 与 [混合采样热力图](figures/heatmap_mix.svg)。另有各数据集两种采样模式并排展示的热力图。仓库保留 SVG。下方命令可以生成离线 HTML、完整 JSON 和 4K PNG。

## 实验约定

- 当前编号按 A = GraphHead、B = 混合采样、C = 时间衰减。旧 factorial 目录的编号按 A = 混合采样、B = 时间衰减、C = GraphHead。protocol.py 按实际参数将旧记录映射为新编号。
- 全部运行使用已有的 CRAFT 主干和 exp01 的 GraphHead，训练时每个正例搭配 32 个负例。固定组中 α 取 0 或 1，λ 取 0 或 0.25。启用混合采样时，对长度超过窗口 L 的历史保留 L − ⌊L/3⌋ 条最近记录，早期记录按事件序号等分后各取中点。
- 每个数据集取种子 0、1、2。验证阶段沿用每个数据集的 16,384 条查询，使用原验证负样本种子。每个种子独立按验证 MRR 选出一组参数。并列时优先原版采样，再依次取较小的 λ、较小的 α。锁定后才匹配已有测试结果或补测。测试使用完整官方候选，每个查询 1 正 100 负，只读取严格早于查询时刻的交互。
- Joint36 和 Joint216 保留原有的两套验证选优结果。Joint176 为本次 11 × 8 × 2 网格的验证选优结果。三者均独立于固定八组，不在测试集上择优。新旧网格有交集，各自也有独有的取值。

## 数据文件

| 文件 | 内容 |
|---|---|
| ablation.csv | 8 行宽表，含开关、固定参数、各数据集与等权平均的测试 MRR 和相对原版增量，均提供样本标准差 |
| test_runs.csv | 132 行，8 个固定组和 3 个独立对照各 12 行，含配置、验证与测试 MRR、复核值、数据来源和各项成本 |
| test_summary.csv | 逐组均值与样本标准差，含每个数据集、等权平均和固定组按图类型的汇总 |
| effects_runs.csv、effects_summary.csv | 独立增量、移除变化、两两交互和纯三项交互，移除变化取移除后的分数减 ABC |
| controls_comparison.csv | Joint176 与两套原有规则、固定 ABC 的配对差异 |
| validation.csv、validation_stats.csv | 完整的 2,112 个验证分数及 704 组均值与样本标准差。selected 为锁定参数标记 |
| alpha_curve.csv、lambda_curve.csv | 固定另外两个模块关闭后对应的曲线数据，含每个种子的原始值 |
| validation_interactions.csv | 70 对非零 α、λ 在各数据集、图类型和四集平均上的交互差分 |
| validation_cost.csv | 补齐验证网格的共享推理时间和观察到的峰值显存 |
| experiment.json（运行 export_data.py 生成） | 上述 CSV 的完整数值、实验设置、候选数量及锁参记录，便于用程序读取 |
| locked.json、validation/、measurements/ | 选择清单、12 份补算验证记录、12 份完整测试计时与核验记录，包含文件哈希与候选指纹 |


test_runs.csv 的 source 字段沿用旧记录编号。factorial/fixed_32、factorial/reference_32 和 sensitivity/test 表示复用严格匹配的历史测试值。new_locked_test 表示首次评测的锁定配置。mrr_check 是资源测量时计算的分数。历史复用值与实测复核值之差为零。初次主干训练日志中的 MRR 与这次 Baseline 的最大差异低于 2 × 10⁻¹⁵，属于浮点累加顺序的差别。

每个数据集用 3 个种子计算均值和样本标准差，分母为 2。跨数据集先按相同种子等权平均，再计算 3 个平均值的样本标准差。所有差分用未舍入值计算。时间单位为秒，显存单位为 MiB。retrain_s 恒为零，inherited_train_s 引用旧训练日志。inference_s 为完整测试中该方法所用各阶段耗时之和，含返回 CPU、融合与排名。阶段共用，不能跨行相加。peak_mib 为共享进程中相关阶段的采样峰值，joint_peak_mib 为联合运行峰值，overall_observed_peak_mib 综合历史训练和本次推理。它们无法精确分离单个模块占用的显存。

## 离线复核与重建

保留仓库相对目录。建议使用 Python 3.12。在仓库副本根目录依次运行以下命令，无需 GPU。统计及绘图仅依赖标准库，报告正文的分析针对这批固定记录。

```bash
python improved/course_full/report.py
python improved/course_full/export_data.py
python improved/course_full/plots.py
python improved/course_full/ablation_figure.py
python improved/course_full/web_report.py
```

report.py 校验原验证锁、固定开关、测试候选指纹、分数来源和计时，再生成 CSV 和 Markdown。export_data.py 通过参数坐标重新计算验证交互，检查各组均值和样本标准差。两份绘图脚本默认生成 SVG，如需更新 PNG，可在命令后加 `--png`，需要本机已安装 Chrome、Chromium 或 Edge 及中文字体。web_report.py 将四幅 SVG 内嵌到 HTML。

在项目根目录运行 `python verify_results.py` 核验数据。不要转换锁定脚本和 JSON 的换行符。旧版输入文件保留在相邻的 sensitivity 和 exp01 目录中。历史 JSON 中还包含旧版单负例实验的记录，当前仅使用 32 负例版本。

## 从权重重新推理

这部分需要原服务器项目中的 Jittor、JittorGeometric、CUDA、数据、runs 下的主干权重及训练记录、exp01 下的 GraphHead 权重、旧版 sensitivity 记录与项目原始代码。仓库提供两套 GraphHead 权重，未包含主干权重和原始数据。重新训练会改变权重哈希，不能直接混用原锁和新权重。

下列命令从已有项目根目录执行，使用新的同级目录避免覆盖原实验。示例中的 GPU 编号按机器的空闲设备选择。完整重放才需要这一步。

```bash
set -e
target=$(mktemp -d improved/course_replay.XXXXXXXX)
cp improved/course_full/*.py "$target/"
env/bin/python "$target/protocol.py"
export CUDA_VISIBLE_DEVICES=0
bash run-python.sh "$target/fill_grid.py" > "$target/validation.log" 2>&1
bash run-python.sh "$target/measure.py" > "$target/measure.log" 2>&1
env/bin/python "$target/report.py"
env/bin/python "$target/export_data.py"
env/bin/python "$target/plots.py"
env/bin/python "$target/ablation_figure.py"
env/bin/python "$target/web_report.py"
```

fill_grid.py 在每轮合并 140 个历史验证分数和 36 个缺失分数，先完成全部锁定。measure.py 在读入锁后按需评测并采集资源。两者均在每个分块内共享 GraphHead 输出，同一采样方式和 λ 的 CRAFT 前向结果供全部 α 使用。已有锁的目录会拒绝再次写入验证选择。
