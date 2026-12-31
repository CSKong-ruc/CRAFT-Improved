# 实验与复核指南

[完整报告](REPORT.md) 给出方法和结果。本文说明如何定位数据和运行代码。所有相对路径均从仓库根目录起算。

## 选择运行方式

| 目标 | 需要的输入 | 入口 |
|---|---|---|
| 从原始数据复现报告中的所有实验 | Linux、Python 3.12、CUDA、GPU | [自动安装与全流程](REPRODUCE.md)，`bash run-experiments.sh --setup full` |
| 核对已发布的表格 | 仓库与 Python 3.12 标准库 | `python verify_results.py` |
| 重做 18 维特征干预 | 原始数据、Jittor 环境和仓库内的 GraphHead 权重 | 下文独立推理 |
| 训练 CRAFT 并接入结构分支 | JittorGeometric、数据、GPU | [按步骤训练](SETUP.md) |
| 核验历史 176 组记录及图表 | 离线统计只需已发布记录。恢复原实验的缺失格子还需要哈希一致的主干 | [网格复核](improved/course_full/README.md) |
| 复跑逐轮验证 | 训练环境与数据 | [训练曲线](improved/training_curves/README.md) |

## 先分清实验组

- 仅 GraphHead 完全跳过主干。表中 A 表示保留主干，再加权融合 GraphHead。
- 本文和 course_full 用 A 表示 GraphHead，B 表示混合采样，C 表示时间衰减。旧 sensitivity/factorial 的 A、B、C 分别对应本文 B、C、A。映射见 [protocol.py](improved/course_full/protocol.py) 中的 LEGACY。
- 直接相加与固定消融启用结构分时均为 α = 1。旧版 reference 固定的是各自从验证集选出的 α。Joint36、Joint216、Joint176 为三个独立网格的选参结果，允许某个模块关闭。
- 主干训练用 1 个负例。exp01、exp02-neg1 中的结构网络分别用 32、1 个训练负例。完整测试均为 1 个正例、100 个相同的官方负例。

## 离线复核

```bash
python verify_results.py
```

核对 24 份结构网络权重与原验证记录的摘要，检查三种子候选一致性，在临时目录重新计算锁定选择、MRR 差分、样本标准差、训练曲线与特征表。程序不执行模型前向。汇总时使用未舍入值。仅按数据集等权计算宏平均。

## 独立推理与逐维干预

先按 [环境说明](SETUP.md) 准备数据、Jittor、JittorGeometric 和 GPU。只运行 GraphHead 不需要主干 best.pkl。选择本机可用的 GPU，使用全新的输出目录。

```bash
export CUDA_VISIBLE_DEVICES=0
bash run-python.sh improved/graph_only/run.py --output replay-output/graph-only
env/bin/python improved/graph_only/analysis.py --records replay-output/graph-only
```

四个 JSON、scores.csv、effects.csv、REPORT.md 和 REPORT.html 保存在指定目录。若目录已存在，推理脚本会停止以保护记录。analysis.py 从指定目录读取独立推理结果，并从 course_full/measurements 读取相同测试候选上的基线和直接相加结果。脚本按查询置换一列，源节点的两维共享特征改用置零。打乱后的降幅衡量固定模型的依赖程度。训练阶段不使用这些测试干预结果。

## 结果索引

| 路径 | 内容 |
|---|---|
| [原版结果](baseline-results.csv) | 12 次主干训练和测试 |
| [单负例与 32 负例](improved/exp02-neg1/comparison.csv) | 训练负例数的配对对照 |
| [独立评分](improved/graph_only/scores.csv) | 12 组完整测试与耗时 |
| [特征实验](improved/graph_only/effects.csv) | 72 行，逐项保留 3 个种子的干预分数和差值 |
| [固定 8 组](improved/course_full/ablation.csv) | 统一编号、开关、均值和标准差 |
| [完整测试](improved/course_full/test_runs.csv) | 8 组固定配置与 3 套验证选优，共 132 条记录 |
| [联合搜索](improved/course_full/validation.csv) | 4 × 3 × 11 × 8 × 2 = 2,112 个验证分数，含 1,680 个复用值 |
| [历史网格](improved/sensitivity/RESULTS.md) | 36 组、216 组和两种训练负例数 |
| [原始消融](improved/sensitivity/factorial/RESULTS.md) | 固定权重与旧验证权重的交叉对照，保留旧编号 |
| [训练与验证](improved/training_curves/epochs.csv) | 144 行，原始训练损失和复跑验证结果分列 |

锁定记录与具体权重对应。若训练了新的主干，请用 [新实验入口](REPRODUCE.md) 在新目录重新执行验证和测试，不能把旧网格中的分数与新权重的分数拼接。公开仓库不包含数据集、主干权重、服务器日志或本地环境目录。
