# CRAFT-Improved

用 Jittor 与 JittorGeometric 实现时序图交互预测。在 CRAFT 近期序列分数上加入 GraphHead 的 18 维图特征分数，并分别控制混合历史采样和时间衰减。

[完整项目报告](REPORT.md)　[LaTeX / Overleaf 源码](latex/README.md)　[实验与复核指南](EXPERIMENTS.md)　[环境与训练](SETUP.md)　[代码导读](improved/README.md)

## 从零复现

[完整复现指南](REPRODUCE.md) 给出环境、命令、参数、断点恢复和报告各表的文件位置。需要 Linux、Python 3.12、G++、CUDA Toolkit 和单张 NVIDIA GPU。默认从原始数据训练 CRAFT 和两个 GraphHead，不需要原服务器或任何旧模型。现有报告和归档结果保持不变。

```bash
git clone https://github.com/CSKong-ruc/CRAFT-Improved.git
cd CRAFT-Improved
export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.6  # 改为本机路径
bash run-experiments.sh --setup smoke
```

先用 `smoke` 验证从训练到出表的完整流程。它使用小样本，分数不用于正式比较。已有环境后选下面的命令，直接跑全套也可以用 `bash run-experiments.sh --setup full`。

| 目标 | 命令 |
|---|---|
| 只核对已发布的表格，无需 GPU | `python verify_results.py` |
| 检查环境和四个数据集 | `bash run-experiments.sh check` |
| 完整跑一个数据集和种子 | `bash run-experiments.sh single --dataset GoogleLocal --seed 0` |
| 四个数据集、三个种子，重做报告实验 | `bash run-experiments.sh full` |

完整报告生成在 `replay-output/full/summary/REPORT.md`。同一条命令可以续跑。原服务器 12 个主干累计训练约 72.41 小时，逐轮验证另用约 12.30 小时。若只核对代码，建议先用自检模式。

**主表的验证选优结果为 Joint176，使用 32 个训练负例。** 新流程同时计算 36、216、176 三套验证网格，锁定参数后评测完整测试集，并生成八组消融、18 维特征干预、训练曲线和敏感性图。复训可能有随机波动。

## 主要结果

完整测试集 MRR，取种子 0、1、2 的平均值。每条查询 1 个真实目标和 100 个相同的官方负例。各组只读取查询时刻之前的交互。

| 数据集 | CRAFT | 仅 GraphHead | 直接相加 | 固定三项 | 验证集选参后 |
|---|---:|---:|---:|---:|---:|
| GoogleLocal | 0.629882 | 0.545544 | 0.671423 | 0.677712 | 0.680321 |
| ML-20M | 0.369179 | 0.327847 | 0.449500 | 0.451000 | 0.455731 |
| YouTube | 0.593299 | 0.673681 | 0.672677 | 0.673067 | 0.696398 |
| Flickr | 0.637045 | 0.723060 | 0.733324 | 0.733996 | 0.746598 |
| **等权平均** | **0.557351** | **0.567533** | **0.631731** | **0.633944** | **0.644762** |

直接相加取 α = 1，仅使用原版时序设置。固定三项再启用混合采样与 λ = 0.25 的时间衰减。最后一列按各数据集与种子的验证 MRR 从 176 组中分别选参，锁定后测试。表中 GraphHead 使用 32 个训练负例。

- [结构分单独评测与 18 维特征干预](improved/graph_only/REPORT.md)
- [八组消融、敏感性、联合搜索和计算成本](improved/course_full/REPORT.md)
- [训练曲线](improved/training_curves/README.md) 和 [训练负例对比](improved/NEGATIVES.md)

## 离线核对

从仓库根目录执行 `python verify_results.py`，推荐 Python 3.12。只依赖标准库，在临时副本中重建汇总，核对权重、候选指纹与记录，不需要 GPU。独立评测 GraphHead 的步骤见[实验指南](EXPERIMENTS.md)。

## 从哪里读代码

从 [`Predictor.score`](improved/predict.py) 开始。这段函数按同一批候选提取特征、计算两路分数，再调用 [`fuse`](improved/scoring.py) 相加。想知道某个候选为什么排得更靠前，可以沿下面两条路径分别看。

- **时序分支**　[`source_history`](improved/temporal.py) 决定哪些交互进入窗口，`TemporalCRAFT.get_attention_mask` 再按时间间隔修改注意力。
- **结构分支**　[`StructuralIndex.extract`](improved/features.py) 提取 18 维特征，[`GraphHead`](improved/ranker.py) 用同一套参数给每个候选打分。

训练、验证和测试的调用顺序及关键张量形状见[代码导读](improved/README.md#代码导读)。

## 方法

保留训练好的 CRAFT 权重，用一个小型神经网络为每个候选节点计算额外分数，再将两项加权相加。

- **图结构打分**。从历史交互中提取 18 个特征，包括近期活跃度、入度、出度和局部路径。对用户与物品组成的二部图，考察有共同历史物品的用户是否接触过候选物品。对关注网络，考察有方向的二跳路径。
- **时间衰减**。在交叉注意力中按真实时间间隔降低较早交互的权重。
- **长短期混合采样**。保留最近的交互记录，从更早的历史里分段采样，保持原有序列长度。

## 原 36 组验证网格的训练负例对照

以下结果保留原网格的选参规则，用于比较 GraphHead 训练时的负例数。首页最后一列使用更新后的 176 组网格。

| 数据集 | 测试查询数 | CRAFT 基线 | 改进模型（1 负例） | 改进模型（32 负例） |
|---|---:|---:|---:|---:|
| GoogleLocal | 43,546 | 0.62988 | 0.67516 | 0.67766 |
| ML-20M | 129,291 | 0.36918 | 0.45452 | 0.45499 |
| YouTube | 232,865 | 0.59330 | 0.69337 | 0.69641 |
| Flickr | 609,679 | 0.63705 | 0.74268 | 0.74659 |
| 四个数据集等权平均 | — | **0.55735** | **0.64143** | **0.64391** |

保留原始注意力和采样方式、按旧验证网格单独选择 α 时，1 负例组和 32 负例组的平均 MRR 分别提升 0.08146 和 0.08395。两组测试时都需要为 101 个候选提取结构特征。例如，Flickr 上原版完整测试平均用时 18.66 秒，两种改进模型均约 52 秒。运行时间会受共享服务器负载影响。

## 使用已有权重

仓库提供两个版本共 24 份 GraphHead 权重，未发布主干。若已有配套的 `runs/`，执行 `bash run-experiments.sh single --backbones runs --published-heads --output replay-output/replay` 可从权重重新选参和测试。只想跑 GraphHead 可按[独立评分说明](EXPERIMENTS.md#独立推理与逐维干预)操作。

原版 `predict.py --root improved/exp01 --test` 读取旧 Joint36 配置，四数据集历史平均为 0.643911。它与首页 Joint176 的 0.644762 属于不同选参规则。手工训练和旧版实验见 [SETUP.md](SETUP.md)。

## 参考与致谢

- Lu Yi, Runlin Lei, Fengran Mo, Yanping Zheng, Zhewei Wei, Yuhang Ye. [Future Link Prediction Without Memory or Aggregation](https://arxiv.org/abs/2505.19408). NeurIPS 2025. [作者代码](https://github.com/luyi256/CRAFT)
- 基线实现来自 [AlgRUC/JittorGeometric](https://github.com/AlgRUC/JittorGeometric)，实验版本见 [upstream-commit.txt](upstream-commit.txt)。
- 数据集及评测协议来自 [TGB-Seq](https://tgb-seq.github.io/)。
