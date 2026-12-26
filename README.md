# CRAFT-Improved

用 Jittor 与 JittorGeometric 实现时序图交互预测。在 CRAFT 近期序列分数上加入 GraphHead 的 18 维图特征分数，并分别控制混合历史采样和时间衰减。

[完整项目报告](REPORT.md)　[LaTeX / Overleaf 源码](latex/README.md)　[实验与复核指南](EXPERIMENTS.md)　[环境与训练](SETUP.md)　[代码导读](improved/README.md)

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

## 快速复现

**复现融合模型时，先训练 CRAFT 主干。** 仓库提供 24 份结构打分网络（GraphHead）权重及其验证配置，未附带 CRAFT 主干权重。已有同一数据集、同一种子对应的 `best.pkl` 和 `metrics.json` 时可以复用。两种结构网络共用同一份主干。

先按 [SETUP.md](SETUP.md) 准备环境和数据。下面以 GoogleLocal、种子 0 为例，从仓库根目录运行。训练结束后再执行预测命令。

```bash
export CUDA_VISIBLE_DEVICES=0

# 1. 训练并测试原版 CRAFT，结果写入 runs/GoogleLocal-seed0/
CRAFT_SEEDS=0 bash run-suite.sh first GoogleLocal

# 2. 加载主干，分别接入仓库中的 32 负例和单负例打分网络
bash run-python.sh improved/predict.py --dataset GoogleLocal --seed 0 --root improved/exp01 --test
bash run-python.sh improved/predict.py --dataset GoogleLocal --seed 0 --root improved/exp02-neg1 --test
```

以上两条预测命令沿用仓库中保存的融合参数。正式比较自己训练的主干时，建议[在验证集上重新选参](SETUP.md#4-接入已有的-graphhead)。也可以[重新训练结构分支](SETUP.md#5-重新训练-graphhead)或[复现全部数据集和种子](SETUP.md#6-复现全部数据集和种子)。

仅查看已发布的结果时，下面的命令只依赖 Python 3 标准库，无需训练、GPU 或数据集。

```bash
python improved/compare_negatives.py improved/exp01 improved/exp02-neg1
```

## 参考与致谢

- Lu Yi, Runlin Lei, Fengran Mo, Yanping Zheng, Zhewei Wei, Yuhang Ye. [Future Link Prediction Without Memory or Aggregation](https://arxiv.org/abs/2505.19408). NeurIPS 2025. [作者代码](https://github.com/luyi256/CRAFT)
- 基线实现来自 [AlgRUC/JittorGeometric](https://github.com/AlgRUC/JittorGeometric)，实验版本见 [upstream-commit.txt](upstream-commit.txt)。
- 数据集及评测协议来自 [TGB-Seq](https://tgb-seq.github.io/)。
