# CRAFT-Improved

用 Jittor 和 JittorGeometric 改进时序图交互预测。给定源节点、查询时间和 101 个候选节点，模型根据此前发生的交互对候选节点排序。

在 TGB-Seq 的四个数据集上，原版 CRAFT 的平均测试 MRR 为 **0.55735**。结构分支训练时，每个正例配 1 个负例得到 **0.64143**，配 32 个负例得到 **0.64391**。两种训练方式在四个数据集、三个随机种子上都超过了同种子的原版 CRAFT。测试统一使用 1 个正例和 100 个负例。

[从训练 CRAFT 到复测改进模型](SETUP.md) · [模型与运行说明](improved/README.md) · [32 负例消融实验](improved/RESULTS.md) · [训练负例对照](improved/NEGATIVES.md) · [逐种子结果](improved/exp02-neg1/comparison.csv)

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

## 测试结果

每行是种子 0、1、2 的平均 MRR。每个模型使用相同的官方测试查询和负样本。历史特征只使用严格早于查询时刻的交互。时间衰减、采样方式和融合权重在固定抽取的 16,384 条验证查询上选择，测试覆盖全部官方测试查询。

| 数据集 | 测试查询数 | CRAFT 基线 | 改进模型（1 负例） | 改进模型（32 负例） |
|---|---:|---:|---:|---:|
| GoogleLocal | 43,546 | 0.62988 | 0.67516 | 0.67766 |
| ML-20M | 129,291 | 0.36918 | 0.45452 | 0.45499 |
| YouTube | 232,865 | 0.59330 | 0.69337 | 0.69641 |
| Flickr | 609,679 | 0.63705 | 0.74268 | 0.74659 |
| 四个数据集等权平均 | — | **0.55735** | **0.64143** | **0.64391** |

保留原始注意力和采样方式、只加入结构网络时，1 负例组和 32 负例组的平均 MRR 分别提升 0.08146 和 0.08395。两组测试时都需要为 101 个候选提取结构特征。例如，Flickr 上原版完整测试平均用时 18.66 秒，两种改进模型均约 52 秒。运行时间会受共享服务器负载影响。

## 快速复现

**首次运行先训练 CRAFT 主干。** 仓库提供 24 份结构打分网络（GraphHead）权重及其验证配置，未附带 CRAFT 主干权重。已有同一数据集、同一种子对应的 `best.pkl` 和 `metrics.json` 时可以复用。两种结构网络共用同一份主干。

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
