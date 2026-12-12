# CRAFT-Improved

用 Jittor 和 JittorGeometric 改进时序图交互预测。给定源节点、查询时间和 101 个候选节点，模型根据此前发生的交互对候选节点排序。

在 TGB-Seq 的四个数据集上，**平均测试 MRR 从 0.55735 提升到 0.64391**。四个数据集各运行三个随机种子，12 组配对实验均有提升。

[环境与数据准备](SETUP.md) · [模型与运行说明](improved/README.md) · [消融实验与开销](improved/RESULTS.md) · [逐次结果](improved/exp01/detail.csv)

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

| 数据集 | 测试查询数 | CRAFT 基线 | 改进模型 | 相对提升 |
|---|---:|---:|---:|---:|
| GoogleLocal | 43,546 | 0.62988 | 0.67766 | 7.59% |
| ML-20M | 129,291 | 0.36918 | 0.45499 | 23.24% |
| YouTube | 232,865 | 0.59330 | 0.69641 | 17.38% |
| Flickr | 609,679 | 0.63705 | 0.74659 | 17.20% |

主要增益来自图结构打分。保留原始注意力和采样方式、只加入结构网络时，四个数据集的平均 MRR 提升了 0.08395。额外的图查询也增加了推理开销，例如 Flickr 完整测试的平均推理时间从 18.66 秒增加到 52.22 秒。两组时间来自不同运行，会受服务器负载影响。

## 快速复现

仅查看已有实验结果时，在仓库根目录运行以下命令即可，无需 GPU 或数据集。

```bash
python improved/summarize.py improved/exp01
```

仓库包含 12 组新增网络权重和验证集选出的配置。运行模型还需要 TGB-Seq 数据、JittorGeometric 和对应的 CRAFT 基线权重，这些文件未随仓库分发。先按 [SETUP.md](SETUP.md) 准备环境和数据，并用 [reproduce.py](reproduce.py) 重建基线。

```bash
# 用已保存的新增权重和配置复测 GoogleLocal
CUDA_VISIBLE_DEVICES=0 bash run-python.sh improved/predict.py --dataset GoogleLocal --seed 0 --test

# 四个数据集的基线都准备好后，重新训练新增网络并评测
CUDA_VISIBLE_DEVICES=0 bash improved/run_suite.sh
```

## 参考与致谢

- Lu Yi, Runlin Lei, Fengran Mo, Yanping Zheng, Zhewei Wei, Yuhang Ye. [Future Link Prediction Without Memory or Aggregation](https://arxiv.org/abs/2505.19408). NeurIPS 2025. [作者代码](https://github.com/luyi256/CRAFT)
- 基线实现来自 [AlgRUC/JittorGeometric](https://github.com/AlgRUC/JittorGeometric)，实验版本见 [upstream-commit.txt](upstream-commit.txt)。
- 数据集及评测协议来自 [TGB-Seq](https://tgb-seq.github.io/)。
