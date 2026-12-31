# CRAFT 的时间注意力与图结构打分

**新实验请使用[从零复现](../REPRODUCE.md)。** 本页保留旧版代码与归档复核说明。新入口可以从新权重重算所有配置，无需原实验的验证记录或测试分数。

仓库保存了两组结构打分网络（GraphHead）及其验证配置，每组 12 份。**首次运行请先按[复现说明](../SETUP.md)准备数据和环境，训练对应的 CRAFT 主干。** 两种打分网络共用 `runs/<数据集>-seed<编号>/` 中的 `best.pkl` 和 `metrics.json`。

已有 `craft-reproduction/` 项目时，也可以把本目录放到项目根目录，与 `reproduce.py`、`JittorGeometric/`、`run-python.sh`、`env/`、`data/` 和 `runs/` 放在同一级。

| 结构网络训练方式 | 结果和权重 | 验证及测试候选 |
|---|---|---|
| 1 正 + 32 负（默认） | [exp01](exp01/) | 1 正 + 100 负 |
| 1 正 + 1 负 | [exp02-neg1](exp02-neg1/) | 1 正 + 100 负 |

两组的测试 MRR、结构分支单独表现和训练耗时见[负例数量对照实验](NEGATIVES.md)。

## 代码导读

读一次预测时，先打开 [predict.py](predict.py) 的 `Predictor.score`。同一行代表一次查询，同一列始终代表同一个候选。下面用 `B` 表示查询数，`C` 表示每条查询的候选数，`K` 表示历史窗口长度。

| 想弄清的问题 | 入口 | 输入和输出 |
|---|---|---|
| 节点编号和负例从哪里来 | [prepare.py](prepare.py) · `Data.candidates` | 划分内的位置映射到全局行号，返回源节点、时间和候选矩阵 `[B, C]` |
| 模型能读取哪些事件 | [temporal.py](temporal.py) · `source_history` | 每条查询得到一组 `[B, K]` 的邻居编号及对应时间戳，右侧补零 |
| 每个候选的结构特征怎么算 | [features.py](features.py) · `StructuralIndex.extract` | 输出特征 `[B, C, 18]` 和最近活跃时间 `[B, C]` |
| 哪些参数参与训练 | [ranker.py](ranker.py) · `fit`、`_listwise_loss` | 每行 1 个正例和 1 或 32 个负例，梯度只更新 `GraphHead` |
| 两种分数怎样合并 | [scoring.py](scoring.py) · `craft_scores`、`head_scores`、`fuse` | 两张 `[B, C]` 分数表按相同列相加，结构分数先乘 α |
| 怎么选参、做消融 | [evaluate.py](evaluate.py) · `tune`、`_select_settings`、`test` | 验证得到 4 × 9 的 MRR 表，固定参数后计算五组测试指标 |

### 顺着一次查询检查特征

1. [`TemporalIndex.before`](../reproduce.py) 和 [`_left`](features.py) 都把时间大于或等于查询时刻的记录排除。采样窗口只影响时序分支，结构分支独立查询原始历史。
2. [`_batch`](features.py) 对每个源节点调用一次 `_mark_paths`，该行所有候选共用标记。`_write_activity` 写入第 1–8 列，源端活跃度与直接关系占第 9–13 列，`_write_matches` 写入第 14–18 列。列号从 1 开始，对应文件顶部的 `FEATURES`。
3. 候选侧按匹配记录计数。如果同一评分者经两部历史电影被标记，但只给候选电影打过一次分，匹配数为 1，两部历史电影的贡献都计入强度。可对照 [test_graph.py](test_graph.py) 的重复匹配测试。

### 三个容易混淆的约定

- `Predictor.query` 接收原始数据集编号，只转换一次。批量接口 `score` 接收内部编号，0 留给填充。
- 正例在第 0 列的约定只用于构造带标签的样本、损失和评测。预测时可以打乱候选顺序，返回的分数随候选一起移动。
- `selection.json` 的 `chosen` 是验证表的行号。第 0 行保留原采样和注意力，第 0 列关闭结构分支。看首行、首列和全表的最优项，就能分别复核三种选参范围。

## 运行方法

从仓库根目录运行。以下示例选用 0 号 GPU，按实际空闲情况设置。第一个命令组只需要 GoogleLocal 的种子 0。已有配套主干时，跳过训练命令。

```bash
export CUDA_VISIBLE_DEVICES=0
CRAFT_SEEDS=0 bash run-suite.sh first GoogleLocal

# 主干训练成功后，直接加载仓库中的结构网络及融合配置
bash run-python.sh improved/predict.py --dataset GoogleLocal --seed 0 --root improved/exp01 --test
bash run-python.sh improved/predict.py --dataset GoogleLocal --seed 0 --root improved/exp02-neg1 --test
```

新主干的打分尺度可能变化。可[复用 GraphHead 并在验证集上重新选参](../SETUP.md#4-接入已有的-graphhead)，也可以按下文重新训练结构网络。

```bash
# 查看两种训练策略的均值和逐种子结果
env/bin/python improved/summarize.py improved/exp01
env/bin/python improved/summarize.py improved/exp02-neg1
env/bin/python improved/compare_negatives.py improved/exp01 improved/exp02-neg1

# 检查历史截断、采样、注意力和候选顺序
bash run-python.sh improved/test_graph.py
bash run-python.sh improved/test_temporal.py
bash run-python.sh improved/test_scoring.py
bash run-python.sh improved/test_training.py
bash run-python.sh improved/predict.py --dataset GoogleLocal --seed 0 --check
```

单条预测用 `--query query.json` 替换 `--test`。JSON 对象包含整数 `src`、秒级时间 `time`、含 101 个整数的数组 `candidates`，均使用原 CSV 的节点编号。输出按分数由高到低排列，分数为排序分值，不是概率。新查询只读当前 CSV 已有的历史，程序不会把新事件写回数据。用于评估时，查询时间应晚于生成这份权重和选择参数的时间段。

重新训练结构网络并评测四个数据集和三个种子时，先按[全套复现步骤](../SETUP.md#6-复现全部数据集和种子)备齐 12 组主干，再任选下面一条命令。第一个参数是新输出目录，第二个参数是每条训练查询的负例数。脚本会拒绝已存在的目录。

```bash
# 默认每个正例配 32 个负例，自动生成新目录
bash improved/run_suite.sh

# 每个正例配 1 个负例
bash improved/run_suite.sh "improved/exp-neg1-$(date +%Y%m%d-%H%M%S)" 1
```

只跑 GoogleLocal 的种子 0 时，可以在训练命令上指定 `--train-negatives 1`。评测从同一目录读取权重和训练配置。

```bash
r=improved/example-$(date +%Y%m%d-%H%M%S)
bash run-python.sh improved/prepare.py --dataset GoogleLocal --seeds 0 --root "$r" --train-negatives 1
bash run-python.sh improved/evaluate.py --dataset GoogleLocal --seeds 0 --root "$r"
env/bin/python improved/summarize.py "$r"
```

## 方法

给定源节点 $u$、时刻 $t$ 和候选 $v$，用同一套规则计算所有候选的分数。冻结原来的 CRAFT 权重。另用 Jittor 训练一个只读图历史的打分网络，最后将两项相加。

$$
s(u,v,t)=s_{\mathrm{CRAFT}}(u,v,t;\lambda,m)+\alpha\,g_{\theta}(x_{uvt})
$$

1. **时间衰减**（`temporal.py`）。在交叉注意力 softmax 前，对每条有效历史加上 $-\lambda\log(1+(t-t_i)/86400)$，以天为单位。填充位和空历史沿用原版行为。关闭衰减时不改变原始注意力。
2. **混合采样**（`temporal.py`）。沿用原模型的容量。二部图取最近 40 条与更早 20 条，社交图取最近 60 条与更早 30 条。更早的部分按事件序号等分，每段取中点。总历史不足 60 或 90 条时保留全部，顺序与原版一致。
3. **候选结构特征**（`features.py`）。对每条查询在有向交互的历史索引上做左边界查找，严格保留 $t_i<t$。18 个特征包括候选的累计入度和出度、近 7 天及 90 天的入度、距上次活跃的时间、源节点活跃度、方向关系和路径统计。二部图用“用户—物品—其他用户—候选物品”三跳路径，非二部图用有方向的二跳关系。热门中间节点按逆对数度降权。匹配按邻接记录计数，可能重复经过同一节点。
4. **训练打分网络**（`ranker.py`）。使用 18→48→24→1 的共享 MLP，隐藏层为 ReLU。每个数据集从训练后半段无放回抽取 65,536 条正例，固定抽样种子 1917。负例从训练节点池有放回抽取，剔除该源在同一时刻的所有正例。默认使用 32 个负例。单负例组重放相同的抽样过程，在提取特征前只保留第一个有效负例。每行用交叉熵训练，当候选数为 2 时，损失等于 $\log(1+\exp(s_{-}-s_{+}))$。两组均使用 Adam，学习率 0.003，批量 512，训练 12 轮。网络对每列独立打分，正例所在列只用于损失和评测。
5. **验证选参**（`evaluate.py`）。从验证段以种子 25843 固定抽取 16,384 条查询。沿用原始验证候选生成方式和行号，使用相同的 100 个负例。比较衰减系数 0 或 0.25、是否混合采样、融合权重 0 / 0.125 / 0.25 / 0.5 / 1 / 2 / 4 / 8 / 16，共 36 组。将验证 MRR 最高的配置写入 `selection.json` 后，再使用全部官方测试候选。将 `--val-count 0` 传给新的评测任务可以改为全量验证，这会形成另一套实验。

## 如何读结果

- 两组目录中的 `<数据集>-seed<编号>/head.pkl` 是新增权重，`head.json` 的 `negatives` 记录训练负例数。每个种子共用相同的数据抽样，分别初始化和训练新增网络。
- `selection.json` 的 `validation_grid` 各行依次为原版、时间衰减、混合采样、两者同时使用，各列为递增的融合权重。`chosen` 从 0 开始。选择只依赖验证数据。
- `metrics.json` 和 `detail.csv` 中的 `baseline_mrr` 为同一代码路径下关闭全部改进的重放值，`original_mrr` 是服务器已有的原版结果。两者差异超过 0.00001 时程序会停止汇总该次实验。
- `prior_mrr` 为新增网络单独的结果。`temporal_mrr` 在融合权重为零的四个时间和采样组合中用验证集选优，可能退回原版。`residual_mrr` 固定原始采样和注意力，只选择融合权重。`improved_mrr` 为全部 36 组验证选优后的测试结果。这些对照比较各组用验证集选优后的表现。
- 测试每行使用官方 1 个真实节点和 100 个负例，沿用原始平均并列名次。索引可以一次建好，模型能读取的所有候选特征和邻居都受严格历史截止时间限制。同一时刻的其他正例只用于构造训练或验证的负例，不输入模型。测试不再采样或过滤候选。
- `extra_train_seconds` 包括抽样、特征计算和新增网络训练。训练总时间按历史训练耗时加增量计算，不含验证选参或数据加载。测试推理按选定模型单独计时，包括候选读取、历史提取、两路打分和排名，不计其他对照。峰值显存使用基线、额外训练和评测各阶段的最大进程显存采样值，采样间隔 0.25 秒。共享服务器负载和首次编译会影响用时。
- 图结构查询为控制成本，只展开二部图源最近 24 条及每个中间物品最近 96 条记录，社交图源最近 384 条记录，候选最多回看 128 条记录。累计度数和近期窗口计数仍使用完整严格历史。Numba 只加速 CPU 历史索引，训练与前向网络均使用 Jittor 和 JittorGeometric。
