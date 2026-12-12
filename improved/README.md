# CRAFT 的时间注意力与图结构打分

这个目录可以直接放到已有的 `craft-reproduction/` 下。它与原版共用 `reproduce.py`、`JittorGeometric/`、`run-python.sh`、`env/`、`data/` 和 `runs/<数据集>-seed<编号>/`。原版每组的 `best.pkl` 和 `metrics.json` 都需要保留。增量包包含 12 个新增小模型和各自选出的配置，不含数据集、原 CRAFT 权重和 CUDA 环境。

## 运行方法

从仓库根目录运行。以下示例选用 1 号 GPU，按实际空闲情况设置。

```bash
cd CRAFT-Improved
export CUDA_VISIBLE_DEVICES=1

# 直接复测保存的改进模型，不训练也不重新选参
bash run-python.sh improved/predict.py --dataset GoogleLocal --seed 0 --test

# 查看所有已完成实验的均值和逐种子结果
env/bin/python improved/summarize.py improved/exp01

# 检查历史截断、采样、注意力和候选顺序
bash run-python.sh improved/test_graph.py
bash run-python.sh improved/test_temporal.py
bash run-python.sh improved/predict.py --dataset GoogleLocal --seed 0 --check
```

单条预测用 `--query query.json` 替换 `--test`。JSON 对象包含整数 `src`、秒级时间 `time`、含 101 个整数的数组 `candidates`，均使用原 CSV 的节点编号。输出按分数由高到低排列，分数为排序分值，不是概率。新查询只读当前 CSV 已有的历史，程序不会把新事件写回数据。用于评估时，查询时间应晚于生成这份权重和选择参数的时间段。

重新训练新增模块并评测全部数据集和三个种子时运行以下命令。脚本自动生成新目录，避免改写 `exp01`。也可显式传入未使用过的目录名。

```bash
bash improved/run_suite.sh
```

只跑一组的命令如下。

```bash
r=improved/example-$(date +%Y%m%d-%H%M%S)
bash run-python.sh improved/prepare.py --dataset GoogleLocal --seeds 0 --root "$r"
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
4. **训练打分网络**（`ranker.py`）。使用 18→48→24→1 的共享 MLP，隐藏层为 ReLU。每个数据集从训练后半段无放回抽取 65,536 条正例，固定抽样种子 1917。每个正例配 32 个从训练节点池有放回抽取的负例，剔除该源在同一时刻的正例。训练目标是列表交叉熵，Adam 学习率 0.003，批量 512，12 轮。网络对每列独立打分，正例所在列只用于损失和评测。
5. **验证选参**（`evaluate.py`）。从验证段以种子 25843 固定抽取 16,384 条查询。沿用原始验证候选生成方式和行号，使用相同的 100 个负例。比较衰减系数 0 或 0.25、是否混合采样、融合权重 0 / 0.125 / 0.25 / 0.5 / 1 / 2 / 4 / 8 / 16，共 36 组。将验证 MRR 最高的配置写入 `selection.json` 后，再使用全部官方测试候选。将 `--val-count 0` 传给新的评测任务可以改为全量验证，这会形成另一套实验。

## 如何读结果

- `exp01/<数据集>-seed<编号>/head.pkl` 是新增权重，`head.json` 记录训练曲线和开销。每个种子共用相同的数据抽样，分别初始化和训练新增网络。
- `selection.json` 的 `validation_grid` 各行依次为原版、时间衰减、混合采样、两者同时使用，各列为递增的融合权重。`chosen` 从 0 开始。选择只依赖验证数据。
- `metrics.json` 和 `detail.csv` 中的 `baseline_mrr` 为同一代码路径下关闭全部改进的重放值，`original_mrr` 是服务器已有的原版结果。两者差异超过 0.00001 时程序会停止汇总该次实验。
- `prior_mrr` 为新增网络单独的结果。`temporal_mrr` 在融合权重为零的四个时间和采样组合中用验证集选优，可能退回原版。`residual_mrr` 固定原始采样和注意力，只选择融合权重。`improved_mrr` 为全部 36 组验证选优后的测试结果。这些对照比较各组用验证集选优后的表现。
- 测试每行使用官方 1 个真实节点和 100 个负例，沿用原始平均并列名次。索引可以一次建好，模型能读取的所有候选特征和邻居都受严格历史截止时间限制。同一时刻的其他正例只用于构造训练或验证的负例，不输入模型。测试不再采样或过滤候选。
- `extra_train_seconds` 包括抽样、特征计算和新增网络训练。训练总时间按历史训练耗时加增量计算，不含验证选参或数据加载。测试推理按选定模型单独计时，包括候选读取、历史提取、两路打分和排名，不计其他对照。峰值显存使用基线、额外训练和评测各阶段的最大进程显存采样值，采样间隔 0.25 秒。共享服务器负载和首次编译会影响用时。
- 图结构查询为控制成本，只展开二部图源最近 24 条及每个中间物品最近 96 条记录，社交图源最近 384 条记录，候选最多回看 128 条记录。累计度数和近期窗口计数仍使用完整严格历史。Numba 只加速 CPU 历史索引，训练与前向网络均使用 Jittor 和 JittorGeometric。
