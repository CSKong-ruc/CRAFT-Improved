# GraphHead 训练与验证曲线

[矢量图](GraphHead.svg) 展示四个数据集在 3 个种子上的均值。每个数据集均用 exp01 的设置，训练阶段每条查询 1 正 32 负，共 65,536 条，12 轮，批量 512，Adam 学习率 0.003。验证用原 16,384 条验证查询，每条 1 正 100 负。四个数据集的候选集合已对照原验证文件核对 SHA-256。验证只对 GraphHead 评分，不融合 CRAFT。

## 如何读图

- 第一行来自 exp01 的 12 份 head.json 原始日志，记录每轮训练中各批次的平均交叉熵。
- 后两行来自同配置的独立 GPU 复跑，每轮结束用该轮权重对同一验证子集计算交叉熵与 MRR。交叉熵按每行所有候选的 logsumexp 减正例分数求均值，MRR 按原版并列平均排名。训练和验证的候选数量不同，不宜直接比较损失高低。
- 原实验没有保存前 11 轮的模型，复跑权重与原权重有差异，不能把复跑的逐轮验证值当作原实验记录。原权重的最终验证值来自直接加载 head.pkl 重新评测。
- 本次实验没有根据验证曲线更改权重或测试结果，没有评测测试集。

## 原始数据

- epochs.csv 含 144 行，original_train_loss 为原始训练损失，replay_train_loss、val_loss、val_mrr 为本次 GPU 复跑的相应指标。需要匹配同一次训练与验证时请使用后三列。
- summary.csv 为 48 行均值与样本标准差，按数据集和轮次分组，标准差分母为 2。
- original_validation.csv 为原 exp01 最终权重的单独评测，按数据集与随机种子分列。
- 4-*.json 为 GPU 复跑记录。仅收录用于报告的 GPU 结果。

在项目根目录运行以下命令可用已保存的记录重建汇总和 SVG，无需 GPU。

```bash
python improved/training_curves/stats.py 4
python improved/training_curves/draw.py
```

如需重新训练并在每轮评估验证集，按 SETUP.md 准备数据与环境后执行 `bash run-python.sh improved/training_curves/replay.py`。脚本向标准输出写入记录，不替换原权重。