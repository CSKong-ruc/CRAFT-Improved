# 从原始数据复现 CRAFT-Improved

本页对应 [项目报告](REPORT.md) 的实验设置。默认从零训练，所有方法共享同一份数据划分、候选编号和主干。即使没有 `improved/exp01`、`exp02-neg1`、`sensitivity`、`course_full`、`training_curves`、`graph_only` 或服务器的 `runs/`，也能完成训练和评测。

## 1. 从空目录开始

原实验使用 Linux x86-64、Python 3.12、G++ 13.3、CUDA Toolkit 12.6、Jittor 1.3.11.0 和 H20-3e。先准备 NVIDIA 驱动、可用的单张 GPU、带 venv 的 Python、`/usr/bin/g++`、Git、Bash、GNU patch、coreutils、flock 和 curl。需能访问 GitHub、PyPI 和 Hugging Face，或预先准备对应文件。安装和实验均以普通用户运行。

```bash
git clone https://github.com/CSKong-ruc/CRAFT-Improved.git
cd CRAFT-Improved
export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.6     # 改为本机 Toolkit 路径
bash run-experiments.sh --setup smoke
```

`--setup` 放在模式之前。首次运行创建 `env/`，安装 [锁定依赖](requirements.lock)，为 `cuda/` 建立链接，检出固定的 JittorGeometric 提交并应用 PReLU 补丁。已有目录会保留。若 Python 路径不同，在命令前设置 `PYTHON=/path/to/python3.12`。使用已有环境或自检成功后可省略 `--setup`。首次运行 Jittor 会编译算子，耗时通常较长。

**复现全部实验只需一条命令**，也可在克隆后直接运行这一条。

```bash
bash run-experiments.sh --setup full
```

四个数据集的 CSV 和测试负例共约 1.4 GiB。建议另外留出至少 10 GiB 用于虚拟环境、编译缓存、权重和中间快照。原服务器 12 个主干训练阶段累计约 72.41 小时，逐轮验证另计 12.30 小时，完整新流程还要训练结构分支、搜索并测试。这些是历史分阶段用时，实际耗时取决于设备和负载。

## 2. 选择运行规模

| 命令（准备好环境后） | 执行范围 | 默认输出 |
|---|---|---|
| `bash run-experiments.sh check` | 检查环境、下载并校验四个数据集，不训练 | 终端输出 |
| `bash run-experiments.sh smoke` | GoogleLocal 种子 0，短训练，遍历全部实验分支 | `replay-output/smoke-GoogleLocal-seed0/` |
| `bash run-experiments.sh single` | GoogleLocal 种子 0，正式训练与完整评测 | `replay-output/single-GoogleLocal-seed0/` |
| `bash run-experiments.sh full` | GoogleLocal、ML-20M、YouTube、Flickr，各跑种子 0、1、2 | `replay-output/full/` |

`single` 和 `smoke` 支持 `--dataset YouTube --seed 1`。指定 `--output replay-output/my-run` 可保存独立实验。已准备好数据时加 `--offline` 可禁止下载数据。仅检查一个数据集用 `bash run-experiments.sh check --dataset GoogleLocal`。下载地址可通过 `CRAFT_HF_ENDPOINT` 设置，文件必须匹配 [data.sha256](data.sha256)。

**自检分数不能写入报告。** 自检取前 800 条训练查询、前 256 条主干验证和测试查询，训练主干 2 轮。结构网络从训练段后半抽 1,024 条查询训练 2 轮。网格与结构曲线用相同的 256 条验证子样本。仍需读入该数据集并构建历史索引。

## 3. 从训练到出表

1. 按官方时间划分训练 CRAFT。每轮每个正例配 1 个负例。最多 200 轮，连续 15 轮验证 MRR 未提高则早停。保存最佳权重并按原基线流程评测一次。后续只核对基线分数，不用它选融合参数。
2. 固定主干。按相同的 65,536 条训练查询分别训练 1 负例和 32 负例 GraphHead。两组的真实目标和首个负例逐行核对。记录 12 轮交叉熵。32 负例组在训练完成后用各轮参数计算验证损失和 MRR。原报告的验证曲线来自额外重训，新流程直接使用本次训练期间的快照。
3. 在每个数据集固定相同的 16,384 条验证查询。行抽样种子 25843，验证负例种子 24601。禁止额外的 `*_val_ns.npy` 静默替换候选。时间特征只使用严格早于查询时刻的交互。
4. 为两个头分别计算 Joint36、Joint216 和 Joint176。三套网格共用每批 20 种时序设置的 CRAFT 前向和两次结构分，重复坐标只排名一次。每个数据集和种子写 856 行验证分数，含重复坐标。按各网格的验证 MRR 确定配置，并列时优先近期采样、较小的 λ，再取较小的 α。全部组合先锁参，再运行融合测试。
5. 完整测试每条查询固定 1 正 100 负。用并列平均名次计算倒数排名。各方法使用相同的官方候选。每组输出 28 项测试及 1 项纯时序对照，另有 18 项特征干预。GraphHead 单独排名只用结构分。置换列使用种子 261216，源节点两列改为置零。没有变化的列无法据此判断重要性。
6. 每个数据集先按种子计算均值、样本标准差，再按相同种子对数据集等权平均并计算宏平均的标准差。单种子不报告标准差。保留下降和零差异。

## 4. 报告与文件对应关系

先读输出目录下的 **`summary/REPORT.md`**。表格基于新测数值生成，仓库里的论文和参考结果保持原样。

| 报告内容 | 新实验的 `summary/` 文件 |
|---|---|
| 主实验与逐种子结果 | `test_runs.csv`、`test_summary.csv`、`winners.csv` |
| 固定八组与移除贡献 | `ablation.csv`、`effects.csv`、`effects_summary.csv` |
| 18 维特征分析 | `features.csv`、`features_summary.csv` |
| 负例数与融合权重交叉对照 | `negatives.csv`、`negatives_summary.csv` 和测试表中 Selected 系列 |
| 三个网格与协同效应 | `validation.csv`、`validation_stats.csv`、`controls_summary.csv`、`interactions_summary.csv` |
| 敏感性与联合热力图 | `alpha_curve.csv`、`lambda_curve.csv`、`alpha.svg`、`lambda.svg`、`heatmap_recent.svg`、`heatmap_mix.svg` |
| 收敛与资源开销 | `backbone_epochs.csv`、`epochs.csv`、`GraphHead.svg`、`training.csv`、`stages.csv` 和逐次测试表 |

A 为 CRAFT 加 GraphHead，B 为混合采样，C 为时间衰减。固定组启用 A 时 α = 1，启用 C 时 λ = 0.25。Selected 系列先在 Joint36 的近期采样、无衰减条件下只选择 α，再将其固定到四种时序组合。首页最终结果取 Joint176 且 `negatives=32`。单负例版 Joint176 是额外对照。

`full` 应生成 10,272 条验证记录，其中 Joint176 的 32 负例版正好 2,112 条。测试表共 348 行，包含旧主表的 132 行以及其他对照。筛选 32 负例的 7 个含结构方法 A、AB、AC、ABC、Joint36、Joint216、Joint176，加不含结构的 Baseline、B、C、BC，即可还原这 132 行。特征干预共 216 行，按数据集和列汇总为 72 组。

各次训练文件、逐轮日志、权重、`validation.json`、`test.json` 和阶段日志保存在对应的 `<数据集>-seed<种子>/`。计时单位为秒。各方法的推理时间按用到的共享阶段求和，不能跨方法直接累加。显存单位为 MiB。测试进程采样峰值包含共享计算，无法拆成单模型峰值。缺失测量留空。

## 5. 中断恢复与实验隔离

**中断后重复原命令**，保持参数和输出目录不变。脚本核对 `config.json` 中的代码、依赖、数据摘要和运行环境，再逐一核对各阶段 `*.done.json` 记录的输入和产物摘要。仅完整且一致的阶段可以跳过。一次只能有一个进程写入同一目录。

- 正式主干每 5 轮及训练结束时写入原子快照，自检每轮写入。包含当前和最佳模型、Adam 一二阶矩与步数、采样器状态、早停进度及逐轮日志。恢复时 Jittor 的 dropout 会开启新的随机流，训练不保证逐位一致。阶段完成后删除临时快照，保留最佳模型。
- 若尚无快照，或结构训练、验证、测试阶段中断，保留未完成产物并重跑该阶段。已完成阶段若权重缺失、配置改变或结果被修改，会停止并报错。恢复原文件或换用新的 `--output`，不要将新旧目录拼接。
- 同一个输出目录对应同一批实验。另跑一次独立重复实验时，指定新的输出目录。复训时请以相同协议下的多种子均值、标准差和变化趋势为准。

## 6. 可选的旧权重复测与离线检查

以下入口只用于已有可信模型的情况。公开仓库包含两组 GraphHead 的 24 份参数，不包含原 CRAFT 权重。

```bash
# 复用 runs/GoogleLocal-seed0/ 中的 best.pkl、metrics.json 和可选 epochs.jsonl，重新训练两套头
bash run-experiments.sh single --backbones runs --output replay-output/new-heads

# 复用主干和公开的两个头，重新计算全部验证与测试分数
bash run-experiments.sh single --backbones runs --published-heads --output replay-output/replay

# 推理完成后额外检查。严格模式要求原始权重哈希，MRR 绝对误差不得超过 1e-5
python compare_replay.py replay-output/replay --strict
# 新训练的模型只比较差值，不要求复现同一批参数
python compare_replay.py replay-output/new-heads
```

可只使用 `--published-heads` 并重训主干。公开头只保留原始训练损失，缺少原训练每轮的参数，故此模式不绘制验证曲线。外部主干没有 `epochs.jsonl` 时也不会输出主干曲线记录。新实验仍会重选参数。归档对照检查单独执行，不能反向改变选择。

```bash
# 仅 Python 3.12 标准库，不运行 GPU
python -m unittest -v test_fresh
python verify_results.py

# 环境与 GPU 已准备好时运行原来的 16 项测试
for test in graph temporal scoring training; do
    bash run-python.sh "improved/test_${test}.py" || exit 1
done
```

若需要逐条手工安装、复测原 36 组流程或只跑独立结构分支，可参阅 [SETUP.md](SETUP.md) 和 [EXPERIMENTS.md](EXPERIMENTS.md)。
