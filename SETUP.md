# 手工安装、训练主干与复测原 36 组网格

**复现完整报告请先看[从零复现](REPRODUCE.md)。** 新入口为 `bash run-experiments.sh --setup full`。本页保留低层命令。第 4–6 节按旧 Joint36 选参，不能用于复现主表 Joint176。

**仓库包含结构打分网络 GraphHead 的权重和融合配置，未附带 CRAFT 主干权重。** 第一次运行建议先跑通 GoogleLocal 的种子 0。主干只需训练一次，单负例和 32 负例两组都能复用。

| 目标 | 操作 |
|---|---|
| 从零开始跑通一组 | 准备环境和数据 → [训练 CRAFT](#3-训练-craft-主干) → [加载已有 GraphHead](#4-接入已有的-graphhead) |
| 已有配套主干，想重新训练打分网络 | 先检查第 3 节的两个文件，再按[第 5 节](#5-重新训练-graphhead)操作 |
| 重跑四个数据集、三个种子 | 完成第 1、2 节后直接执行[第 6 节](#6-复现原-36-组网格的全部数据集和种子) |
| 只想查看原实验分数 | 阅读[测试结果](improved/RESULTS.md)和[负例数量对照](improved/NEGATIVES.md)，无需训练 |

首次下载项目时执行以下命令。后续命令均在仓库根目录、同一个 Bash 终端中运行。

```bash
git clone https://github.com/CSKong-ruc/CRAFT-Improved.git
cd CRAFT-Improved
```

## 1. 准备 Jittor 和上游实现

原实验使用 Linux、Python 3.12、Jittor 1.3.11.0、G++ 13.3、CUDA 12.6 和一张 NVIDIA H20-3e。系统需提供 Git、GNU patch、curl、flock 和 GNU coreutils。启动脚本使用项目下的 `env/` 虚拟环境、`cuda/` 工具链和 `/usr/bin/g++`。以下步骤用于新工作目录。已有对应环境时，直接选择空闲 GPU，跳过安装和打补丁。

```bash
python3.12 -m venv env
env/bin/python -m pip install -r requirements.lock
git clone https://github.com/AlgRUC/JittorGeometric.git JittorGeometric
git -C JittorGeometric checkout --detach "$(cat upstream-commit.txt)"
patch -d JittorGeometric -p1 < jittor-prelu-compat.patch
export CUDA_VISIBLE_DEVICES=0
```

补丁只调整上游 MLP 中 PReLU 构造函数的参数，匹配本次实验的 Jittor 版本。若复用已安装的 CUDA Toolkit，先确认 `nvcc`、头文件和动态库路径与 [run-python.sh](run-python.sh) 中一致。常见的 Linux CUDA 目录可以按下面的方式链接到项目中。

```bash
# 将该路径换成实际 CUDA 12.6 目录，已有 cuda/ 时跳过此步
ln -s /usr/local/cuda-12.6 cuda
test -x cuda/bin/nvcc
test -d cuda/targets/x86_64-linux/include
test -d cuda/targets/x86_64-linux/lib
bash run-python.sh improved/test_graph.py
bash run-python.sh improved/test_temporal.py
```

## 2. 准备数据

使用 [TGB-Seq 官方发布的 CSV 和固定测试负样本](https://huggingface.co/TGB-Seq/datasets)。每个数据集需要 `data/<名称>/<名称>.csv` 和 `data/<名称>/<名称>_test_ns.npy`。原实验按查询行号和种子 24601 生成验证候选，若目录中额外存在 `<名称>_val_ns.npy`，程序会优先读取它。

只跑 GoogleLocal 时可以单独下载这两个文件。

```bash
mkdir -p data/GoogleLocal
for file in GoogleLocal.csv GoogleLocal_test_ns.npy; do
    if [ ! -s "data/GoogleLocal/$file" ]; then
        curl -fL --retry 3 "https://huggingface.co/datasets/TGB-Seq/GoogleLocal/resolve/main/$file" \
            -o "data/GoogleLocal/$file.part" && mv "data/GoogleLocal/$file.part" "data/GoogleLocal/$file"
    fi
done
grep '  data/GoogleLocal/' data.sha256 | sha256sum -c -
```

如果计划跑全套实验，改用以下命令。下载脚本会跳过已有的非空文件，校验通过后再训练。

```bash
CRAFT_HF_ENDPOINT=https://huggingface.co bash download-data.sh
sha256sum -c data.sha256
env/bin/python check-data.py
```

## 3. 训练 CRAFT 主干

以 GoogleLocal、种子 0 为例。下面的 [run-suite.sh](run-suite.sh) 会调用 [reproduce.py](reproduce.py) 训练原版 CRAFT。`first` 是本次任务的标签，`CRAFT_SEEDS=0` 指定只跑种子 0。请根据实际情况调整 GPU 编号。

```bash
export CUDA_VISIBLE_DEVICES=0
CRAFT_SEEDS=0 bash run-suite.sh first GoogleLocal
```

脚本默认最多训练 200 轮，验证集 MRR 连续 15 轮未提升则早停。每轮为每条训练交互抽取 1 个负例，按验证 MRR 保存最好的主干，训练结束后加载它跑完整测试集。训练可能需要数小时，可在另一个终端用 `tail -f logs/GoogleLocal-seed0.log` 查看进度。各次实测用时见 [baseline-results.csv](baseline-results.csv)。

**训练成功后检查以下两个文件。** 如果已经有同一数据集、同一种子、同一套节点编号下的可信主干，可以直接把配套文件放到此目录，跳过训练。第二条命令依次输出数据集名、种子、最佳轮次和基线测试 MRR。

```bash
ls -lh runs/GoogleLocal-seed0/{best.pkl,metrics.json}
env/bin/python -c 'import json; m=json.load(open("runs/GoogleLocal-seed0/metrics.json")); print(m["config"]["dataset"], m["config"]["seed"], m["best_epoch"], m["test_mrr"])'
```

- `best.pkl` 保存验证集表现最好的 CRAFT 参数。`metrics.json` 包含建模配置、最佳轮次和基线测试 MRR。仓库中的汇总 CSV 无法替代这两个文件。
- 旧程序从 `runs/<数据集>-seed<编号>/` 加载主干。`run-suite.sh` 复用前会检查配套权重和配置。若目录残缺或不匹配，脚本停止并保留原文件。请先备份并移开旧目录，再重试。需要训练中断恢复时使用新入口。
- 若绕过脚本直接运行 `reproduce.py`，需显式传入 `--epochs 200 --patience 15` 才能匹配这里的设置。带 `--limit-train`、`--limit-val` 或 `--limit-test` 的非零限制只适合小规模调试，正式评测会拒绝这类基线。

## 4. 接入已有的 GraphHead

**快速检查。** [predict.py](improved/predict.py) 根据 `--dataset` 和 `--seed` 定位主干，根据 `--root` 定位结构网络的 `head.pkl` 和验证集选出的 `selection.json`。下列命令直接加载两路模型，不更新参数。两组都用完整的 1 正 100 负测试候选。

```bash
# 先在一条验证查询上检查打乱候选顺序后分数是否一致
bash run-python.sh improved/predict.py --dataset GoogleLocal --seed 0 --root improved/exp01 --check

# 依次测试训练时使用 32 个负例、1 个负例的结构网络
bash run-python.sh improved/predict.py --dataset GoogleLocal --seed 0 --root improved/exp01 --test
bash run-python.sh improved/predict.py --dataset GoogleLocal --seed 0 --root improved/exp02-neg1 --test
```

每条 `--test` 命令最后输出一行 JSON。GoogleLocal 的 `count` 应为 43,546，`mrr` 是融合后的测试分数，可与第 3 节同一种子的 `test_mrr` 比较。新训练的主干分数可能和原实验不同。

**正式比较时建议重新选参。** GraphHead 独立训练，可以直接复用。新主干的打分尺度可能变化，下面以单负例组为例，在新目录中只复制结构网络参数及训练记录，让 [evaluate.py](improved/evaluate.py) 重新选择融合权重、时间衰减和采样方式。要测 32 负例组，把 `src` 改为 `improved/exp01` 再运行整段。

```bash
src=improved/exp02-neg1
r=$(mktemp -d improved/exp-retune-XXXXXXXX)
key=GoogleLocal-seed0
mkdir "$r/$key"
cp "$src/$key/head.pkl" "$src/$key/head.json" "$r/$key/"
bash run-python.sh improved/evaluate.py --dataset GoogleLocal --seeds 0 --root "$r"
env/bin/python improved/summarize.py "$r"
echo "结果保存在 $r/detail.csv"
```

程序先在固定的 16,384 条验证查询上选参，将结果写入 `selection.json`，然后评测完整测试集。查看 `detail.csv` 的 `baseline_mrr`、`improved_mrr` 和 `paired_delta`，分别对应重放的基线、融合模型和两者之差。复用网络时，表中的结构训练耗时来自原训练记录。

## 5. 重新训练 GraphHead

如果希望自己训练结构网络，在第 3 节之后直接运行以下命令即可。主干保持冻结。`prepare.py` 只训练结构网络，`evaluate.py` 再加载两路权重选参和测试。把 `--train-negatives 1` 换成 `--train-negatives 32` 即可复现另一组。每次使用新目录。

```bash
r=$(mktemp -d improved/exp-head-XXXXXXXX)
bash run-python.sh improved/prepare.py --dataset GoogleLocal --seeds 0 --root "$r" --train-negatives 1
bash run-python.sh improved/evaluate.py --dataset GoogleLocal --seeds 0 --root "$r"
env/bin/python improved/summarize.py "$r"
bash run-python.sh improved/predict.py --dataset GoogleLocal --seed 0 --root "$r" --test
```

## 6. 复现原 36 组网格的全部数据集和种子

先备齐第 2 节的四个数据集。根目录的 `run-suite.sh` 负责训练 12 个主干。确认每组都已完成后，再运行 `improved/run_suite.sh` 训练和评测两种结构网络。整套实验共用这 12 个主干。两组改进实验的输出目录必须尚未存在。

```bash
export CUDA_VISIBLE_DEVICES=0
CRAFT_SEEDS="0 1 2" bash run-suite.sh baseline GoogleLocal ML-20M YouTube Flickr
```

确认基线训练成功后，执行下面整段。先检查每组所需文件，若有缺失则停止，按第 3 节排查。

```bash
(
    set -eu
    for dataset in GoogleLocal ML-20M YouTube Flickr; do
        for seed in 0 1 2; do
            dir="runs/$dataset-seed$seed"
            if [ ! -s "$dir/best.pkl" ] || [ ! -s "$dir/metrics.json" ]; then
                echo "请检查 $dir 中的主干权重和训练记录" >&2
                exit 1
            fi
        done
    done

    stamp=$(date +%Y%m%d-%H%M%S)
    many="improved/exp-32-$stamp"
    one="improved/exp-1-$stamp"
    bash improved/run_suite.sh "$many" 32
    bash improved/run_suite.sh "$one" 1
    env/bin/python improved/compare_negatives.py "$many" "$one" --csv "$one/comparison.csv"
)
```

基线汇总在根目录的 `results.csv`。两个新目录各自包含逐种子结果 `detail.csv` 和按数据集汇总的 `summary.csv`，单负例组还有配对对照表 `comparison.csv`。不要将新实验写入仓库自带的 `improved/exp01/` 和 `improved/exp02-neg1/`。更多模型细节见[运行说明](improved/README.md)。
