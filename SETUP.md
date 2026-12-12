# 基线复现与改进模型评测

以下命令从仓库根目录运行。只查看结果时可直接阅读[实验报告](improved/RESULTS.md)或用 Python 3 运行 `python improved/summarize.py improved/exp01`。该命令只依赖标准库，会重新生成两份汇总 CSV。

## 1. 准备 Jittor 和上游实现

原实验使用 Linux、Python 3.12、Jittor 1.3.11.0、G++ 13.3、CUDA 12.6 和一张 NVIDIA H20-3e。需要系统提供 Git、GNU patch、curl 和 GNU coreutils。默认启动脚本使用项目下的 `env/` 虚拟环境、`cuda/` 工具链和 `/usr/bin/g++`。以下步骤用于新工作目录。已有相同版本和补丁的环境可以直接沿用。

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

## 2. 准备四个数据集

使用 [TGB-Seq 官方发布的 CSV 和固定测试负样本](https://huggingface.co/TGB-Seq/datasets)。下载和校验脚本只读取各数据集的 `<名称>.csv` 与 `<名称>_test_ns.npy`。数据放在 `data/<名称>/`。为复现本次结果，请勿额外放置验证集负样本，原实验按查询行号和种子 24601 生成验证候选。

```bash
CRAFT_HF_ENDPOINT=https://huggingface.co bash download-data.sh
sha256sum -c data.sha256
env/bin/python check-data.py
```

## 3. 得到对应的 CRAFT 基线

基线的每个种子均需 `runs/<数据集>-seed<编号>/best.pkl` 和同目录的 `metrics.json`。已有可信的原始运行目录时可直接使用这两个文件。仓库中的 [baseline-results.csv](baseline-results.csv) 保留原实验结果。新建实验可先跑 GoogleLocal 的一个种子。

```bash
CRAFT_SEEDS=0 bash run-suite.sh first GoogleLocal
bash run-python.sh improved/predict.py --dataset GoogleLocal --seed 0 --check
bash run-python.sh improved/predict.py --dataset GoogleLocal --seed 0 --test
```

运行全套基线时默认依次处理种子 0、1、2，最多训练 200 轮，验证 MRR 连续 15 轮未提升则早停。训练成本见[结果表](improved/RESULTS.md)。脚本跳过已有完整结果的目录，遇到不完整目录会写入带 `retry` 后缀的新目录。改进程序按固定路径读入，使用前需核实重试结果并将所需文件放入对应的标准目录。

```bash
bash run-suite.sh baseline GoogleLocal ML-20M YouTube Flickr
```

## 4. 重新训练新增网络与验证选参

使用原始基线可以直接加载 `improved/exp01` 保存的图结构网络与参数。若自行训练了新基线，建议重新训练结构网络并在验证集上重新选择融合权重，避免不同训练结果的分数尺度差异。重复训练的结果可能受 GPU 与编译环境影响。

```bash
bash improved/run_suite.sh improved/exp02
bash run-python.sh improved/predict.py --root improved/exp02 --dataset Flickr --seed 0 --test
```

输出目录必须是新的，以免覆盖原实验。训练、评测、单条预测与指标口径详见 [improved/README.md](improved/README.md)。仅从可信来源加载模型权重。
