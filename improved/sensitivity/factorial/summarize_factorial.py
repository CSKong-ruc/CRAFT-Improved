"""Read back the paired ablation, audit previous controls, then export all tables."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from itertools import product

ROOT = Path(__file__).resolve().parent
SENSITIVITY = ROOT.parent
PROJECT = SENSITIVITY.parent
NAMES = ("GoogleLocal", "ML-20M", "YouTube", "Flickr")
TAGS = ("base", "A", "B", "C", "AB", "AC", "BC", "ABC")
LABEL = dict(zip(TAGS, ("原版 CRAFT", "混合采样", "时间衰减", "GraphHead",
                         "采样 + 衰减", "采样 + GraphHead", "衰减 + GraphHead", "三项全开")))
PREVIOUS = dict(zip(("base", "A", "B", "AB"), ("baseline", "mix", "decay025", "both025")))
FOLDERS = {"32": "exp01", "1": "exp02-neg1"}
ORDERS = [method + "_" + k for method, k in product(("fixed", "reference"), FOLDERS)]


def require(ok, what):
    if not ok:
        raise ValueError(what)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(name, records):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)


def audit():
    protocol = read(ROOT / "protocol.json")
    require(protocol["primary_alpha"] == 1 and protocol["temporal_variants"] ==
            {"base": [0,False], "A": [0,True], "B": [.25,False], "AB": [.25,True]}, "Design mismatch")
    require(protocol["locks"] == read(SENSITIVITY / "locked.json"), "Lock manifest mismatch")
    for script, old_sha in protocol["code"].items():
        current = next(p / script for p in (ROOT, SENSITIVITY, PROJECT) if (p / script).exists())
        require(sha(current) == old_sha, "Code digest mismatch " + script)
    tests, detail, checks, pairs = [], [], [], []
    for name in NAMES:
        hashes = set()
        for seed in range(3):
            key = f"{name}-seed{seed}"
            filename = key + ".json"
            record = read(ROOT / "runs" / filename)
            previous = read(SENSITIVITY / "test" / filename)
            lockpath = SENSITIVITY / "locks" / filename
            lock = read(lockpath)
            require(record["dataset"] == name and record["seed"] == seed, key)
            require(record["protocol_sha256"] == sha(ROOT / "protocol.json"), key)
            require(sha(lockpath) == protocol["locks"][filename] == previous["lock_sha256"], key)
            require(record["weights"] == lock["weights"], key)
            require(record["count"] == previous["test_count"] and
                    record["test_fingerprint"] == previous["test_fingerprint"], key)
            hashes.add(record["test_fingerprint"])
            tests.append(record)
            for group in ORDERS:
                mode, neg = group.split("_")
                h = lock["heads"][neg]
                prior = read(PROJECT / FOLDERS[neg] / key / "metrics.json")
                alpha = 1. if mode == "fixed" else record["reference_alpha"][neg]
                require(record["reference_alpha"][neg] == prior["residual_alpha"] ==
                        protocol["reference_alpha"][key][neg], key)
                scores = record["mrr"][group]
                require(set(scores) == set(TAGS) and all(0 < v <= 1 for v in scores.values()), key)
                for tag, old in PREVIOUS.items():
                    checks.append(abs(scores[tag] - previous["mrr"][old]))
                if mode == "reference":
                    checks.append(abs(scores["C"] - prior["residual_mrr"]))
                for tag in TAGS:
                    mix, decay, graph = ("A" in tag, .25 if "B" in tag else 0., "C" in tag)
                    weight = alpha if graph else 0.
                    # Read the matching validation cell, never select by test performance.
                    i = lock["variants"].index([decay, mix])
                    j = lock["alphas"].index(weight)
                    val = h["validation_grid"][i][j]
                    if not graph:
                        require(scores[tag] == record["mrr"]["fixed_32"][tag], key)
                    if alpha == 1.:
                        require(scores[tag] == record["mrr"]["fixed_" + neg][tag], key)
                    detail.append(dict(mode=mode, train_negatives=neg, dataset=name, seed=seed,
                        tag=tag, mixed_history=mix, decay=decay, graph_enabled=graph, alpha=weight,
                        test_count=record["count"], test_mrr=scores[tag],
                        test_gain=scores[tag]-scores["base"], validation_mrr=val))
                for contrast, stat in record["paired"][group].items():
                    l, r = contrast.split("-")
                    diff = scores[l] - scores[r]
                    require(abs(diff - stat["rr_delta_sum"]/record["count"]) < 1e-12, key)
                    same = record["count"] - stat["up"] - stat["down"]
                    require(same >= 0, key)
                    pairs.append(dict(mode=mode, train_negatives=neg, dataset=name, seed=seed,
                                      contrast=contrast, delta_mrr=diff, up=stat["up"],
                                      same=same, down=stat["down"]))
        require(len(hashes) == 1, "Different queries across seeds")
    require(max(checks) <= 1e-5 and len(detail) == 384 and len(pairs) == 480, "Consistency")
    write("detail.csv", detail)
    write("paired.csv", pairs)
    return tests, detail, max(checks)


def compute(detail):
    data, rows, differences = {}, [], []
    for key in ORDERS:
        mode, k = key.split("_")
        subset = [r for r in detail if r["mode"] == mode and r["train_negatives"] == k]
        data[key] = {}
        for field in ("test_mrr", "validation_mrr"):
            result = {}
            for tag in TAGS:
                block = [r for r in subset if r["tag"] == tag]
                values = {name: [r[field] for r in block if r["dataset"] == name] for name in NAMES}
                require(all(len(v) == 3 for v in values.values()), tag)
                ds = {name: mean(values[name]) for name in NAMES}
                macro = mean(ds.values())
                result[tag] = dict(datasets=ds, avg=macro, seeds=values)
                original = result["base"]["avg"]
                rows.append(dict(mode=mode, train_negatives=k, split=field[:-4], tag=tag,
                                 change=LABEL[tag], **ds, macro_mrr=macro,
                                 delta_vs_base=macro-original, relative_percent=(macro/original-1)*100))
            data[key][field] = result
            for letter in "ABC":
                # Marginal effects differ depending on the two other switches.
                for tag in TAGS:
                    if letter in tag:
                        continue
                    added = "".join(sorted(letter + ("" if tag == "base" else tag)))
                    delta = {name:result[added]["datasets"][name]-result[tag]["datasets"][name] for name in NAMES}
                    differences.append(dict(mode=mode,train_negatives=k,split=field[:-4],
                        module=letter, contrast=added+"-"+tag, **delta,macro_delta=mean(delta.values())))
    write("summary.csv", rows)
    write("marginal.csv", differences)
    return data


def table(headers, rows):
    top = "| " + " | ".join(headers) + " |\n|---" + "|---:" * (len(headers)-1) + "|"
    return "\n".join([top] + ["| " + " | ".join(row) + " |" for row in rows])


def scores_table(data):
    baseline = data["base"]["avg"]
    return table(["在 CRAFT 上开启的模块", *NAMES, "平均 MRR", "相对原版 ΔMRR"],
                 [[LABEL[t]] + [f"{data[t]['datasets'][n]:.6f}" for n in NAMES]
                    + [f"{data[t]['avg']:.6f}", f"{data[t]['avg']-baseline:+.6f}"] for t in TAGS])
def report(records, data, error):
    primary = data["fixed_32"]["test_mrr"]
    m = {k:v["avg"] for k,v in primary.items()}
    only = m["C"]-m["base"]
    joined = m["ABC"]-m["base"]
    complement = m["ABC"]-m["C"]
    singles = sum(m[t]-m["base"] for t in "ABC")
    lines = [
        "# CRAFT 三项改进的完整消融实验",
        f"三个模块同时开启时，四个数据集的平均测试 MRR 从 {m['base']:.6f} 变为 **{m['ABC']:.6f}**（{joined:+.6f}）。其中，只在 CRAFT 上加入 GraphHead 就能带来 {only:+.6f} 的变化。在此基础上同时加入混合采样和时间衰减，平均 MRR 再变化 {complement:+.6f}。",
        "## 1. 每个模块单独使用和组合使用的结果",
        "这是固定参数下的完整测试集对照。A 表示混合历史采样，B 表示注意力时间衰减（开启时 λ = 0.25），C 表示在 CRAFT 分数上加 GraphHead 结构分（开启时 α = 1）。所有行均保留同一份 CRAFT 主干。主表中的 GraphHead 使用 1 正 32 负训练。",
        scores_table(primary),
        "每个数据集先对种子 0、1、2 求平均，四个数据集再等权平均。最后一列是相对原版的 MRR 绝对变化，根据未舍入值计算。各模块开关以外的输入、权重和评价方法相同。",
        "## 2. 单独加上一个模块和从完整模型去掉它，结论相同吗？",
        "下表分别计算“原版加上该模块”减去原版，以及“全部开启”减去关闭该模块的版本。第二个增量为正，表示移除该模块会降低完整模型的分数。",
        table(["模块", "单独加入时 ΔMRR", "其余两项已开启时 ΔMRR", "关闭该项后的 MRR"],
              [[LABEL[t], f"{m[t]-m['base']:+.6f}", f"{m['ABC']-m[other]:+.6f}", f"{m[other]:.6f}"]
               for t,other in (("A","BC"),("B","AC"),("C","AB"))]),
        f"三项单独增量相加为 {singles:+.6f}，实际同时开启的增量为 {joined:+.6f}，相差 {joined - singles:+.6f}。混合采样会改变保留哪些记录，衰减又会改变这些记录的注意力。加上结构分后，候选之间的分差也随之改变。因而单独增量不能直接相加，也不能当成各模块的贡献百分比。",
        "### 已经加入 GraphHead 后，再加两项时序改动的效果",
        table(["数据集","CRAFT + GraphHead","三项全开","二者差值"],
              [[name,f"{primary['C']['datasets'][name]:.6f}",f"{primary['ABC']['datasets'][name]:.6f}",
                f"{primary['ABC']['datasets'][name]-primary['C']['datasets'][name]:+.6f}"] for name in NAMES]),
        "固定 α = 1 时，在 GraphHead 上加两项时序改动，12 次配对的 MRR 都有提升。变化最大的是 GoogleLocal。单独查看时间衰减时，GoogleLocal 的 MRR 上升约 0.00823，其余三个数据集却都下降，因此只看总体均值会忽略不同类型数据的差异。在 ML-20M 和 YouTube 上，混合采样加结构分的分数高于三项全开。",
        "## 3. 把 GraphHead 改为 1 正 1 负训练",
        "只替换结构网络权重，依然固定 λ = 0.25、α = 1。关闭 GraphHead 后，四个时序配置的分数与主表完全一致。",
        scores_table(data["fixed_1"]["test_mrr"]),
        "## 4. 为什么与先前报告的分数不同？",
        "先前的“原版加结构分”使用旧验证网格中原版时序那一行选出的 α，每个数据集和种子可以不同。下表复用这个 α，并在四种时序配置之间保持它不变。时间衰减打开时仍固定 λ = 0.25。两列分别对应两次训练，均为完整测试 MRR。",
        table(["开启的模块","32 负例组","相对原版 ΔMRR","1 负例组","相对原版 ΔMRR"],[
              [LABEL[t]] + [v for k in ("32","1") for v in (
                  f"{data['reference_'+k]['test_mrr'][t]['avg']:.6f}",
                  f"{data['reference_'+k]['test_mrr'][t]['avg']-m['base']:+.6f}")] for t in TAGS]),
        "32 负例组沿用历史结构权重时，混合采样加 GraphHead 的测试均值为 0.642484，三项全开为 0.642216。此时再加固定的 0.25 衰减会使 MRR 低 0.000268。与主表对照可见，衰减的边际收益随结构权重变化。应在验证集上联合选择这两项参数，不能根据该测试表反向挑选最终设置。",
        "历史参考权重按种子 0、1、2 排列。",
        table(["数据集","32 负例组 α","1 负例组 α"],
              [[name] + [" / ".join(f"{r['reference_alpha'][k]:g}" for r in records if r["dataset"]==name)
                         for k in ("32","1")] for name in NAMES]),
        "上次扩展搜索得到的 0.644611 是 32 负例组对每个数据集和种子分别在验证集选出 λ、采样方式、α 后的测试均值。该流程允许关闭某一项。比如 YouTube 选择了 λ = 0。因此该分数用于报告选优后性能，不能视作统一开启三个模块的结果。",
        "## 5. 评测与复核",
        f"沿用原始数据划分、同一批候选和官方的 1 正 100 负测试任务。每条查询只读严格早于查询时刻的历史。所有模型权重冻结，没有重新训练。每个配置共评测 {sum(r['count'] for r in records):,} 个查询与种子配对，其中跨种子重复使用相同的 {sum(r['count'] for r in records if r['seed']==0):,} 条查询。",
        f"测试前记录固定参数、历史参考权重和源文件摘要。逐项核对主干与两组结构权重的 SHA-256、查询和候选指纹、四种无结构分设置以及历史原版加结构分的结果。重合测试分数相对原记录的最大绝对误差为 {error:.3g}。所有消融使用之前已评测的官方测试集，结果属于补充分析。种子数只有 3，微小差异不足以说明统计显著性。",
        "## 6. 如何读取和复现",
        "summary.csv 按数据集列出全部组合的验证与测试均值，detail.csv 记录逐种子分数，marginal.csv 对照三项改动在不同条件下的增量，paired.csv 记录逐查询排名上升、持平及下降的数量。fixed 表示 α = 1，reference 表示旧验证集选择的 α。数值差异的方向为左侧配置减去右侧配置。",
        "从项目根目录运行。需要沿用 improved/sensitivity 中的选参清单和原测评记录、两组 GraphHead 目录及官方数据和 CRAFT 权重。在全新副本中保留脚本和模板，使用空的 factorial 输出目录。运行结果目录含协议及 12 份逐次记录，脚本不会覆盖已完成的运行。",
        "```bash\nCUDA_VISIBLE_DEVICES=0 bash run-python.sh improved/sensitivity/factorial/run_factorial.py\nenv/bin/python improved/sensitivity/factorial/summarize_factorial.py\n```",
    ]
    (ROOT / "RESULTS.md").write_text("\n\n".join(lines)+"\n", encoding="utf-8")
    template = (ROOT / "matrix.template.html").read_text(encoding="utf-8")
    output = template.replace("__DATA__",json.dumps(data, ensure_ascii=False))
    (ROOT / "matrix.html").write_text(output, encoding="utf-8")
    print("max replay error", error)
    for group in ORDERS:
        print(group, {t:round(data[group]["test_mrr"][t]["avg"],8) for t in TAGS})


if __name__ == "__main__":
    runs, detail, err = audit()
    report(runs, compute(detail), err)
