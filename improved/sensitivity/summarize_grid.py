"""Audit locks and saved scores, then build the tables and offline explorer (stdlib only)."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
NAMES = ("GoogleLocal", "ML-20M", "YouTube", "Flickr")
SIZES = dict(zip(NAMES, (43546, 129291, 232865, 609679)))
HEADS = {"32": "exp01", "1": "exp02-neg1"}
SEEDS = range(3)
TOLERANCE = 1e-5


def check(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_table(name, rows):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rows_by_dataset(data):
    for name in NAMES:
        yield name, [i for i in data if i["dataset"] == name]
    yield "等权平均", data


def audit():
    manifest = read(ROOT / "locked.json")
    check(len(manifest) == 12, "incomplete validation")
    tests, choices, grid = [], [], []
    data = {n: [] for n in NAMES}
    overlap, replay = [], []
    for name in NAMES:
        fingerprint = set()
        for seed in SEEDS:
            key = f"{name}-seed{seed}"
            path = ROOT / "locks" / (key + ".json")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lock, test = read(path), read(ROOT / "test" / path.name)
            check(digest == manifest[path.name] == test["lock_sha256"], key)
            check(lock["dataset"] == test["dataset"] == name and lock["seed"] == test["seed"] == seed, key)
            check(lock["validation_count"] == 16384 and test["test_count"] == SIZES[name], key)
            fingerprint.add((lock["validation_fingerprint"], test["test_fingerprint"]))
            variants, alphas = lock["variants"], lock["alphas"]
            check(len(variants) == 18 and len(alphas) == 12, key)
            scores = test["mrr"]
            tests.append(dict(dataset=name, seed=seed, test_count=SIZES[name], **scores))
            data[name].append(dict(test=scores, heads=lock["heads"], configs=test["configs"]))
            for k, folder in HEADS.items():
                h = lock["heads"][k]
                z = h["validation_grid"]
                check(len(z) == 18 and all(len(row) == 12 for row in z), key)
                check(max(map(max, z)) == h["validation_mrr"] == z[h["chosen"]][alphas.index(h["alpha"])], key)
                check(variants[h["chosen"]] == [h["decay"], h["mix"]], key)
                check(test["configs"]["new_" + k] == [h["decay"], h["mix"], h["alpha"], int(k)], key)
                check(h["validation_mrr"] + TOLERANCE >= h["old"]["validation_mrr"], key)
                prior = read(ROOT.parent / folder / key / "metrics.json")
                check(prior["test_count"] == test["test_count"] and prior["validation_count"] == 16384, key)
                for i, v in enumerate(prior["variants"]):
                    for j, a in enumerate(prior["alphas"]):
                        overlap.append(abs(prior["validation_grid"][i][j] - z[variants.index(v)][alphas.index(a)]))
                replay.extend([abs(prior["baseline_mrr"] - scores["baseline"]),
                               abs(prior["improved_mrr"] - scores["old_" + k])])
                check(all(lock["heads"]["32"]["validation_grid"][i][0] == row[0]
                          for i, row in enumerate(z)), key)
                old = h["old"]
                change = test["paired_new_vs_old"][k]
                unchanged = SIZES[name] - change["up"] - change["down"]
                check(unchanged >= 0, key)
                choices.append(dict(dataset=name, seed=seed, train_negatives=int(k),
                                    old_decay=old["decay"], old_mix=old["mix"], old_alpha=old["alpha"],
                                    decay=h["decay"], mix=h["mix"], alpha=h["alpha"],
                                    old_validation_mrr=old["validation_mrr"], validation_mrr=h["validation_mrr"],
                                    old_test_mrr=scores["old_" + k], test_mrr=scores["new_" + k],
                                    test_delta=scores["new_" + k] - scores["old_" + k],
                                    rank_up=change["up"], rank_same=unchanged, rank_down=change["down"]))
                for i, (decay, mix) in enumerate(variants):
                    for j, alpha in enumerate(alphas):
                        grid.append(dict(dataset=name, seed=seed, train_negatives=int(k),
                                         decay=decay, mixed_history=mix, alpha=alpha,
                                         validation_mrr=z[i][j], selected=(i == h["chosen"] and alpha == h["alpha"]),
                                         old_grid=(alpha in prior["alphas"] and variants[i] in prior["variants"])))
        check(len(fingerprint) == 1, name + " inconsistent query set")
    check(len(grid) == 5184 and sum(g["selected"] for g in grid) == 24, "grid size")
    check(len(overlap) == sum(g["old_grid"] for g in grid) == 864, "overlap size")
    check(max(overlap + replay) <= TOLERANCE, "baseline drift")
    print("Old grid max absolute error", max(overlap), "test replay", max(replay))
    write_table("validation_grid.csv", grid)
    write_table("choices.csv", choices)
    write_table("test_detail.csv", tests)
    payload = dict(datasets=data, variants=variants, alphas=alphas, sizes=SIZES)
    return payload, choices, tests, grid, max(overlap), max(replay)


def avg(rows, field):
    return mean(t[field] for t in rows)


def summary(tests):
    fields = list(tests[0])[3:]
    result = []
    for dataset, rows in rows_by_dataset(tests):
        m = {f: avg(rows, f) for f in fields}
        for k in HEADS:
            m["delta_" + k] = m["new_" + k] - m["old_" + k]
        result.append(dict(dataset=dataset, **m))
    write_table("test_summary.csv", result)
    return result


def mdtable(header, rows):
    strings = ["| " + " | ".join(header) + " |", "|---" + "|---:" * (len(header)-1) + "|"]
    return "\n".join(strings + ["| " + " | ".join(row) + " |" for row in rows])


def setting(s):
    return " / ".join(f"{x:g}" for x in s)


def sensitivity_grid(grid, parameter):
    # Hold the other dimension and history mode fixed to isolate a single factor.
    if parameter == "decay":
        rows = [g for g in grid if g["train_negatives"] == 32 and g["alpha"] == 0 and not g["mixed_history"]]
    else:
        rows = [g for g in grid if g["train_negatives"] == 32 and g["decay"] == 0 and not g["mixed_history"]]
    points = sorted({g[parameter] for g in rows})
    vals = [[avg([g for g in rows if g[parameter] == v and g["dataset"] == name], "validation_mrr")
             for name in NAMES] for v in points]
    top = list(map(max, zip(*vals)))
    def number(j, x):
        return f"**{x:.5f}**" if x == top[j] else f"{x:.5f}"
    return mdtable(["λ" if parameter == "decay" else "α", *NAMES],
                   [[f"{p:g}"] + [number(j, x) for j, x in enumerate(v)] for p, v in zip(points, vals)])
def report(payload, choices, tests, grid, overlap_error, replay_error):
    totals = summary(tests)
    macro = totals[-1]
    lines = ["# CRAFT 的时间衰减与结构分权重实验",
             f"在相同的官方测试查询上，扩大验证集搜索范围后，32 负例组的四数据集平均 MRR 从 {macro['old_32']:.6f} 变为 **{macro['new_32']:.6f}**（{macro['delta_32']:+.6f}），单负例组从 {macro['old_1']:.6f} 变为 **{macro['new_1']:.6f}**（{macro['delta_1']:+.6f}）。原版 CRAFT 为 {macro['baseline']:.6f}。所有增量均由未四舍五入的分数计算。",
             "## 扩大搜索范围后，完整测试集的表现",
             "每个数据集先取种子 0、1、2 的平均值，再对四个数据集等权平均。旧、新两列使用完全相同的主干和结构网络，差异来自验证集选出的配置。"]
    columns = ["baseline", "old_32", "new_32", "delta_32", "old_1", "new_1", "delta_1"]
    lines.append(mdtable(["数据集", "原版", "旧 32 负例", "新 32 负例", "变化", "旧 1 负例", "新 1 负例", "变化"],
                 [[r["dataset"]] + [f"{r[f]:+.6f}" if "delta" in f else f"{r[f]:.6f}" for f in columns]
                  for r in totals]))
    for k in HEADS:
        subset = [c for c in choices if c["train_negatives"] == int(k)]
        up = sum(c["test_delta"] > 1e-12 for c in subset)
        down = sum(c["test_delta"] < -1e-12 for c in subset)
        lines.append(f"- {k} 负例组的 12 次配对中有 {up} 次提高、{12-up-down} 次持平、{down} 次下降。对应的平均验证 MRR 从 {avg(subset, 'old_validation_mrr'):.6f} 变为 {avg(subset, 'validation_mrr'):.6f}。")
    lines.extend(["### 为什么部分验证增益没有延续到测试集",
        "GoogleLocal 在两组负例设置下的三个种子都提高了。32 负例组中，GoogleLocal 的增量约占四个数据集净增量的 88%，Flickr 的平均变化只有 +0.000018。扩大搜索的收益主要集中在个别数据集。",
        "YouTube 的下降集中在种子 2。两组均保留混合采样和 λ = 0，只将 α 从 4 调为 3。32 负例组的验证 MRR 从 0.761621 提升到 0.763073，测试 MRR 却从 0.700477 降至 0.699173。单负例组同一调整使测试 MRR 下降 0.001830。其他两个种子沿用旧配置。这说明更细的网格会改变候选间的微小分差，验证集上的优势不一定能在测试集复现。这里保留验证集选出的参数，避免按测试表现重新挑选。",
        "## 关闭 GraphHead 后，时间衰减和采样各自的效果",
        "下表为完整测试 MRR。前四个配置事先固定，最后一列使用 α = 0，在验证集上从 18 种时序配置中为每个种子选出一个。仅衰减和两项同时开启均固定 λ = 0.25。混合采样在历史过长时把三分之一的窗口留给较早的历史。",
        mdtable(["数据集", "原版", "只加衰减", "只改采样", "两项同时开启", "按验证集选优"],
                [[r["dataset"]] + [f"{r[f]:.6f}" for f in ("baseline", "decay025", "mix", "both025", "temporal")]
                 for r in totals]),
        f"与原版相比，单独使用 0.25 衰减的平均变化为 {macro['decay025'] - macro['baseline']:+.6f}，单独混合采样为 {macro['mix'] - macro['baseline']:+.6f}，同时固定开启为 {macro['both025'] - macro['baseline']:+.6f}。按验证集选优的平均变化为 {macro['temporal'] - macro['baseline']:+.6f}。各项增益不能直接相加。",
        "观察各个种子的时序选参，GoogleLocal 三次都选择混合采样和 λ = 0.5，ML-20M 三次都选择混合采样和 λ = 0.05 或 0.1，YouTube 三次都选择混合采样且不加额外衰减。固定 λ = 0.25 在四个数据集中只有 GoogleLocal 获益。因此应把衰减强度交给验证集选择，并保留零衰减选项。",
        "## 逐个改变超参数的验证集结果",
        "以下两张表只比较同一批 16,384 条验证查询，取三个种子的平均值。粗体标记每列最高的未舍入均值。这两张表固定了其他条件，和联合选参回答的问题不同。",
        "### 时间衰减 λ",
        "保持原版最近历史采样，关闭结构分支。交叉注意力在 softmax 前减去 λ × ln(1 + 间隔天数)。",
        sensitivity_grid(grid, "decay"),
        "GoogleLocal 在 λ = 0.5 附近表现更好。ML-20M 在 λ = 0.05 的验证均值稍高，增大到 0.25 后反而下降。YouTube 在 λ = 0 时最高。Flickr 的轻度衰减差别很小。强衰减可能使较早的相关行为失去作用，这一解释仍需按历史长度分组验证。",
        "### 结构分权重 α",
        "使用 32 个训练负例的 GraphHead，固定原版采样与 λ = 0。最终分数等于 CRAFT 分数加 α 倍的 GraphHead 分数。α 用于匹配两路原始分数的尺度，不能解释为特征的重要性占比。",
        sensitivity_grid(grid, "alpha"),
        "在这组固定条件下，四个数据集都出现了权重过高后分数回落的现象。ML-20M 的 α = 0.5 和 0.75 很接近，不宜把微小差距当成稳定优势。",
        "## 联合搜索最后选了什么",
        "每行的三项依次对应种子 0、1、2。混合采样一列中，“是”表示混合历史，“否”表示只保留最近历史。"])
    settings = []
    for k in HEADS:
        for name in NAMES:
            subset = [c for c in choices if c["dataset"] == name and c["train_negatives"] == int(k)]
            settings.append([name, k, setting(c["decay"] for c in subset),
                             " / ".join("是" if c["mix"] else "否" for c in subset),
                             setting(c["alpha"] for c in subset),
                             f"{stdev(c['test_mrr'] for c in subset):.6f}"])
    lines += [mdtable(["数据集", "训练负例", "λ", "混合采样", "α", "测试 MRR 样本标准差"], settings),
              "## 评测流程和限制",
              "1. 使用 12 份已训练的 CRAFT 权重和两组共 24 份 GraphHead 权重，不更新参数。两组仅在训练时分别使用 1 或 32 个负例，验证和测试始终为 1 正 100 负。历史信息只含查询时间之前的事件，同刻交互互不可见。",
              "2. 每个数据集使用固定抽样种子 25843，从验证集选 16,384 条查询。9 档 λ、2 种采样、12 档 α 共 216 个组合。4 个数据集、3 个种子和 2 组权重合计 5,184 个验证分数，其中 4,320 个为新增配置评估。",
              f"3. 先将 24 组选择及完整分数表保存并生成 SHA-256 清单，再运行测试。旧网格 864 项的最大绝对误差为 {overlap_error:.3g}，复测旧模型和基线的最大绝对误差为 {replay_error:.3g}。同一数据集各次运行的验证和测试候选指纹分别一致。",
              "4. 官方测试集分别包含 GoogleLocal 43,546、ML-20M 129,291、YouTube 232,865、Flickr 609,679 条查询。按平均名次处理并列分数。全部配置沿用同一套官方测试负例。扩展网格包含旧网格，验证最优分具有天然优势，只有测试分差能说明本次选参的实际效果。测试集已在以往研究中使用，三次种子的微小变化不足以证明统计显著性。",
              "## 复现与原始记录",
              "在已有 CRAFT 项目根目录运行。需要原始数据、runs 目录下的 best.pkl 及指标、improved/exp01 和 improved/exp02-neg1 两组 GraphHead 权重及选参记录。在新的工作副本中依次执行以下命令，保留旧实验目录不变。",
              "```bash\nCUDA_VISIBLE_DEVICES=0 bash run-python.sh improved/sensitivity/validate.py\nCUDA_VISIBLE_DEVICES=0 bash run-python.sh improved/sensitivity/test_locked.py\nenv/bin/python improved/sensitivity/summarize_grid.py\n```",
              "新实验需将三个 Python 脚本和 explorer.template.html 放入一个全新的 improved/sensitivity 目录。已有结果的目录只需运行最后一行即可复核并重建报表。按实际情况指定可用 GPU。",
              "完整验证表见 validation_grid.csv，逐种子旧新参数及排名变化见 choices.csv，测试明细和均值见 test_detail.csv 与 test_summary.csv。locks 和 test 子目录保存原始 JSON。联合计时包含多个共享前向过程，不代表某个模型的独立推理耗时。"]
    (ROOT / "RESULTS.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    payload["totals"] = totals
    html = (ROOT / "explorer.template.html").read_text(encoding="utf-8")
    (ROOT / "explorer.html").write_text(html.replace("__PAYLOAD__",json.dumps(payload,ensure_ascii=False)),
                                         encoding="utf-8")
    print(json.dumps(totals, ensure_ascii=False))


if __name__ == "__main__":
    report(*audit())
