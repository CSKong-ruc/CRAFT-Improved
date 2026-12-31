"""Aggregate only new run directories. Use per-seed paired contrasts throughout."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

if __package__:
    from .fresh_grid import HEADS, TEMPORAL, locked_plan, score_key
    from .fresh_plot import draw
else:
    from fresh_grid import HEADS, TEMPORAL, locked_plan, score_key
    from fresh_plot import draw

FIXED = ("Baseline", "A", "B", "C", "AB", "AC", "BC", "ABC")
COST = ("read_s", "features_s", "head_s", "last_s", "sequence_s", "rank_s", "inference_s")
EPOCH = ("train_loss", "val_loss", "val_mrr")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def contrasts(s):
    """Input is one seed on one dataset. Signs correspond to names in the CSV."""
    base = s["Baseline"]
    out = {k+"_minus_base": s[k]-base for k in FIXED[1:]}
    for a, bc in zip("ABC", ("BC", "AC", "AB")):
        out["remove_"+a] = s[bc]-s["ABC"]
        out["interaction_"+bc] = s[bc]-s[bc[0]]-s[bc[1]]+base
    out["extra_vs_additive"] = s["ABC"]-base-sum(s[k]-base for k in "ABC")
    out["interaction_ABC"] = out["extra_vs_additive"]-sum(out["interaction_"+k] for k in ("AB","AC","BC"))
    out["ABC_minus_A"] = s["ABC"]-s["A"]
    out["BC_given_A"] = s["ABC"]-s["AB"]-s["AC"]+s["A"]
    return out


def stats(rows, dimensions, bands):
    """For each band, average matching seeds first and then estimate sample SD."""
    groups = defaultdict(dict)
    for r in rows:
        group = tuple(r[k] for k in dimensions)
        pair = (r["dataset"], r["seed"])
        if pair in groups[group]:
            raise ValueError(f"Duplicate observation {group}, {pair}")
        groups[group][pair] = r
    metrics = [k for k in rows[0] if k not in ("dataset", "seed", *dimensions)]
    seeds = sorted({r["seed"] for r in rows})
    result = []
    for group, observations in groups.items():
        for label, names in bands.items():
            out = dict(dataset=label, seed_count=len(seeds), **dict(zip(dimensions,group)))
            for field in metrics:
                # Leave genuinely missing quantities (e.g. unavailable NVML) blank.
                values = [[observations[n,s][field] for n in names] for s in seeds]
                complete = all(v is not None for xs in values for v in xs)
                paired = [mean(xs) for xs in values] if complete else []
                out[field+"_mean"] = mean(paired) if paired else None
                out[field+"_sd"] = stdev(paired) if len(paired)>1 else None
            result.append(out)
    return result


def collect(folder, tables, smoke, seen):
    val = read(folder/"validation.json")
    test = read(folder/"test.json")
    key = dict(dataset=val["dataset"], seed=val["seed"])
    for split, record in (("validation",val), ("test",test)):
        if record["smoke"] != smoke or any(record[k]!=v for k,v in key.items()):
            raise ValueError(f"Invalid {split} record in {folder}")
        fp = record["fingerprint"]
        if seen.setdefault((key["dataset"],split), fp) != fp:
            raise ValueError(f"Candidate mismatch in {folder}, {split}")
        tables["stages"].append(dict(**key, split=split, count=record["count"], fingerprint=fp,
                                     seconds=record["seconds"], peak_mib=record["peak_mib"]))

    # Only the validation grid supplies the test plan, including any tied winners.
    plan = locked_plan(val["cells"])
    runs = test["results"] + [test["temporal_only"]]
    actual = {(r["negatives"],r["method"]):r for r in runs}
    if len(actual)!=len(plan) or len(runs)!=len(plan):
        raise ValueError(f"Incomplete test results in {folder}")
    for entry in plan:
        row = actual[entry["negatives"], entry["method"]]
        if any(row[k] != v for k,v in entry.items()) or not 0 < row["mrr"] <= 1:
            raise ValueError(f"Invalid test result in {folder}, {entry}")

    scores = {}
    for c in val["cells"]:
        tables["validation"].append(dict(**key, **c))
        scores[score_key(c["negatives"], c["alpha"], c["decay"], c["mix"])] = c["mrr"]
        if c["selected"]:
            winner = actual[c["negatives"], c["grid"]]
            tables["winners"].append(dict(**key, **c, test_mrr=winner["mrr"]))
    for c in val["cells"]:
        if c["grid"] != "Joint176" or c["negatives"] != 32 or c["mix"] or not c["alpha"] or not c["decay"]:
            continue
        a, d = c["alpha"], c["decay"]
        values = {}
        for label in FIXED:
            # The name "Baseline" starts with B but uses no mixed sampling.
            enabled = "" if label == "Baseline" else label
            point = score_key(32, a if "A" in enabled else 0, d if "C" in enabled else 0, "B" in enabled)
            values[label] = scores[point]
        tables["interactions"].append(dict(**key, alpha=a, decay=d, **contrasts(values)))

    base = read(folder/"backbone"/"metrics.json")
    train_log = folder/"backbone"/"epochs.jsonl"
    if train_log.exists():
        for line in train_log.read_text(encoding="utf-8").splitlines():
            tables["backbone_epochs"].append(dict(**key, **json.loads(line)))
    heads = {n:read(folder/f"head{n}"/"head.json") for n in HEADS}
    for n, head in heads.items():
        curves = head.get("curves", [])
        if curves and head["validation_fingerprint"] != val["fingerprint"]:
            raise ValueError(f"Curve validation rows differ in {folder}")
        for i,loss in enumerate(head["loss"],1):
            row = curves[i-1] if curves else {}
            tables["epochs"].append(dict(**key, negatives=n, epoch=i, train_loss=loss,
                                         val_loss=row.get("val_loss"), val_mrr=row.get("val_mrr")))
        tables["training"].append(dict(**key, negatives=n, best_epoch=base["best_epoch"],
            backbone_train_s=base["train_seconds"], backbone_peak_mib=base.get("peak_gpu_memory_mib"),
            feature_s=head["feature_seconds"], head_train_s=head["head_seconds"],
            head_peak_mib=head.get("peak_gpu_memory_mib"), curve_s=head.get("curve_seconds")))

    def mrr(n, label):
        return actual[0 if label in TEMPORAL else n, label]["mrr"]

    for r in runs:
        n, method = r["negatives"], r["method"]
        only = method=="GraphHead"
        head = heads[n] if r["alpha"] else None
        train = 0 if only else base["train_seconds"]
        if head:
            train += head["feature_seconds"]+head["head_seconds"]
        v = None if only else scores[score_key(n, r["alpha"], r["decay"], r["mix"])]
        tables["test_runs"].append(dict(**key, method=method, negatives=n, alpha=r["alpha"],
            decay=r["decay"], mix=r["mix"], validation_mrr=v, count=test["count"],
            mrr=r["mrr"], delta=r["mrr"]-mrr(0,"Baseline"), model_train_s=train,
            **{k:r[k] for k in COST}, process_peak_mib=test["peak_mib"]))
    for n in HEADS:
        fixed = {label:mrr(n,label) for label in FIXED}
        tables["effects"].append(dict(**key, negatives=n, **contrasts(fixed)))
        tables["controls"].append(dict(**key, negatives=n,
            **{"Joint176_minus_"+k:mrr(n,"Joint176")-mrr(n,k) for k in ("Joint36","Joint216","ABC")}))
    for label in ("GraphHead","Joint36","Joint216","Joint176","A","AB","AC","ABC",
                  "SelectedA","SelectedAB","SelectedAC","SelectedABC"):
        one, many = mrr(1,label), mrr(32,label)
        tables["negatives"].append(dict(**key, method=label, mrr_1=one, mrr_32=many, delta_32_vs_1=many-one))

    if sorted(row["index"] for row in test["features"]) != list(range(1,19)):
        raise ValueError(f"Incomplete feature interventions in {folder}")
    for f in test["features"]:
        if not 0 <= f["changed"] <= test["count"] or not 0 < f["mrr"] <= 1:
            raise ValueError(f"Invalid feature intervention in {folder}")
        delta = mrr(32,"GraphHead")-f["mrr"]
        tables["features"].append(dict(**key, **f, changed_rate=f["changed"]/test["count"],
                                       delta=delta, positive=int(delta>0)))


def markdown(tables, datasets, seeds, smoke, has_curves):
    def number(row, field):
        x, sd = row[field+"_mean"], row[field+"_sd"]
        return f"{x:.6f}" + (f" ± {sd:.6f}" if sd is not None else "")

    names = [*datasets, "Macro"]
    test = {(r["dataset"], r["negatives"], r["method"]): r for r in tables["test_summary"]}
    heading = "流程自检 · 仅核对代码可执行性，分数不可用于正式比较" if smoke else "CRAFT 时序图交互预测 · 独立复现"
    counts = [f"{r['dataset']} {r['count']:,} 条" for r in tables["stages"]
              if r["split"] == "test" and r["seed"] == seeds[0]]
    body = [f"# {heading}", "", "各测试集的查询数为 " + "、".join(counts) + "。", "",
            "种子 " + "、".join(map(str,seeds)) + "。每条评测查询含 1 正例与 100 负例。"
            "按种子计算均值与样本标准差，单种子省略标准差。Macro 先在同一种子内对所列数据集等权平均。",
            "", "## 测试 MRR", "",
            "| 方法 | " + " | ".join(names) + " |", "|---|"+"---:|"*len(names)]
    for method in ("Baseline", "GraphHead", *FIXED[1:], "Joint36", "Joint216", "Joint176", "Temporal216"):
        n = 0 if method in TEMPORAL or method=="Temporal216" else 32
        cells = [number(test[name,n,method], "mrr") for name in names]
        body.append(f"| {method} | "+" | ".join(cells)+" |")
    body += ["", "[八组固定消融](ablation.csv) 中，A 表示在 CRAFT 上加结构分，B 表示混合采样，C 表示时间衰减。固定组启用 A 时 α=1，启用 C 时 λ=0.25。"
             "GraphHead 行只用结构分。以上结构分支均采用 32 个训练负例。Joint 按种子独立验证选参，Temporal216 仅在 α=0 时选参。",
             "", "## 模块效应", "", "| 数据集 | 加 A | 加 B | 加 C | 去 A | 去 B | 去 C | 三阶交互 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in tables["effects_summary"]:
        if r["negatives"]==32 and r["dataset"] in names:
            cols = ("A_minus_base","B_minus_base","C_minus_base","remove_A","remove_B","remove_C","interaction_ABC")
            body.append("| "+r["dataset"]+" | "+" | ".join(f"{r[k+'_mean']:+.6f}" for k in cols)+" |")
    body += ["", "加模块与 Baseline 比，去模块与 ABC 比。正值表示变动后分数更高。三阶交互为 ABC − AB − AC − BC + A + B + C − Baseline。",
             "", "## 验证集选参", "",
             "各图使用 Joint176 与 32 负例版结构分。α 曲线固定 λ=0，λ 曲线固定 α=0，均关闭混合采样。"
             "热图反映均值，测试参数只取各自验证集的锁定值，详见 [winners.csv](winners.csv)。", ""]
    figures = ["alpha","lambda","heatmap_recent","heatmap_mix"]
    if has_curves:
        figures.append("GraphHead")
    body.extend(f"![{stem}]({stem}.svg)\n" for stem in figures)
    body += ["## 数据说明", "",
             "- [逐次测试](test_runs.csv) 和 [测试汇总](test_summary.csv) 列出各方法的测试 MRR、相对基线增量和开销。"
             "验证、测试阶段总耗时与候选指纹见 [stages.csv](stages.csv)。",
             "- [交互差分](interactions_summary.csv) 在 70 对非零 α、λ 上对比开关不同模块的验证 MRR。"
             "[固定消融](effects_summary.csv) 与 [三套选优的差值](controls_summary.csv) 使用测试 MRR。",
             "- [逐维干预](features_summary.csv) 中 delta 为原分减去干预后分数，changed_rate 是改变查询占比。"
             "第 9、10 维置零，其他列在行内置换。未变化的列无法判断作用。",
             "- [负例对照](negatives_summary.csv) 中差分为 32 负例减 1 负例。Selected 开头的组在 36 格中固定近期采样和 λ=0 选 α，再复用于四种时序配置。",
             "- [训练成本](training.csv) 以相应权重的日志为准。model_train_s 累计所需分支的训练与结构特征准备时间，"
             "不含验证。复用权重时保留原训练记录。逐轮训练见 [epochs.csv](epochs.csv)，有逐轮验证记录时才绘制验证曲线。",
             "- 耗时以秒计。inference_s 为该方法所需共享阶段的耗时之和，跨行相加会重复计时。"
             "process_peak_mib 为共享测试进程采样峰值（MiB），不代表单模型独占显存。"]
    return "\n".join(body)+"\n"


def build(run_dirs: list[Path], output: Path, smoke: bool):
    """Build fresh, deterministic CSV files, report and SVGs for complete dataset × seed blocks."""
    tables = defaultdict(list)
    fingerprints = {}
    for folder in run_dirs:
        collect(folder, tables, smoke, fingerprints)
    pairs = {(r["dataset"],r["seed"]) for r in tables["stages"]}
    datasets = list(dict.fromkeys(r["dataset"] for r in tables["stages"]))
    seeds = sorted({s for _,s in pairs})
    if not pairs or len(pairs)!=len(run_dirs) or len(pairs)!=len(datasets)*len(seeds):
        raise ValueError("Expected one run per dataset and seed")
    bands = {n:[n] for n in datasets}
    for group, subset in (("Bipartite", ("GoogleLocal","ML-20M")), ("Social", ("YouTube","Flickr"))):
        if set(subset).issubset(datasets):
            bands[group] = subset
    bands["Macro"] = datasets

    # Pair each comparison before aggregation, keeping negative effects and true zeros.
    for name, fields in {
        "training": ("negatives",), "features": ("index","name"), "effects": ("negatives",),
        "controls": ("negatives",), "interactions": ("alpha","decay"), "negatives": ("method",),
        "epochs": ("negatives","epoch"),
    }.items():
        tables[name+"_summary"] = stats(tables[name], fields, bands)
    test_rows = [{k:v for k,v in r.items() if k not in ("alpha","decay","mix","count")}
                 for r in tables["test_runs"]]
    tables["test_summary"] = stats(test_rows, ("method","negatives"), bands)
    tables["ablation"] = [r for r in tables["test_summary"]
                          if r["method"] in FIXED and r["negatives"] in (0, 32)]
    tables["validation_stats"] = stats(tables["validation"],
        ("grid","negatives","alpha","decay","mix"), {n:[n] for n in datasets})
    selected = [r for r in tables["validation_stats"] if r["grid"]=="Joint176" and r["negatives"]==32]
    tables["alpha_curve"] = [r for r in selected if not r["mix"] and not r["decay"]]
    tables["lambda_curve"] = [r for r in selected if not r["mix"] and not r["alpha"]]
    for name,rows in tables.items():
        with (output/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["smoke",*rows[0]])
            writer.writeheader()
            writer.writerows({"smoke":smoke, **r} for r in rows)

    grid = {(r["dataset"],r["alpha"],r["decay"],r["mix"]):(r["mrr_mean"],r["mrr_sd"]) for r in selected}
    epochs = {(r["dataset"],r["epoch"]): {f:(r[f+"_mean"],r[f+"_sd"]) for f in EPOCH}
              for r in tables["epochs_summary"] if r["dataset"] in datasets and r["negatives"]==32}
    draw(output, datasets, grid, epochs, smoke)
    (output/"REPORT.md").write_text(markdown(tables, datasets, seeds, smoke, bool(epochs)), encoding="utf-8")
