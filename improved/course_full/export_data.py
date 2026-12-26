"""Create the wide ablation table and one typed JSON document. Check paired contrasts."""
import csv
import json
from collections import Counter
from math import isclose
from statistics import mean, stdev
from protocol import ROOT, ALPHAS, DECAYS, DATASETS, SEEDS, GROUPS, KEYS, read, require, sha
from summarize import csvout

TABLES = ("test_runs", "test_summary", "effects_runs", "effects_summary", "controls_comparison",
          "validation", "validation_stats", "alpha_curve", "lambda_curve",
          "validation_cost", "validation_interactions")


def typed(s):
    try:
        return int(s) if s.lstrip("-").isdigit() else float(s)
    except ValueError:
        return s


def read_csv(stem):
    with (ROOT/(stem+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return [{k:typed(v) for k,v in row.items()} for row in csv.DictReader(f)]


def check_close(left,right):
    require(isclose(left,right,rel_tol=0,abs_tol=1e-13),f"{left} != {right}")


def ablation(tables):
    runs=tables["test_runs"]
    by_run={(r["dataset"],r["seed"],r["group"]):r for r in runs}
    require(len(by_run)==len(runs)==132, "Missing or duplicate test runs")
    summary={(r["dataset"],r["group"]):r for r in tables["test_summary"]}
    groups=[*GROUPS,"Joint36","Joint216","Joint176"]
    wide=[]
    for group in groups:
        row={"Group":group}
        if group in GROUPS:
            a,d,m=GROUPS[group]
            row.update(A_GraphHead=int(a>0),B_MixedSampling=int(m),C_TimeDecay=int(d>0),alpha=a,decay=d)
        for label in [*DATASETS,"平均"]:
            band=DATASETS if label=="平均" else [label]
            stats=summary[label,group]
            for field in ("test_mrr","delta_mrr","inference_s","inherited_train_s","peak_mib"):
                by_seed=[mean(by_run[n,s,group][field] for n in band) for s in SEEDS]
                check_close(mean(by_seed), stats[field+"_mean"])
                check_close(stdev(by_seed), stats[field+"_sd"])
            label="Macro" if label=="平均" else label
            for suffix in ("mean","sd"):
                row[f"{label}_MRR_{suffix}"]=stats["test_mrr_"+suffix]
                row[f"{label}_delta_{suffix}"]=stats["delta_mrr_"+suffix]
        if group in GROUPS:
            wide.append(row)
    return wide


def check_validation(tables):
    # Build the 2x2x2 contrast directly by coordinates, independently of group labels.
    values={(r["dataset"],r["seed"],r["alpha"],r["decay"],r["mix"]):r["validation_mrr"]
            for r in tables["validation"]}
    require(len(values)==len(tables["validation"])==2112,"Validation coverage")
    checks={(x["dataset"],x["alpha"],x["decay"]):x for x in tables["validation_interactions"]}
    for a in ALPHAS[1:]:
        for d in DECAYS[1:]:
            for name in DATASETS:
                triple=[]
                excess=[]
                for s in SEEDS:
                    def v(i,j,k):
                        return values[name,s,a*i,d*k,j]
                    triple.append((v(1,1,1)-v(1,1,0)-v(1,0,1)+v(1,0,0))-
                                  (v(0,1,1)-v(0,1,0)-v(0,0,1)+v(0,0,0)))
                    excess.append(v(1,1,1)-v(1,0,0)-v(0,1,0)-v(0,0,1)+2*v(0,0,0))
                for k,series in [("interaction_ABC",triple),("extra_vs_additive",excess)]:
                    check_close(mean(series),checks[name,a,d][k+"_mean"])
                    check_close(stdev(series),checks[name,a,d][k+"_sd"])
    for n in DATASETS:
        for folder,field in [("measurements","query_fingerprint"),("validation","validation_fingerprint")]:
            ids={read(ROOT/folder/f"{n}-seed{s}.json")[field] for s in SEEDS}
            require(len(ids)==1, n+" candidate mismatch across seeds")


def main():
    tables={stem:read_csv(stem) for stem in TABLES}
    tables["ablation"]=ablation(tables)
    check_validation(tables)
    csvout("ablation",tables["ablation"])
    protocol=dict(test_counts=DATASETS,seeds=SEEDS,validation_queries_per_dataset=16384,
                  validation_negative_seed=24601,validation_row_seed=25843,test_positives=1,
                  official_test_negatives=100,graphhead_training_negatives=32,
                  groups={k:dict(alpha=a,decay=d,mix=m) for k,(a,d,m) in GROUPS.items()},
                  validation_source_counts=Counter(r["source"] for r in tables["validation"]),
                  locked_sha256=sha(ROOT/"locked.json"),lock=read(ROOT/"locked.json"),
                  sd_ddof=1,macro="equal weight per dataset, then mean and sample SD across paired seeds",
                  removal="MRR(reduced) - MRR(ABC)",inference="sum of shared timed stages in seconds",
                  peak="sampled MiB during relevant stages in the shared process")
    doc=dict(protocol=protocol,**tables)
    (ROOT/"experiment.json").write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2)+"\n",
                                        encoding="utf-8",newline="\n")
    print("Verified all test groups, 280 interaction sets and shared fingerprints.")
    print({name:len(table) for name,table in tables.items()})


if __name__=="__main__":
    main()
