"""Offline audit, remapped ablative contrasts, sensitivity curves and aggregate costs."""
import csv
import json
from statistics import mean, stdev
from collections import Counter
from protocol import (ROOT, IMP, KEYS, SEEDS, DATASETS, ALPHAS, DECAYS, SETTINGS,
                      OLD, FCT, GROUPS, LEGACY, sha, read, require, old_grid, old_test, choice)

ALL = list(GROUPS) + ["Joint36","Joint216","Joint176"]
TYPES={"二部图":("GoogleLocal","ML-20M"),"非二部图":("YouTube","Flickr")}
BANDS={**{name:[name] for name in DATASETS},**TYPES,"平均":list(DATASETS)}


def csvout(name,rows):
    with (ROOT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def numberstats(values):
    return [mean(values),stdev(values)]


def compare_stats(rows,columns,dimensions):
    """Three paired seed values for each dataset. Macro SD is across three seed-wise macros."""
    out=[]
    for group,items in dimensions.items():
        for label,ds in BANDS.items():
            if len(ds)==2 and group.startswith("Joint"):
                continue
            row={"dataset":label,"group":group,**items}
            for name in columns:
                means=[]
                for seed in SEEDS:
                    values=[r[name] for r in rows if r["dataset"] in ds and r["seed"]==seed and r["group"]==group]
                    require(len(values)==len(ds),"Incomplete " + group)
                    means.append(mean(values))
                row[name+"_mean"],row[name+"_sd"]=numberstats(means)
            out.append(row)
    return out


def merge_validation():
    locked=read(ROOT/"locked.json")
    require(locked["alphas"]==list(ALPHAS) and locked["decays"]==list(DECAYS),"Unexpected grid")
    require(sha(ROOT/"fill_grid.py")==locked["script_sha"] and sha(ROOT/"protocol.py")==locked["protocol_sha"],"Code mismatch")
    rows,stats,profiles=[],[],[]
    grids={}
    for key in KEYS:
        old,values=old_grid(key)
        p=ROOT/"validation"/(key+".json")
        fresh=read(p)
        approved=locked["winners"][key]
        require(sha(p)==approved["record_sha"] and fresh["prior_sha"]==sha(OLD/"locks"/p.name),key)
        require(fresh["validation_fingerprint"]==old["validation_fingerprint"] and
                fresh["count"]==old["validation_count"] and fresh["seed"]==old["seed"] and
                fresh["dataset"]==old["dataset"], key)
        existing=set(values)
        for a,d,m,y in fresh["added"]:
            require((a,d,m) not in values and (a==.0625 or d==.01),key)
            values[a,d,m]=y
        require(len(values)==176 and len(fresh["added"])==36,key)
        best=choice(values)
        require(all(approved[k]==v for k,v in best.items()),key+" unlocked winner")
        grids[key]=values
        for a,d,m in SETTINGS:
            rows.append(dict(dataset=old["dataset"],seed=old["seed"],alpha=a,decay=d,mix=int(m),
                 validation_mrr=values[a,d,m],source="prior_locks" if (a,d,m) in existing else "supplement",
                 selected=int([a,d,m]==best["config"]),count=fresh["count"]))
        profiles.append(dict(dataset=old["dataset"],seed=old["seed"],count=fresh["count"],
             added_seconds=fresh["supplemental_seconds"],peak_mib=fresh["supplemental_peak_mib"]))
    for dataset in DATASETS:
        for a,d,m in SETTINGS:
            vals=[grids[f"{dataset}-seed{s}"][a,d,m] for s in SEEDS]
            stats.append(dict(dataset=dataset,alpha=a,decay=d,mix=int(m),validation_mrr_mean=mean(vals),
                         validation_mrr_sd=stdev(vals),seed0=vals[0],seed1=vals[1],seed2=vals[2]))
    require(Counter(r["source"] for r in rows)=={"prior_locks":1680,"supplement":432},"Grid sources")
    csvout("validation",rows)
    csvout("validation_stats",stats)
    csvout("alpha_curve",[r for r in stats if r["mix"]==0 and r["decay"]==0])
    csvout("lambda_curve",[r for r in stats if r["mix"]==0 and r["alpha"]==0])
    csvout("validation_cost",profiles)
    return grids,stats

def get_effects(v):
    """Differences of MRR, including conditional effects and the pure triple difference."""
    f=v.__getitem__
    out={x+"-base":f(x)-f("Baseline") for x in list(GROUPS)[1:]}
    for a,bc in (("A","BC"),("B","AC"),("C","AB")):
        out["remove_"+a]=f(bc)-f("ABC")
    for ab in ("AB","AC","BC"):
        out["interaction_"+ab]=f(ab)-f(ab[0])-f(ab[1])+f("Baseline")
    out["extra_vs_additive"]=out["ABC-base"]-sum(out[x+"-base"] for x in "ABC")
    out["interaction_ABC"]=out["extra_vs_additive"]-sum(out["interaction_"+x] for x in ("AB","AC","BC"))
    out["ABC-A"]=f("ABC")-f("A")
    out["BC_given_A"]=f("ABC")-f("AB")-f("AC")+f("A")
    return out


def grid_interactions(grids):
    stats=[]
    for a in ALPHAS[1:]:
        for d in DECAYS[1:]:
            effects={}
            for key,grid in grids.items():
                # Baseline starts with B. Read the experimental switches directly.
                v={tag:grid[a if use_a else 0., d if use_c else 0., mix]
                   for tag,(use_a,use_c,mix) in GROUPS.items()}
                require(v["Baseline"] == grid[0.,0.,False], "Unexpected baseline sampling mode")
                if a==1 and d==0.25:
                    require(v=={k:grid[c] for k,c in GROUPS.items()}, "Fixed-grid mismatch")
                effects[key]=get_effects(v)
            for n,subset in BANDS.items():
                rec=dict(dataset=n,alpha=a,decay=d)
                for m in ("interaction_AB","interaction_AC","interaction_BC","interaction_ABC","extra_vs_additive","BC_given_A"):
                    series=[mean(effects[f"{name}-seed{s}"][m] for name in subset) for s in SEEDS]
                    rec[m+"_mean"],rec[m+"_sd"]=numberstats(series)
                stats.append(rec)
    csvout("validation_interactions",stats)
    return stats


def results(grids):
    lock=read(ROOT/"locked.json")
    rows,fx,comparisons,errors=[],[],[],[]
    for key in KEYS:
        r=read(ROOT/"measurements"/(key+".json"))
        f,prev=old_test(key)
        val,old_cells=old_grid(key)
        orig=read(IMP/"exp01"/key/"metrics.json")
        require(r["lock_sha"]==sha(ROOT/"locked.json") and r["weights"]==f["weights"],key)
        n,s=r["dataset"],r["seed"]
        require(key==f"{n}-seed{s}" and r["query_fingerprint"]==f["test_fingerprint"] and
                r["count"]==DATASETS[n] and set(r["results"])==set(ALL),key)
        experiments=r["results"]
        base_score=f["mrr"]["fixed_32"]["base"]
        testing={}
        for label in ALL:
            e=experiments[label]
            a,d,m=e["config"]
            if label in GROUPS:
                require((a,d,m)==GROUPS[label] and e["test_mrr"]==f["mrr"]["fixed_32"][LEGACY[label]],key)
                validation=grids[key][a,d,m]
            elif label=="Joint176":
                winner=lock["winners"][key]
                require(winner["config"]==e["config"] and winner["validation_mrr"]==grids[key][a,d,m],key)
                validation=winner["validation_mrr"]
            else:
                legacy="old_32" if label=="Joint36" else "new_32"
                h=val["heads"]["32"]
                selected=h["old"] if label=="Joint36" else h
                require(prev["configs"][legacy]==[d,m,a,32] and prev["mrr"][legacy]==e["test_mrr"] and
                        [selected[t] for t in ("alpha","decay","mix")]==e["config"],key)
                validation=selected["validation_mrr"]
            errors.append(abs(e["check_mrr"]-e["test_mrr"]))
            has_head=a>0
            extra=(r["head_training_s"]+r["head_feature_s"]) if has_head else 0.
            require(abs(r["backbone_training_s"]-orig["train_seconds"])<1e-6 and
                    (not has_head or abs(extra-orig["extra_train_seconds"])<1e-6),key+" training time")
            require(e["inference_peak_mib"]>0 and abs(e["inference_s"]-sum(r["stage_seconds"][k] for k in e["stages"]))<1e-6,key)
            testing[label]=e["test_mrr"]
            rows.append(dict(dataset=n,seed=s,group=label,graph=int(has_head),mix=int(m),time_decay=int(d!=0),
                alpha=a,decay=d,graph_train_negatives=32 if has_head else 0,validation_mrr=validation,test_count=r["count"],
                test_mrr=e["test_mrr"],delta_mrr=e["test_mrr"]-base_score,source=e["source"],
                mrr_check=e["check_mrr"],backbone_train_s=r["backbone_training_s"],
                structure_feature_s=r["head_feature_s"] if has_head else 0.,
                structure_train_s=r["head_training_s"] if has_head else 0.,inherited_extra_s=extra,
                inherited_train_s=r["backbone_training_s"]+extra,retrain_s=0.,
                inference_s=e["inference_s"],inference_ms_per_1000=e["inference_s"]*1e6/r["count"],
                peak_mib=e["inference_peak_mib"],peak_scope=e["peak_scope"],joint_peak_mib=r["shared_peak_mib"],
                legacy_base_peak_mib=r["original_peak_mib"],legacy_head_peak_mib=r["head_peak_mib"] if has_head else 0,
                overall_observed_peak_mib=max(r["original_peak_mib"],r["head_peak_mib"] if has_head else 0,e["inference_peak_mib"])))
        fx.append(dict(dataset=n,seed=s,group="effects",**get_effects(testing)))
        comparisons.append(dict(dataset=n,seed=s,group="comparison",
                difference_176_vs_216=testing["Joint176"]-testing["Joint216"],
                difference_176_vs_36=testing["Joint176"]-testing["Joint36"],
                difference_176_vs_ABC=testing["Joint176"]-testing["ABC"]))
    require(max(errors)<1e-5 and len(rows)==132,"Score replay")
    print("Max test replay discrepancy",max(errors))
    print("Joint176 provenance",Counter(r["source"] for r in rows if r["group"]=="Joint176"))
    fields=["test_mrr","delta_mrr","validation_mrr","backbone_train_s","inherited_extra_s","inherited_train_s",
            "inference_s","inference_ms_per_1000","peak_mib","joint_peak_mib","overall_observed_peak_mib"]
    aggregates=compare_stats(rows,fields,{name:{} for name in ALL})
    effects=compare_stats(fx,list(fx[0])[3:],{"effects":{}})
    cmp=compare_stats(comparisons,list(comparisons[0])[3:],{"comparison":{}})
    csvout("test_runs",rows)
    csvout("test_summary",aggregates)
    csvout("effects_runs",fx)
    csvout("effects_summary",effects)
    csvout("controls_comparison",cmp)
    return rows,aggregates,effects,cmp,max(errors)
