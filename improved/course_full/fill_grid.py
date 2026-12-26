"""Jittor validation. Fill only gaps in the old validation grid, then lock all 12 choices."""
import sys
import hashlib
from time import perf_counter
import numpy as np
from protocol import (ROOT, IMP, OLD, KEYS, DATASETS, SEEDS, ALPHAS, DECAYS, SETTINGS, NVAL,
                      require, read, save, sha, choice, old_grid)
sys.path.insert(0,str(IMP))
import jittor as jt
import reproduce as base
from prepare import Data, VALIDATION
from ranker import GraphHead
from scoring import CHUNK, backbone, restore, head_scores, craft_scores, fuse, ranks
from evaluate import _validation_positions


def networks(data, seed):
    key = f"{data.name}-seed{seed}"
    orig=IMP.parent/"runs"/key
    graph=IMP/"exp01"/key
    cfg=read(orig/"metrics.json")["config"]
    old,_=old_grid(key)
    head=read(graph/"head.json")
    require(cfg["seed"]==head["seed"]==seed and cfg["dataset"]==head["dataset"]==data.name,key)
    require(head["negatives"]==32 and cfg["validation_negative_seed"]==old["validation_seed"],key)
    require(sha(orig/"best.pkl")==old["weights"]["backbone"] and sha(graph/"head.pkl")==old["weights"]["32"],key)
    jt.set_global_seed(seed)
    np.random.seed(seed)
    return backbone(data,cfg,orig/"best.pkl"),restore(GraphHead(),graph/"head.pkl")


def fingerprint(h,src,t,c):
    require(c.shape==(len(src),101),"101 candidates required")
    for a in (src,t,c):
        h.update(a.tobytes())


def validate(data,seed):
    key=f"{data.name}-seed{seed}"
    path=ROOT/"validation"/(key+".json")
    old,cells=old_grid(key)
    if path.exists():
        require(read(path)["prior_sha"]==sha(OLD/"locks"/path.name),key)
        return
    model,net=networks(data,seed)
    missing=[v for v in SETTINGS if v not in cells]
    sums=dict.fromkeys(missing,0.)
    h=hashlib.sha256()
    rows=_validation_positions(len(data.groups[VALIDATION]),NVAL)
    start=perf_counter()
    with base.GpuMemory(True) as gpu:
        for j in range(0,NVAL,CHUNK):
            u,t,c=data.candidates(VALIDATION,rows[j:j+CHUNK],old["validation_seed"])
            fingerprint(h,u,t,c)
            x,last=data.index.extract(u,t,c)
            g=head_scores(net,x)
            for mix in (False,True):
                for decay in DECAYS:
                    alphas=[a for a in ALPHAS if (a,decay,mix) in sums]
                    if not alphas:
                        continue
                    seq=craft_scores(model,data,u,t,c,last,(decay,mix))
                    for a in alphas:
                        sums[a,decay,mix]+=float(ranks(fuse(seq,g,a)).sum())
        jt.sync_all()
    require(len(rows)==NVAL and h.hexdigest()==old["validation_fingerprint"],key+" candidate mismatch")
    vals={v:total/NVAL for v,total in sums.items()}
    cells.update(vals)
    record=dict(dataset=data.name,seed=seed,prior_sha=sha(OLD/"locks"/path.name),
                validation_fingerprint=h.hexdigest(),count=NVAL,
                supplemental_seconds=perf_counter()-start,supplemental_peak_mib=gpu.peak_mib,
                added=[[a,d,m,s] for (a,d,m),s in vals.items()],**choice(cells))
    save(path,record)
    print("Verified",key,len(vals),"new",record["config"],round(record["supplemental_seconds"],2),flush=True)


def main():
    require(not (ROOT/"locked.json").exists(),"Already locked")
    jt.flags.use_cuda=1
    with jt.no_grad():
        for n in DATASETS:
            print("Validate",n,flush=True)
            data=Data(n)
            for seed in SEEDS:
                validate(data,seed)
            del data
            jt.gc()
    manifest={}
    for key in KEYS:
        path=ROOT/"validation"/(key+".json")
        r=read(path)
        _,cells=old_grid(key)
        require(len(r["added"])==36,key)
        cells.update({(a,d,m):v for a,d,m,v in r["added"]})
        winner=choice(cells)
        require(winner["config"]==r["config"] and winner["validation_mrr"]==r["validation_mrr"],key)
        manifest[key]=dict(**winner,record_sha=sha(path))
    save(ROOT/"locked.json",dict(winners=manifest,alphas=ALPHAS,decays=DECAYS,
        jittor=jt.__version__,jittor_geometric=(IMP.parent/"upstream-commit.txt").read_text().strip(),
        script_sha=sha(ROOT/"fill_grid.py"),protocol_sha=sha(ROOT/"protocol.py")))
    print("All 12 selections locked",sha(ROOT/"locked.json"),flush=True)


if __name__=="__main__":
    main()
