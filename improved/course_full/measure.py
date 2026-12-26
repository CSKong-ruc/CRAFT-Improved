"""Profile missing per-method costs with a shared score cache and evaluate locked winners.
All equivalent legacy MRRs stay authoritative. Recomputed RR sums are consistency checks.
"""
from collections import defaultdict
from contextlib import contextmanager
import ctypes as ct
import hashlib
import os
import threading
from time import perf_counter

from protocol import (ROOT, IMP, OLD, FCT, DATASETS, KEYS, SEEDS, GROUPS, LEGACY,
                      require, read, save, sha, old_grid, old_test, choice)
from fill_grid import networks, fingerprint, jt, base, Data, np, CHUNK, head_scores, craft_scores, ranks, fuse
from prepare import TEST


class Process(ct.Structure):
    _fields_ = [("pid",ct.c_uint),("bytes",ct.c_ulonglong),
                ("gpu_instance",ct.c_uint),("compute_instance",ct.c_uint)]


class Meter:
    """Poll process memory in the active stage via NVML. Retain nvidia-smi fallback."""
    def __init__(self):
        self.cost = defaultdict(float)
        self.peak = defaultdict(float)
        self.num = defaultdict(int)
        self.active = None
        self.done = threading.Event()
        self.pids = base.GpuMemory(False).pids
        self.nv = ct.CDLL("libnvidia-ml.so.1")
        self.handle = ct.c_void_p()
        self.available = self.nv.nvmlInit_v2()==0 and self.nv.nvmlDeviceGetHandleByIndex_v2(
            int(os.environ["CUDA_VISIBLE_DEVICES"]),ct.byref(self.handle))==0

    def sample(self,label):
        if not self.available:
            return
        buf=(Process*128)()
        n=ct.c_uint(len(buf))
        err=self.nv.nvmlDeviceGetComputeRunningProcesses_v3(self.handle,ct.byref(n),buf)
        if not err:
            for i in range(n.value):
                if buf[i].pid in self.pids and 0<buf[i].bytes<2**50:
                    self.peak[label]=max(self.peak[label],buf[i].bytes/1048576)
                    self.num[label]+=1

    def poll(self):
        while not self.done.wait(.025):
            label=self.active
            if label:
                self.sample(label)

    @contextmanager
    def tracking(self):
        thread=threading.Thread(target=self.poll,daemon=True)
        thread.start()
        try:
            yield
        finally:
            self.done.set()
            thread.join()

    def run(self,label,fn,*args):
        self.active=label
        start=perf_counter()
        out=fn(*args)
        # craft_scores and head_scores both return synchronized CPU NumPy arrays.
        self.cost[label]+=perf_counter()-start
        self.active=None
        if label.startswith(("seq","head")) or self.num[label]==0:
            self.sample(label)
        return out


def selections():
    manifest=read(ROOT/"locked.json")
    require(manifest["script_sha"]==sha(ROOT/"fill_grid.py") and
            manifest["protocol_sha"]==sha(ROOT/"protocol.py"), "Selection code changed")
    require(set(manifest["winners"])==set(KEYS), "Incomplete selection")
    for key,item in manifest["winners"].items():
        p=ROOT/"validation"/(key+".json")
        require(sha(p)==item["record_sha"],key)
        _,cells=old_grid(key)
        cells.update({(a,d,m):v for a,d,m,v in read(p)["added"]})
        check=choice(cells)
        require(all(item[k]==v for k,v in check.items()),"Lock failed: "+key)
    return manifest["winners"]


def plan_for(key,selected):
    """Only match records by settings; do not consult test MRR to choose a setting."""
    f,t=old_test(key)
    meta=read(IMP/"exp01"/key/"metrics.json")
    plan=dict(GROUPS)
    prior={}
    for label, config in GROUPS.items():
        prior[config]=(f["mrr"]["fixed_32"][LEGACY[label]],"factorial/fixed_32/"+LEGACY[label])
    for label in ("A","AB","AC","ABC"):
        _,d,m=GROUPS[label]
        prior.setdefault((f["reference_alpha"]["32"],d,m),
            (f["mrr"]["reference_32"][LEGACY[label]],"factorial/reference_32/"+LEGACY[label]))
    for field in ("temporal","old_32","new_32"):
        d,m,a,k=t["configs"][field]
        require(k in (0,32),key)
        prior.setdefault((a,d,m),(t["mrr"][field],"sensitivity/test/"+field))
        if k==32:
            plan["Joint36" if field=="old_32" else "Joint216"]=(a,d,m)
    plan["Joint176"]=tuple(selected["config"])
    require(plan["Joint36"]==(meta["alpha"],meta["decay"],meta["mix"]),key)
    return plan,prior,f


def score_rr(seq,graph,a):
    return float(ranks(fuse(seq,graph,a) if a else seq).sum())


def process(data,seed,locked):
    key=f"{data.name}-seed{seed}"
    out=ROOT/"measurements"/(key+".json")
    lock_sha=sha(ROOT/"locked.json")
    if out.exists():
        require(read(out)["lock_sha"]==lock_sha,key)
        return
    plan,prior,old=plan_for(key,locked[key])
    model,head=networks(data,seed)
    metrics=read(IMP.parent/"runs"/key/"metrics.json")
    head_info=read(IMP/"exp01"/key/"head.json")
    groups=list(dict.fromkeys(plan.values()))
    paths=list(dict.fromkeys((d,m) for a,d,m in groups))
    # Compile on validation queries once, without scoring any test candidates.
    u,t,c=data.candidates(1,np.arange(128),metrics["config"]["validation_negative_seed"])
    x,last=data.index.extract(u,t,c)
    head_scores(head,x)
    for dm in paths:
        craft_scores(model,data,u,t,c,last,dm)
    jt.sync_all()
    meter=Meter()
    n=len(data.groups[TEST])
    fingerprint_hash=hashlib.sha256()
    totals=defaultdict(float)
    parts={}
    start=perf_counter()
    print("Start",key,n,len(paths),"distinct temporal passes",flush=True)
    with base.GpuMemory(True) as fallback,meter.tracking():
        for offset in range(0,n,CHUNK):
            rows=np.arange(offset,min(n,offset+CHUNK))
            u,t,c=meter.run("read",data.candidates,TEST,rows,0)
            fingerprint(fingerprint_hash,u,t,c)
            last_plain=meter.run("last",data.history.last_seen,c,t[:,None])
            x,last=meter.run("features",data.index.extract,u,t,c)
            require(np.array_equal(last,last_plain),key+" last-active mismatch")
            graph=meter.run("head",head_scores,head,x)
            # All alphas in this block share the same CRAFT and GraphHead output.
            for d,m in paths:
                stage=f"seq_{d}_{int(m)}"
                seq=meter.run(stage,craft_scores,model,data,u,t,c,last,(d,m))
                for a,dd,mm in groups:
                    if (d,m)!=(dd,mm):
                        continue
                    post=f"rank_{a}_{d}_{int(m)}"
                    totals[a,d,m]+=meter.run(post,score_rr,seq,graph,a)
                    parts[a,d,m]=["read"]+(["features","head"] if a else ["last"])+[stage,post]
            if offset % (CHUNK*40)==0:
                print(key,offset+len(rows),round(perf_counter()-start,1),"s",flush=True)
        jt.sync_all()
    wall=perf_counter()-start
    require(fingerprint_hash.hexdigest()==old["test_fingerprint"] and n==old["count"],key)
    shared=max([fallback.peak_mib or 0]+list(meter.peak.values()))
    require(shared>0,"No GPU measurement")
    results={}
    for label,config in plan.items():
        replay=totals[config]/n
        mrr,source=prior.get(config,(replay,"new_locked_test"))
        require(abs(replay-mrr)<1e-5 and 0<mrr<=1.0,key+" "+label+" discrepancy")
        stages=parts[config]
        peak=max(meter.peak[s] for s in stages)
        results[label]=dict(config=config,test_mrr=mrr,source=source,check_mrr=replay,
            inference_s=sum(meter.cost[s] for s in stages),
            inference_peak_mib=peak or shared,peak_scope="shared_stages" if peak else "shared_process",
            stages=stages)
    save(out,dict(dataset=data.name,seed=seed,count=n,lock_sha=lock_sha,weights=old["weights"],
           query_fingerprint=fingerprint_hash.hexdigest(),batch_queries=CHUNK,
           calibration_queries=128,distinct_temporal_passes=len(paths),wall_seconds=wall,
           shared_peak_mib=shared,stage_seconds=dict(meter.cost),stage_peak_mib=dict(meter.peak),
           stage_sample_counts=dict(meter.num),backbone_training_s=metrics["train_seconds"],
           original_peak_mib=metrics["peak_gpu_memory_mib"],head_training_s=head_info["head_seconds"],
           head_feature_s=head_info["feature_seconds"],head_peak_mib=head_info["peak_gpu_memory_mib"],
           results=results))
    print("Verified",key,results["Joint176"]["source"],"peak",shared,"seconds",round(wall,2),flush=True)


if __name__=="__main__":
    locked=selections()
    print("Confirmed all locks",sha(ROOT/"locked.json"),flush=True)
    jt.flags.use_cuda=1
    with jt.no_grad():
        for name in DATASETS:
            if all((ROOT/"measurements"/f"{name}-seed{i}.json").exists() for i in SEEDS):
                continue
            data=Data(name)
            for seed in SEEDS:
                process(data,seed,locked)
            del data
            jt.gc()
    print("ALL 12 VERIFIED",flush=True)
