"""Frozen GraphHead only. Paired single-feature interventions on official test rows."""
import sys, hashlib, time, json
import argparse
from pathlib import Path
root=Path(__file__).resolve().parent
imp=root.parent
sys.path[:0]=[str(imp),str(imp/'course_full')]
from protocol import DATASETS, SEEDS, read, sha, require
from prepare import Data, TEST
from features import FEATURES
from ranker import GraphHead
from scoring import restore, head_scores, ranks, CHUNK
import numpy as np
import jittor as jt

def evaluate(name, n, output):
    data=Data(name)
    heads=[]
    weights=[]
    for seed in SEEDS:
        key=f'{name}-seed{seed}'
        p=imp/'exp01'/key
        old=read(imp/'course_full'/'measurements'/(key+'.json'))
        w=sha(p/'head.pkl')
        require(old['weights']['32']==w and read(p/'head.json')['negatives']==32,key)
        weights.append(w)
        heads.append(restore(GraphHead(),p/'head.pkl'))
    require(len(data.groups[TEST])==n,name)
    h=hashlib.sha256()
    rng=np.random.default_rng(261216)
    scores=np.zeros((19,3))
    changed=np.zeros(18,dtype=np.int64)
    elapsed=np.zeros(3)
    extract=0.
    u,t,c=data.candidates(TEST,np.arange(512),0)
    x,_=data.index.extract(u,t,c)
    for net in heads:
        head_scores(net,x)
    for start in range(0,n,CHUNK):
        before=time.perf_counter()
        u,t,c=data.candidates(TEST,np.arange(start,min(start+CHUNK,n)),0)
        require(c.shape==(len(u),101),name)
        x,_=data.index.extract(u,t,c)
        extract+=time.perf_counter()-before
        for a in (u,t,c):
            h.update(a.tobytes())
        def score(j):
            for s,net in enumerate(heads):
                now=time.perf_counter()
                scores[j,s]+=ranks(head_scores(net,x)).sum()
                if j==0:
                    elapsed[s]+=time.perf_counter()-now
        prev=scores[0].copy()
        score(0)
        base_chunk=scores[0]-prev
        perm=rng.permuted(np.broadcast_to(np.arange(101),c.shape),axis=1)
        for k in range(18):
            v=x[:,:,k].copy()
            alt=np.zeros_like(v) if k in (8,9) else np.take_along_axis(v,perm,1)
            diff=np.any(v!=alt,axis=1).sum()
            changed[k]+=diff
            if diff:
                x[:,:,k]=alt
                score(k+1)
                x[:,:,k]=v
            else:
                scores[k+1]+=base_chunk
        if start%(10*CHUNK)==0:
            print(name,start,n,flush=True)
    for seed in SEEDS:
        old=read(imp/'course_full'/'measurements'/f'{name}-seed{seed}.json')
        require(h.hexdigest()==old['query_fingerprint'],name)
    with (output/(name+'.json')).open('x') as f:
        json.dump(dict(dataset=name,n=n,sha256=h.hexdigest(),weights=weights,features=FEATURES,
            mrr=(scores/n).tolist(),changed=changed.tolist(),extract_s=extract,score_s=elapsed.tolist(),
            permutation_seed=261216,jittor=jt.__version__),f,indent=2)
    print(name,scores[0]/n,flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory for the four test records")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    jt.flags.use_cuda = 1
    with jt.no_grad():
        for name, count in DATASETS.items():
            evaluate(name, count, args.output)
            jt.gc()
    print("DONE", args.output)


if __name__ == "__main__":
    main()
