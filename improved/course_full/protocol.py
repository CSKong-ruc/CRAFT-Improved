"""Protocol, provenance and strict validation-only selection for the course grid."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IMP = ROOT.parent
OLD = IMP / "sensitivity"
FCT = OLD / "factorial"
DATASETS = {"GoogleLocal":43546, "ML-20M":129291, "YouTube":232865, "Flickr":609679}
SEEDS = (0,1,2)
ALPHAS = (0.,.0625,.125,.25,.5,.75,1.,2.,4.,8.,16.)
DECAYS = (0.,.01,.05,.1,.25,.5,1.,2.)
# Store each condition as (alpha, decay, mix).
GROUPS = {"Baseline":(0.,0.,False),"A":(1.,0.,False),"B":(0.,0.,True),"C":(0.,.25,False),
          "AB":(1.,0.,True),"AC":(1.,.25,False),"BC":(0.,.25,True),"ABC":(1.,.25,True)}
LEGACY = {"Baseline":"base","A":"C","B":"A","C":"B","AB":"AC","AC":"BC","BC":"AB","ABC":"ABC"}
KEYS = [f"{n}-seed{s}" for n in DATASETS for s in SEEDS]
SETTINGS = [(a,d,m) for m in (False,True) for d in DECAYS for a in ALPHAS]
NVAL = 16384

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for buf in iter(lambda:f.read(1048576), b""):
            h.update(buf)
    return h.hexdigest()

def save(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("x", encoding="utf8") as stream:
        json.dump(obj,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")

def require(v,detail):
    if not v:
        raise ValueError(detail)

def old_grid(key):
    file = OLD / "locks" / (key+".json")
    require(sha(file)==read(OLD/"locked.json")[file.name], key)
    old = read(file)
    require(old["validation_count"]==NVAL and old["row_seed"]==25843 and
            old["heads"]["32"]["negatives"]==32, key)
    g = old["heads"]["32"]["validation_grid"]
    cells = {(a,d,m):g[i][j] for i,(d,m) in enumerate(old["variants"])
             for j,a in enumerate(old["alphas"]) if (a,d,m) in SETTINGS}
    require(len(cells)==140, key+" old validation cells")
    return old, cells

def old_test(key):
    path=FCT/"runs"/(key+".json")
    f, old = read(path),read(OLD/"test"/path.name)
    v,_ = old_grid(key)
    p=read(FCT/"protocol.json")
    require(sha(FCT/"protocol.json")==f["protocol_sha256"] and p["primary_alpha"]==1, key)
    require(p["locks"][path.name]==old["lock_sha256"]==sha(OLD/"locks"/path.name),key)
    for tag,(alpha,decay,mix) in GROUPS.items():
        prev=LEGACY[tag]
        require((1. if "C" in prev else 0.)==alpha and p["temporal_variants"][prev.replace("C","") or "base"]==[decay,mix],tag)
    require(f["count"]==DATASETS[v["dataset"]]==old["test_count"] and
            f["test_fingerprint"]==old["test_fingerprint"] and f["weights"]==v["weights"],key)
    require(max(f["replay_error"].values())<=1e-5,key)
    require(v["dataset"]==f["dataset"]==old["dataset"] and v["seed"]==f["seed"]==old["seed"],key)
    require(read(IMP/"exp01"/key/"head.json")["negatives"]==32,key)
    return f,old

def choice(cells):
    # Ties: recent before mixed, then smaller lambda, then smaller alpha.
    require(set(cells)==set(SETTINGS) and all(0.0<x<=1.0 for x in cells.values()),"Invalid validation set")
    best = max(SETTINGS,key=cells.__getitem__)
    return dict(config=list(best),validation_mrr=cells[best])

if __name__=="__main__":
    for key in KEYS:
        f,old=old_test(key)
        require(sha(IMP/"exp01"/key/"head.pkl")==f["weights"]["32"],key)
    print(len(KEYS), "verified input sets. Reuse:",len(KEYS)*140,"cells,",8*len(KEYS),"factorial test MRRs")
