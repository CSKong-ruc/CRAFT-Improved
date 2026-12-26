"""Reproduce exp01 with epoch-wise validation. Run under run-python.sh from project root.
Read-only. No saved model, test queries, model selection or tuning. Stdout contains JSON lines.
"""
import os, sys, hashlib, json, gc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'course_full'))
from protocol import IMP,DATASETS,SEEDS,NVAL,old_grid,read,sha
from fill_grid import jt, np, Data, VALIDATION, CHUNK, fingerprint, _validation_positions
from scoring import head_scores, ranks, restore
from prepare import _extract_training_features
from ranker import GraphHead, LEARNING_RATE, TRAIN_QUERY_SEED, _train_epoch

def metrics(net,x):
    with jt.no_grad():
        z=head_scores(net,x)
    assert np.isfinite(z).all() and z.shape==(NVAL,101)
    loss=float((np.logaddexp.reduce(z.astype('float64'),axis=1)-z[:,0]).mean())
    return dict(val_loss=loss,val_mrr=float(ranks(z).mean()))

def replay(name,seed,train,val,fp):
    key=f'{name}-seed{seed}'
    record,_=old_grid(key)
    folder=IMP/'exp01'/key
    old=read(folder/'head.json')
    assert (old['train_count'],old['query_seed'],old['negatives'],old['epochs'])==(65536,TRAIN_QUERY_SEED,32,12)
    assert fp==record['validation_fingerprint'] and sha(folder/'head.pkl')==record['weights']['32']
    jt.sync_all()
    np.random.seed(seed)
    jt.set_global_seed(seed)
    rng=np.random.default_rng(seed)
    net=GraphHead()
    opt=jt.nn.Adam(net.parameters(),lr=LEARNING_RATE)
    net.train()
    losses=[]
    checkpoints=[]
    for epoch in range(12):
        losses.append(_train_epoch(net,opt,train,rng))
        checkpoints.append({k:v.numpy().copy() for k,v in net.state_dict().items()})
    ref=restore(GraphHead(),folder/'head.pkl')
    final=metrics(ref,val)
    delta=max(float(np.max(np.abs(v.numpy()-checkpoints[-1][k]))) for k,v in ref.state_dict().items())
    net.eval()
    rows=[]
    for i,state in enumerate(checkpoints):
        net.load_state_dict(state)
        rows.append(dict(epoch=i+1,original_train_loss=old['loss'][i],replay_train_loss=losses[i],**metrics(net,val)))
    err=max(abs(t-u) for t,u in zip(old['loss'],losses))
    print('RESULT',json.dumps(dict(dataset=name,seed=seed,device='GPU' if jt.flags.use_cuda else 'CPU',
           jittor=jt.__version__,validation_rows=NVAL,training_negatives=32,validation_negatives=100,
           validation_sha256=fp,weights_sha256=record['weights']['32'],max_train_loss_error=err,
           max_weight_error=delta,original_final=final,epochs=rows),allow_nan=False),flush=True)

def run(name):
    print('START',name,flush=True)
    data=Data(name)
    train,_=_extract_training_features(data,65536,32)
    pos=_validation_positions(len(data.groups[VALIDATION]),NVAL)
    info,_=old_grid(name+'-seed0')
    h=hashlib.sha256()
    parts=[]
    for start in range(0,NVAL,CHUNK):
        u,t,c=data.candidates(VALIDATION,pos[start:start+CHUNK],info['validation_seed'])
        fingerprint(h,u,t,c)
        parts.append(data.index.extract(u,t,c)[0])
    val=np.concatenate(parts,axis=0)
    del data,parts
    for seed in SEEDS:
        replay(name,seed,train,val,h.hexdigest())

jt.flags.use_cuda=int(os.environ.get('REPLAY_CUDA','1'))
for name in DATASETS:
    run(name)
    gc.collect()
    jt.gc()
