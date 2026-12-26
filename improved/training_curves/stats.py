from pathlib import Path
from statistics import mean,stdev
import csv,json,sys
root=Path(__file__).resolve().parent
improved=root.parent
names=['GoogleLocal','ML-20M','YouTube','Flickr']
def load(prefix):
    runs={}
    for n in names:
        for s in range(3):
            p=root/f'{prefix}-{n}-{s}.json'
            runs[n,s]=json.loads(p.read_text(encoding='utf8'))
    return runs

def summarize(prefix):
    runs=load(prefix)
    raw=[]; out=[]; refs=[]
    print("Maximum loss and weight errors",max(r['max_train_loss_error'] for r in runs.values()),max(r['max_weight_error'] for r in runs.values()))
    for n in names:
        records=[runs[n,s] for s in range(3)]
        assert len(set(r["validation_sha256"] for r in records))==1
        for s,r in enumerate(records):
            assert r['validation_rows']==16384 and r['dataset']==n and r['seed']==s
            old=json.loads((improved/f'exp01/{n}-seed{s}/head.json').read_text(encoding='utf8'))
            assert old['loss']==[e['original_train_loss'] for e in r['epochs']]
            assert len(r['epochs'])==12
            refs.append(dict(dataset=n,seed=s,**r['original_final']))
            for e in r['epochs']:
                raw.append(dict(dataset=n,seed=s,**e))
        summary=[]
        for i in range(12):
            row=dict(dataset=n,epoch=i+1)
            for key in ('original_train_loss','replay_train_loss','val_loss','val_mrr'):
                vals=[r['epochs'][i][key] for r in records]
                row[key]=mean(vals);row[key+'_sd']=stdev(vals)
            summary.append(row)
        out.extend(summary)
        print(n)
        for key in ('original_train_loss','replay_train_loss','val_loss','val_mrr'):
            print(key, ' '.join(f'{r[key]:.5f}' for r in summary))
        print("original final",*[mean(r['original_final'][key] for r in records) for key in ['val_loss','val_mrr']])
    for filename,rows in [('epochs',raw),('summary',out),('original_validation',refs)]:
        with (root/(filename+'.csv')).open('w',encoding='utf-8-sig',newline='') as fp:
            writer=csv.DictWriter(fp,list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    return out
if __name__=='__main__':
    summarize(sys.argv[1])
