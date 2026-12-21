"""Score frozen predictions separately from learning, and retain paired rows."""
from stats_io import *
import routes as r
from functools import lru_cache
import gzip

@lru_cache(None)
def eval_data(name):
    src,log=r.read_file(name,'test',0)
    with r.read_gold(src) as data:
        return log,data['pair'],data['z'],np.array([x['role'] for x in log])


def examples(name,model,arm,seed,p,variant='normal',name2=None):
    log,gold,z,roles=eval_data(name)
    top=p.argmax(-1)
    for i,(x,y,pred) in enumerate(zip(log,gold,top)):
        yield (name,model,arm,seed,variant,x['uid'],x['group'],x['role'],x['D'],x['logged'],
               int(y[0]!=y[1]),*y,*pred,int(pred[0]==y[0]),int(pred[1]==y[1]),int((pred==y).all()))


def runs():
    return sorted(d.parent for d in RUNS.glob('route_*_*_*_*_*/pred.npz') if (d.parent/'complete.json').exists() or (d.parent/'recovered.json').exists())


def collect(dirs=None,write_pairs=True):
    table=[];costs=[]
    matched=defaultdict(lambda:defaultdict(set))
    all_runs=set()
    for d in dirs or runs():
        a=load(d/'args.json')
        key={k:a[k] for k in ('dataset','model','arm','seed','epochs','target','lr','bs')}
        name=a['dataset'];a0=a['arm'];s=a['seed']
        check=tuple(key.values())
        assert check not in all_runs,(check,d)
        all_runs.add(check)
        fn=load(d/'complete.json' if (d/'complete.json').exists() else d/'recovered.json')
        data=load(d/'data.json')
        tm=load(d/'trained.json')
        log,y,z,role=eval_data(name)
        assert data['test_data']==digest(r.DATA/name/'test'/'log.jsonl.gz')
        assert data['train_data']==digest(r.DATA/name/f'train_{s}'/'log.jsonl.gz')
        if a0 in r.SINGLE:assert data['extra'] is None
        ck=(name,a['model'],s,a['epochs'],a['bs'])
        matched[ck]['rows'].add((tm['order_hash'],data['train_data'],data['test_data'],data['labels_hash']))
        if a0 in ('ipw','paired','mixed'):matched[ck]['pair'].add(tm['input_hash'])
        if a0 in r.STRUCTURED:matched[ck]['intent'].add(tm['input_hash'])
        with np.load(d/'pred.npz') as pred:
            for style in (k for k in pred.files if not k.endswith('_z')):
                prob=pred[style]
                m=r.score(prob,y,role)
                if style+'_z' in pred.files:m['intent_acc']=(pred[style+'_z'].argmax(-1)==z).mean()
                table.append(dict(**key,variant=style,**m,path=str(d.relative_to(ROOT))))
                ec=fn['metrics_time'][style]
                costs.append(dict(**key,variant=style,train_s=fn['train_s'],train_tokens=fn['train'],
                        train_padded=fn['train_padded'],eval_s=ec['seconds'],eval_tokens=ec['tokens'],
                        eval_padded=ec['padded_tokens'],elapsed_s=fn['elapsed_s'],peak_bytes=fn['peak'],
                        adapter_bytes=tm['adapter_bytes'],**data,path=str(d.relative_to(ROOT))))
            if write_pairs:
                with gzip.open(d/'scored.csv.gz','wt') as f:
                    w=csv.writer(f)
                    w.writerow('dataset model arm seed variant uid group role D logged changed y0 y1 a0 a1 stable post both'.split())
                    for k in pred.files:
                        if not k.endswith('_z'):w.writerows(examples(name,a['model'],a0,s,pred[k],k))
    for k,v in matched.items():assert all(len(z)==1 for z in v.values()),(k,v)
    if table:
        write('routing.csv',table)
        write('routing_costs.csv',costs)
    return table


if __name__=='__main__':
    table=collect(write_pairs='--fast' not in sys.argv)
    keys=['dataset','model','arm','epochs','variant']
    metrics=['S','E','F','R','both','review','unchanged_live','false_change','missed_change']
    print(*keys,'n',*metrics)
    for row in means(table,keys,metrics):
        print(*[row[k] for k in keys],row['n'],*(round(100*row[m],1) for m in metrics))
