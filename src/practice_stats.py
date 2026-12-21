"""Verify equal data, read saved per-episode estimates in the paired design and make public result tables."""
import gzip
from stats_io import *
from threshold_stats import summarize,check,Observation
from lab.score import score

def practice():
    table=[];streams=[];costs=[];anchors=[];word=[]
    for d in sorted(RUNS.glob('practice_*')):
        if not (d/'complete.json').exists():continue
        a=load(d/'args.json')
        key=dict(model=a['model'],seed=a['seed'],target=a['target'],job=d.name.split('_')[-1])
        label_hash=set()
        inputs={}
        for name in ['fixed','varied']:
            with gzip.open(d/f'{name}_eval.json.gz') as f:inputs[name]=[Observation(**x) for x in json.load(f)]
        for arm in ['warm']+load(d/'complete.json')['arms']:
            k=d/arm
            cost=load(k/'complete.json')
            if arm!='warm':label_hash.add(cost['label_hash'])
            costs.append(dict(**key,arm=arm,**cost,path=str(k.relative_to(ROOT))))
            for cp in jsonl(k/'curves.jsonl'):
                t=cp['depth']
                pred=np.load(k/f'probabilities_{t}.npz')
                for name in pred.files:
                    if t==0:
                        w=np.load(d/'warm'/f"probabilities_{a['warm']}.npz")[name]
                        assert abs(pred[name]-w).max()<1e-5
                    row=dict(**key,arm=arm,depth=t,view=name)
                    one=summarize(inputs[name],pred[name],row)
                    check(one,cp[name])
                    streams.extend(one)
                    table.append(dict(**row,**cp[name]))
        assert len(label_hash)==1
    for ck in sorted(RUNS.glob('test_*_*/complete.json')):
        info=load(ck)
        if 'replay' not in info:continue
        assert max(info['replay'].values())<1e-5
        rows=csv_rows(ck.parent/'checks.csv')
        for row in rows:row['max_diff']=info['replay'][row['arm']]
        if info['source'].startswith('practice'):anchors+=rows
        elif info['source'].startswith('history'):word+=rows
    write('practice.csv',table)
    write('practice_streams.csv',streams)
    write('practice_costs.csv',costs)
    if anchors:write('anchors.csv',anchors)
    if word:write('wording.csv',word)
    fields=['stable','edited_sensitive','flip_both','invariant_both','joint','audit']
    print('practice model arm view n',*fields)
    for r in means([x for x in table if x['depth'] in (256,384)],['model','arm','view'],fields):
        print(r['model'],r['arm'],r['view'],r['n'],*(round(100*r[f],1) for f in fields))
    print('perturbation')
    for r in means([x for x in anchors if x['center']=='21' and x['slot']=='both'],
                   ['model','arm'],['dip','mid','low','high','spike','prob_dip']):
        print(r['model'],r['arm'],*(round(100*r[f],1) for f in ['dip','mid','low','high','spike','prob_dip']))
    for r in means([x for x in word if x['arm']=='substitute'],['arm','style'],fields):
        print(r['arm'],r['style'],*(round(100*r[f],1) for f in fields))

if __name__=='__main__':practice()
