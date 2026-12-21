"""Rebuild tables from saved checkpoints and traces, verifying paired inputs and gold."""
from stats_io import *
from lab.worlds import Observation, TASKS, outcome
from lab.score import score
import gzip
from binding_probe import analyze, build_grid

def summarize(obs,ps,key):
    n=len(obs)//16
    ps=np.array(ps).reshape(n,2,8)
    gold=np.array(list(map(outcome,obs))).reshape(ps.shape)
    change=np.where(gold[:,0]!=gold[:,1])
    assert len(change[0])==n*2 and set(change[1])=={1,2}
    hit=(ps>=.5)==gold
    rows=[]
    for i,(s,e) in enumerate(hit):
        x=obs[i*16+8]
        assert x.original!=x.latest
        both=s&e
        rows.append(dict(**key,stream=i,direction='tighten' if x.original>x.latest else 'relax',
            stable=s.mean(),post=e.mean(),joint=int(e.all()),stable_joint=int(s.all()),
            edited_sensitive=e[1:3].mean(),flip_both=both[1:3].mean(),
            invariant_both=both[[0,3,4,5,6,7]].mean(),stable_sensitive=s[1:3].mean(),
            first_failure=TASKS[np.where(~e)[0][0]] if not all(e) else '',
            **dict(zip(TASKS,e.astype(int)))))
    return rows


def check(rows,m):
    for k in ['stable','post','joint','stable_joint','edited_sensitive','flip_both','invariant_both','stable_sensitive',*TASKS]:
        assert abs(np.mean([r[k] for r in rows])-m[k])<1e-6,(k,m[k])


def depth():
    table=[]; streams=[]; probes=[]; ids=[]; controls=[]
    for d in sorted(RUNS.glob('depth_*')):
        if not (d/'complete.txt').exists():continue
        _,model,seed,target,job=d.name.split('_')
        key=dict(model=model,seed=int(seed),target=target,job=job)
        arms=sorted(x for x in d.iterdir() if x.is_dir())
        assert len(arms)==4
        common=['traces_base.json','traces_0.json','inputs.json']
        for x in common:
            assert len(set(digest(arm/x) for arm in arms))==1,(x,d)
        hashes={x:digest(arms[0]/x) for x in common}
        ids.append(dict(**key,**hashes))
        obs=list(map(lambda x:Observation(**x),load(arms[0]/'inputs.json')))
        for name in ('interpreter','original_only','always_current','constant21'):
            from dataclasses import replace
            f={'interpreter':lambda o:o,'original_only':lambda o:replace(o,latest=o.original),
               'always_current':lambda o:replace(o,original=o.latest),
               'constant21':lambda o:replace(o,original=21,latest=21)}[name]
            preds=[outcome(f(o)) for o in obs]
            worlds=[(obs[i:i+8],obs[i+8:i+16]) for i in range(0,len(obs),16)]
            controls.append(dict(**key,arm=name,**score(worlds,preds)[0]))
        for arm in arms:
            cfg=load(arm/'args.json')
            assert cfg['seed']==int(seed) and cfg['eval_condition']=='repeat'
            checks=jsonl(arm/'checkpoints.jsonl')
            assert [r['depth'] for r in checks]==['base',0,16,64,128]
            for cp in checks:
                row=dict(**key,arm=arm.name,depth=cp['depth'])
                tr=load(arm/f"traces_{cp['depth']}.json")
                assert np.array_equal(np.array([t['gold'] for t in tr]).ravel(),list(map(outcome,obs)))
                one=summarize(obs,[t['p'] for t in tr],row)
                check(one,cp['metrics'])
                streams.extend(one)
                table.append(dict(**row,**cp['metrics'],**cp['tokens'],elapsed=cp['elapsed'],
                                  peak=cp['peak_bytes'],path=str(arm.relative_to(ROOT))))
        probe=[p for p in RUNS.glob(f'probe2_{d.name}_*') if (p/'complete.json').exists()]
        if probe:
            assert len(probe)==1
            k=probe[0]
            data=csv_rows(k/'summary.csv')
            assert len(data)==15 and max(float(r['max_diff']) for r in data)<1e-5
            for r in data:
                assert float(r['mismatch'])==0
                probes.append(dict(**r,job=job,probe=str(k.relative_to(ROOT))))
    write('depth.csv',table)
    write('depth_controls.csv',controls)
    write('depth_hashes.csv',ids)
    write('depth_streams.csv',streams)
    write('probes.csv',probes)
    fields=['stable','edited_sensitive','flip_both','invariant_both','joint','signed_gap']
    print('model target arm n',*fields)
    for r in means([x for x in table if x['depth']==128],['model','target','arm'],fields):
        print(r['model'],r['target'],r['arm'],r['n'],*(round(100*r[f],1) for f in fields))
    fields=['original_edited_sensitive','resolved_edited_sensitive','agree_original','agree_interim','agree_latest','pass_all']
    print('model arm n',*fields)
    for r in means([x for x in probes if x['kind']!='audit'],['model','arm'],fields):
        print(r['model'],r['arm'],r['n'],*(round(100*r[f],1) for f in fields))


def history():
    table=[]; streams=[]; grids=[]; costs=[]
    for d in sorted(RUNS.glob('history_*')):
        if not (d/'complete.json').exists():continue
        a=load(d/'args.json')
        key=dict(model=a['model'],seed=a['seed'],target=a['target'],job=d.name.split('_')[-1])
        inputs={}
        for p in sorted(d.glob('*_eval.json.gz')):
            with gzip.open(p) as f:inputs[p.name.split('_')[0]]=[Observation(**x) for x in json.load(f)]
        label_hash=set()
        for arm in a['arms']:
            k=d/arm
            cost=load(k/'complete.json')
            if arm not in ('forward','fixed'):label_hash.add(cost['label_hash'])
            costs.append(dict(**key,arm=arm,**cost,path=str(k.relative_to(ROOT))))
            for cp in jsonl(k/'curves.jsonl'):
                t=cp['depth']
                pred=np.load(k/f'probabilities_{t}.npz')
                for name in pred.files:
                    row=dict(**key,arm=arm,depth=t,view=name)
                    if name=='grid':
                        for r in analyze(inputs[name],pred[name]):
                            grids.append(dict(**row,**r))
                        continue
                    one=summarize(inputs['varied' if name=='resolved' else name],pred[name],row)
                    if name=='resolved':
                        assert list(map(outcome,inputs[name]))==list(map(outcome,inputs['varied']))
                    check(one,cp[name])
                    streams.extend(one)
                    table.append(dict(**row,**cp[name]))
        assert len(label_hash)<=1
    if not table:return
    write('history.csv',table)
    write('history_streams.csv',streams)
    write('history_grid.csv',grids)
    write('history_costs.csv',costs)
    fields=['stable','edited_sensitive','flip_both','invariant_both','joint','audit']
    print('history model arm view n',*fields)
    for r in means([x for x in table if x['depth']==256],['model','arm','view'],fields):
        print(r['model'],r['arm'],r['view'],r['n'],*(round(100*r[f],1) for f in fields))


if __name__=='__main__':
    depth()
    history()
