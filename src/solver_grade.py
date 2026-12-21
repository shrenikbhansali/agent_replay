"""Score generated solutions on the held-out tasks. Never import this module in an agent."""
from pathlib import Path
from collections import Counter,defaultdict
import re,sys,json,csv
import numpy as np
from solver_data import ROOT,OUT,read,path,sha,hashid
from solver_chat import readout2
from solver_bank import program_path
from solver_report import csvout

def values(r,target,limit=256):
    assert r['role'] and r['pred']==readout2(r['response'],r['role'])
    tool=int(r['role']in ('ledger','calc')or(r['role']=='free'and bool(re.match(r'(?i)^\s*calc(?:ulator)?\s*:',r['response']))))
    b=len(r['ids'])
    assert 0<b<=limit and (r['eos']or b==limit)
    hit=int(r['pred'] is not None and r['pred']==target)
    return dict(cor=hit,by32=hit*int(b<=32),by64=hit*int(b<=64),by128=hit*int(b<=128),area=hit*(limit+1-b)/limit,
          gen=b,inp=r['inp'],calc=tool,tool_right=tool*hit,text_right=(1-tool)*hit,parse=int(r['pred']is not None),
          finished=int(r['eos']),closed=hit*int(r['eos']))

def inspect(d,partial=False):
    cfg=read(d/'args.json')
    data=path(cfg['split'],'tasks')
    keys=list(read(data))[cfg['start']:cfg['end']]
    answers=read(path(cfg['split'],'keys'))
    info={k:cfg[k]for k in ('student','source','mode','tag','epochs','seed','split')}
    if not partial:
        done=read(d/'complete.json')
        assert done['task_ids']==hashid(json.dumps(keys))
        assert done['questions']==sha(data)
        for f,v in done['hashes'].items():assert sha(d/f)==v,(d,f)
        for k,v in read(d/'hashes.json').items():assert sha(d/'code'/k)==v
        if done['bank']is not None:
            bank=program_path(cfg['source'],cfg['mode'],cfg['policy_seed'],cfg['train'])
            assert sha(bank)==done['bank']
            rows=read(bank)['bank']
            assert set(keys).isdisjoint([r['uid']for r in rows])
        if cfg['epochs']:
            rng=np.random.default_rng(cfg['seed'])
            order=[rows[j]['uid']for epoch in range(cfg['epochs'])for j in rng.permutation(len(rows))]
            assert order==read(d/'order.json')
            assert np.isfinite(np.load(d/'loss.npy')).all()
            assert done['fit']['rows']==len(order)
    vals=[];seen=set()
    for line in (d/'solutions.jsonl').open():
        if partial and not line.endswith('\n'):continue
        r=json.loads(line)
        key=r['key']
        view=r['view']
        assert key in keys and view in cfg['views']
        assert (key,view)not in seen
        seen.add((key,view))
        vals.append(dict(**info,view=view,key=key,**values(r,answers[key],cfg['limit'])))
    if not partial:
        assert len(seen)==len(keys)*len(cfg['views'])
        for view,t in done['views'].items():
            sub=[r for r in vals if r['view']==view]
            assert all(t[k]==sum(r[k]for r in sub)for k in ('gen','inp')) and t['questions']==len(sub)
    return vals

KEYS=('cor','by32','by64','by128','area','gen','inp','calc','tool_right','text_right','parse','finished','closed')
def mean(rows):
    return {k:float(np.mean([a[k]for a in rows]))for k in KEYS}
def show(vals):
    agg=[]
    for name in sorted(set(r['view']for r in vals)):
        arr=[x for x in vals if x['view']==name]
        info={k:arr[0][k]for k in ('student','source','mode','tag','epochs','seed','split','view')}
        z=mean(arr)
        agg.append(dict(**info,n=len(arr),**z))
        print(*[info[k]for k in ('student','source','mode','tag','view')],len(arr),*(round(z[k],4)for k in ('cor','by64','area','gen','calc','tool_right','parse')))
    return agg
def contrasts(groups,seed=250):
    pairs=[]
    rng=np.random.default_rng(seed)
    ids=sorted(groups)
    ns=set()
    for i,tag in enumerate(ids):
        study=groups[tag]
        keys=sorted(study)
        n=len(keys)
        x=np.array([[study[u][k]for k in KEYS]for u in keys])
        for other in ids[:i]:
            if set(keys)!=set(groups[other]):continue
            y=np.array([[groups[other][u][k]for k in KEYS]for u in keys])
            if n not in ns:
                weights=rng.multinomial(n,np.ones(n)/n,size=5000)
                ns={n}
            delta=x-y
            low,high=np.quantile(weights@delta/n,[.025,.975],axis=0)
            for j,k in enumerate(KEYS):
                a,b,c=delta[:,j].mean(),low[j],high[j]
                for p,q,d,l,h in [(tag,other,a,b,c),(other,tag,-a,-c,-b)]:
                    pairs.append(dict(target=p,ref=q,n=n,metric=k,mean=d,lo=l,hi=h))
    return pairs

def collect(tag,partial=False,selectors=None):
    job=[];table=[];summary=[];cells=defaultdict(dict)
    for d in sorted((ROOT/'runs').glob('student250_*')):
        if not (d/'args.json').is_file():continue
        cfg=read(d/'args.json')
        if cfg['tag']not in (tag,'b'+tag):continue
        if selectors and d.name.split('_')[-1]not in selectors:continue
        if not (d/'solutions.jsonl').exists():continue
        if not partial and not (d/'complete.json').exists():continue
        v=inspect(d,partial)
        table.extend(v);summary.extend(show(v))
        for r in v:
            name='/'.join(str(r[k])for k in ('student','source','mode','tag','view'))
            assert r['key']not in cells[name]
            cells[name][r['key']]=r
        if not partial:
            info=read(d/'complete.json')
            row=dict(job=d.name.split('_')[-1],**{k:cfg[k]for k in ('student','source','mode','tag','epochs','seed','split')})
            for k in ('rows','targets','tokens','padded','steps','wall','trainable','order'):row[k]=info['fit'].get(k)
            row.update(elapsed=info['elapsed'],gpu=info['gpu'],vram=info['vram'])
            job.append(row)
    if not partial:
        assert job
        for t,items in [('jobs',job),('all',table),('summary',summary),('pairs',contrasts(cells))]:
            if items:csvout(OUT/f'student250_{tag}_{t}.csv',items)
if __name__=='__main__':collect(sys.argv[1],'partial'in sys.argv)

