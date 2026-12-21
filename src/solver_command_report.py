"""Verify command-writer jobs and obtain paired estimates, including stricter executable-only scores."""
import json,itertools,re,sys
from collections import defaultdict
import numpy as np
from solver_compile import file,decompose,program
from solver_chat import readout2
from solver_tools import calculator
from solver_report import csvout
from solver_data import ROOT,OUT,path,read,sha,hashid
from solver_grade import values,KEYS
EXTRA=('executable','program','good_program','live','good_live','both','large')
FEATURES=KEYS+EXTRA

def mark(r,q,target,limit):
    d=values(r,target,limit)
    ok=int(bool(d['cor']))
    worked=int(r['pred']is not None)
    if worked:
        assert str(calculator(r['response']))==r['pred']
        try:c=decompose(r['response'],q)
        except (ValueError,SyntaxError,ZeroDivisionError,KeyError,OverflowError):c=None
    else:c=None
    valid=int(c is not None)
    live=int(c is not None and len(c['slots'])>0)
    both=int(c is not None and len(c['slots'])>=2)
    d.update(executable=worked,program=valid,good_program=ok*valid,live=live,good_live=ok*live,both=ok*both,
          large=int(r['pred'] is not None and len(r['pred'])>14))
    return d
def check(folder,partial=False):
    a=read(folder/'args.json')
    f=path(a['split'],'tasks')
    qs=read(f)
    keys=list(qs)[a['start']:a['end']]
    answers=read(path(a['split'],'keys'))
    src=file(a['source'],a['mode'],a['policy_seed'],a['train'])
    bank=read(src)['bank']
    if a['take']:bank=sorted(bank,key=lambda b:hashid(f"cut/{a['seed']}/"+b['uid']))[:a['take']]
    info={k:a[k]for k in ('student','source','mode','seed','tag','split','take','steps','limit')}
    info['examples']=len(bank)
    job=dict(job=folder.name.split('_')[-1],**info)
    if not partial:
        d=read(folder/'complete.json')
        assert sha(f)==d['questions']and d['bank']==sha(src)
        assert d['model']==read(ROOT/'env'/f"{a['student']}.json")['revision']
        assert all(v==sha(folder/k)for k,v in d['hashes'].items())
        assert all(v==sha(folder/'code'/k)for k,v in read(folder/'hashes.json').items())
        assert set(keys).isdisjoint(x['uid']for x in bank)
        if a['steps']:
            order=np.random.default_rng(a['seed']).integers(len(bank),size=a['steps']*a['bs'])
            seen=read(folder/'order.json')
            assert [bank[j]['uid']for j in order]==seen
            assert len(set(seen))==d['fit']['distinct']
            loss=np.load(folder/'loss.npy')
            assert np.isfinite(loss).all()and len(loss)==a['steps']
            job.update(**{k:d['fit'][k]for k in ['distinct','tokens','padded','targets','rows']})
        job.update(elapsed=d['elapsed'],gpu=d['gpu'],mem=d['vram'])
    rows=defaultdict(dict)
    for line in (folder/'solutions.jsonl').open():
        if partial and not line.endswith('\n'):continue
        r=json.loads(line);k=r['key'];v=r['view']
        assert k in keys and k not in rows[v] and r['role']=='calc'
        rows[v][k]=mark(r,qs[k],answers[k],a['limit'])
    if not partial:
        assert set(d['views'])==set(rows)
        for v,z in rows.items():
            assert set(z)==set(keys)
            assert d['views'][v]['gen']==sum(r['gen']for r in z.values())
            assert d['views'][v]['inp']==sum(r['inp']for r in z.values())
    return job,info,rows
def summary(keys):
    return dict(n=len(keys),**{k:np.mean([v[k]for v in keys.values()])for k in FEATURES})
def contrasts(table):
    aud=[]
    for cond,cells in table.items():
        student,teacher,seed,view=cond
        ids=sorted(cells)
        rng=np.random.default_rng(seed)
        n=len(cells[ids[0]])
        weights=rng.multinomial(n,np.ones(n)/n,5000)
        for u,v in itertools.combinations(ids,2):
            keys=sorted(cells[u])
            assert set(cells[v])==set(keys)
            values=np.array([[cells[u][j][k]-cells[v][j][k]for k in FEATURES]for j in keys])
            quant=np.quantile(weights@values/n,[.025,.975],axis=0)
            for j,k in enumerate(FEATURES):
                y=values[:,j]
                a,b,c=y.mean(),quant[0,j],quant[1,j]
                for p,q,t,lo,hi in [(u,v,a,b,c),(v,u,-a,-c,-b)]:
                    aud.append(dict(student=student,source=teacher,seed=seed,view=view,mode=p,ref=q,metric=k,
                             n=n,delta=t,lo=lo,hi=hi,changed=(y!=0).sum()))
    return aud
def run(tag,partial=False):
    jobs=[];metrics=[];by=[];table=defaultdict(dict)
    for folder in sorted((ROOT/'runs').glob(f'command253_*_{tag}_*')):
        if not(folder/'solutions.jsonl').exists():continue
        if not partial and not(folder/'complete.json').is_file():continue
        job,info,rows=check(folder,partial);jobs.append(job)
        for v,d in rows.items():
            r=dict(**info,view=v,**summary(d));metrics.append(r)
            print(*(r[k]for k in ('student','source','mode','seed','examples','view','n')),
                  *(round(r[k],4)for k in ['cor','closed','by32','gen','good_program','parse','both']))
            for q,w in d.items():by.append(dict(**info,view=v,uid=q,**w))
            cells=table[r['student'],r['source'],r['seed'],v]
            a=r['mode']+('limit'+str(r['take'])if r['take']else '')
            assert a not in cells
            cells[a]=d
    if partial:return
    assert jobs
    for name,rows in [('by',by),('summary',metrics),('jobs',jobs),('contrasts',contrasts(table))]:
        if rows:csvout(OUT/f'command253_{tag}_{name}.csv',rows)
    print('verified',len(jobs),len(metrics),len(by))
if __name__=='__main__':run(sys.argv[1],'partial'in sys.argv)

