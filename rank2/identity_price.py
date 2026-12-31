"""Fixed-share assignment, loss decomposition, and held-out price certificates."""
import json,os,sys
from pathlib import Path
import numpy as np
from rank2.identity_verify import Shared,proof,TARGET,SEED
from rank2.identity_assess import strata,lower
from rank2.identity_fit import order_digest
from rank2.identity_data import read,ROOT,LOCK,SOURCES,DIR,sha
from rank2.flow_price import solve
from rank2.flow_rows import solve as per_row
from rank2.flow import MenuFlow
from rank2.mt_eval import rank_matrix,top
from rank2.mt_inference import interval
from rank2.menu import weights,primary
from rank2.decision import save
PLAN=ROOT/'prereg/rank2_identity_controls.md'
RESULTS=DIR/'identity_assess.json'
RULES=['Pair','Full','PairOffset','Borda']
SIZES=['T','2','4','8']

def priced(y,w,k,p):
    n,t=y.shape
    # Full menus retain the original historical-price solver. For smaller
    # menus use an equivalent LP with an independent master per row.
    a=(solve if k==t else per_row)(y,w,k,p)
    q=w@p
    mass=rank_matrix(t)[k-1]
    v=np.array(a['price'])
    u=(np.sort(y-v,axis=1)[:,::-1]@mass)+p@v
    assert abs(w@u-a['upper'])<1.e-9
    assert abs(w@(y*p).sum(1)-a['grade'])<1.e-9
    assert abs(w@y@q-a['mix'])<1.e-9
    assert abs(a['flow']-a['upper'])<1.e-6 and a['residual']<1.e-7
    if k==t:
        # Ordinary transportation with one variable per slot, distinct from
        # the ranking column generator used for the four widths.
        direct=MenuFlow(y,w,k).solve(q)
        assert abs(direct['flow']-a['upper'])<1.e-6
        a['direct']=dict(flow=direct['flow'],residual=direct['residual'])
    return a

def certificate(a,b,p,j,h,view,assessment):
    y=100*a.y
    t=len(a.systems)
    train=top(a.scores[:,:,[j]])[:,:,0]
    z=priced(y,a.w,t,train)
    v=np.array(z['price'])
    u=(100*b.y-v).max(1)+p@v-100*b.y[:,h]
    bound=view.reduce(u)
    assert bound.value>=assessment['upper']-assessment['history']-1.e-7
    sides={str(k):float(-lower(-bound.draw,.05/k)) for k in (1,30,60)}
    # Family of 60 = both policies by all panels. Count even identical choices.
    return dict(train=z,estimate=float(bound.value),ci=interval(bound.draw),upper=sides)

def panel(a,b,z,r,base):
    assert a.desc()==z['history'] and b.desc()==r['assessment']
    v=base.view(b,b.w)
    s,_=primary(a.scores,a.y,b.scores,a.w,z['choices'])
    assert {k:order_digest(x) for k,x in s.items()}==z['orders']
    widths=r['ks']
    y=b.y*100
    prob=weights(np.stack([s[n] for n in RULES],axis=2),widths)
    done={};out={}
    for i,n in enumerate(RULES):
        def value(field,tag,index):
            return r['widths'][field][r['rules'].index(tag)][index]
        out[n]={}
        for size in SIZES:
            k=widths[-1] if size=='T' else int(size)
            j=widths.index(k)
            p=prob[:,:,i,j]
            token=k,p.tobytes()
            if token not in done:
                done[token]=priced(y,b.w,k,p)
            d=done[token].copy()
            assert abs(value('grade',n,j)-d['grade'])<1.e-9
            assert abs(value('mix',n,j)-d['mix'])<1.e-9
            assert abs(value('grade','Hindsight',j)-d['oracle'])<1.e-9
            d.update(history=value('grade','History',j),share_loss=d['oracle']-d['upper'],
                     targeting_loss=d['upper']-d['grade'])
            d['needed']=d['history']-d['upper']
            assert min(d['share_loss'],d['targeting_loss'])>-1.e-6
            assert abs(d['share_loss']+d['targeting_loss']+d['grade']-d['oracle'])<1.e-8
            if size=='T' and n in RULES[:2]:
                d['certificate']=certificate(a,b,p,z['choices'][n],z['system'],v,d)
            out[n][size]=d
        L=out[n]['T']['targeting_loss']
        t=widths[-1]
        for size in SIZES[1:]:
            k=int(size);c=t*(t-1)/(k*(k-1))
            assert L/c<=out[n][size]['targeting_loss']+2.e-6
    return dict(task=b.task,policies=out)

def summarize(parts,amount):
    w=np.array(list(amount.values()));w/=w.sum()
    out={}
    for n in RULES:
        out[n]={}
        for size in SIZES:
            m=[parts[k]['policies'][n][size] for k in amount]
            a={k:float(w@np.array([d[k] for d in m])) for k in (
                'history','grade','mix','oracle','upper','targeting_loss','share_loss','needed')}
            a['losing']=sum(d['grade']<d['history']-1.e-6 for d in m)
            a['impossible']=sum(d['needed']>1.e-6 for d in m)
            if size=='T' and n in RULES[:2]:
                v=[d['certificate'] for d in m]
                a['hist_price']=float(w@np.array([z['estimate'] for z in v]))
                a['detected']={}
                for family in ('1','30','60'):
                    ds=[d for d in m if d['certificate']['upper'][family]<0]
                    a['detected'][family]=dict(count=len(ds),false=sum(d['needed']<=1.e-6 for d in ds))
            out[n][size]=a
    return out

def assemble(parts):
    return {name:summarize(parts,x) for name,x in strata(parts).items()}
def files():
    return {f:sha(ROOT/'rank2'/f) for f in ('flow_price.py','flow.py','flow_rows.py','identity_price.py')}
def previous(meta):
    old=dict(meta['code'])
    old.pop('flow_rows.py')
    old['identity_price.py']='3684b5234766f5dd0efda3bbfe3420ee497e7fcb3ec91c568a86799819d3db4b'
    return dict(meta,code=old)

def run(mode,*jobs):
    proof()
    dest=Path(os.environ['RANK_PRIVATE'])
    job=os.environ['SLURM_JOB_ID']
    meta=dict(seed=SEED,main=sha(RESULTS),plan=sha(PLAN),code=files(),proof=sha(TARGET))
    panels=json.loads(RESULTS.read_text())['panels']
    results={}
    if mode in SOURCES:
        base=Shared()
        assert not jobs or (mode=='w26' and jobs==('8144332',))
        data=read(mode,True)
        choices=json.loads(LOCK[mode].read_text())['panels']
        assert len(data)==SOURCES[mode]
        for k,(a,b) in sorted(data.items()):
            if jobs and not results:
                block=ROOT/'.bench/rank2'/jobs[0]/'block1.json'
                snap=json.loads(block.read_text())
                assert snap['meta']==previous(meta) and snap['key']==k
                p=snap['result']
                assert all(set(row)==set(SIZES) for row in p['policies'].values())
                assert set(p['policies'])==set(RULES)
                print('reuse',jobs,k,sha(block))
            else:
                p=panel(a,b,choices[k],panels[k],base)
            results[k]=p
            save(dest/f'block{len(results)}.json',dict(key=k,result=p,meta=meta))
            print('PASS',k,flush=True)
        save(dest/f'price_{mode}.json',dict(job=job,source=mode,meta=meta,panels=results,reuse=list(jobs)))
    else:
        assert mode=='join' and len(jobs)==len(SOURCES)
        refs={}
        for src,j in zip(SOURCES,jobs):
            f=ROOT/'.bench/rank2'/j/f'price_{src}.json'
            rec=json.loads(f.read_text())
            assert rec['job']==j and rec['source']==src and rec['meta'] in (meta,previous(meta))
            assert len(rec['panels'])==SOURCES[src]
            results.update(rec['panels'])
            refs[src]=dict(job=j,digest=sha(f),code=rec['meta']['code'],reuse=rec.get('reuse',[]))
        assert set(results)==set(panels)
        save(dest/'identity_price.json',dict(job=job,panels=results,meta=meta,parts=refs,
                                           summary=assemble(results)))
    print('PASS',mode,len(results))
if __name__=='__main__':run(*sys.argv[1:])
