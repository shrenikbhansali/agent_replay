"""Transfer the paired access intervention to experiences, with and without a name inventory."""
import sqlite3,os,sys,collections,itertools
from pathlib import Path
import placement729 as contrast
import value741 as estimator
from value741 import router,src,hx,sha,put,load,np,write,ROOT
from grade712 import test,tape,check
PLAN=ROOT/'notes/742_pre.md'
OUT=ROOT/'results/program/744'
def extract(m,arms):
    estimator.ensure(m,arms)
    test()
    truth=tape()
    labels={v:src.design.assignments(v)for v in arms}
    reference=src.design.assignments('X1')
    rows={'bare':[],'menu':[]}
    fixed={};receipts={};fees=[]
    names=src.old.state(3)[0];seen={src.call(q)for q in src.old.state(3)[1]}
    for v in arms:
        a=src.config(m,'0',v)
        _,records,z,proof=router.read(a)
        receipts[v]=proof
        for i,bill in enumerate(z['bills']):
            b=bill['train'];q=bill['ask']
            assert b['Rnew']*2==b['new']and b['Rold']*2==b['old']
            data={k:b[k]for k in ('labels','n','old','new','Rnew','Rold','history','order','steps','outputs','capacity')}
            data.update({k:q[k]for k in ('index','data','distinct','inputs')})
            assert fixed.setdefault(i,data)==data
            fees.append(dict(weight=v,**{k:x for k,x in b.items()if type(x)==int}))
        record=records[-1]
        for k,g in truth.items():
            name=g['action'];api=hx(name);t=g['at']
            row=reference.get(api);pair=row['pair']if row else -1
            code=labels[v].get(api,{}).get('sign',0)
            assert (pair==-1)==(code==0)
            if pair>=0:assert row['stage']==t and labels[v][api]['pair']==pair
            for prv,on,off in [('bare','R','D'),('menu','L','F')]:
                for view,c in [('full',on),('blank',off)]:
                    y=record['proposals'][record['routes'][k][c]]
                    answer,gains=check(y,g)
                    rows[prv].append(dict(model=m,policy=v,key=k,api=api,at=t,pair=pair,assignment=code,view=view,
                        seen=int(src.call(g)in seen),empty=int(not g['args']),joint=gains['joint'],method=gains['method'],
                        arguments=gains['arguments'],valid=gains['valid'],declared=int(answer in names),tokens=y['outputs'],
                        inputs=y['inputs'],copies=int(y['text'].strip()in seen)))
    assert all(len(r)==1600*len(arms)for r in rows.values())
    return rows,receipts,fees
def run(m,n):
    arms=list(src.design.PAIRED[:2*int(n)])
    assert n in ('1','3')and len(arms)==2*int(n)
    rows,proofs,fees=extract(m,arms)
    tables={'fees':fees}
    for name,data in rows.items():
        effects,pairs,cells=contrast.causal(m,arms,data)
        assert effects and pairs and cells
        tables.update({name+'_'+k:v for k,v in dict(contrasts=effects,pairs=pairs,cells=cells,cases=data).items()})
    d=OUT/m/n;d.mkdir(parents=True,exist_ok=False)
    files={k:write(d/(k+'.csv'),r)for k,r in tables.items()}
    pins=router.pins()
    for f in (Path(__file__),Path(contrast.__file__),PLAN):pins[f.name]=sha(f)
    print('verified',put(d/'checked.json',dict(proofs=proofs,code=pins,files=files,job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
