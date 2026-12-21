"""342. Paired dev comparisons after independent validation of the stream."""
from graphslate import ROOT,OUT,load,sha,read,AREACODES
from graph_engine import boards,references
from graphonestats import world
from structstats import score
from factor307 import read as csvread,write
from shop_summary import boot
import numpy as np,sys
def grade(m,a,t):
    name=f'proper342_{m}_{a}_{t}'
    d,=[d for d in (ROOT/'runs').glob(name+'_*')if(d/'score_check.json').exists()]
    assert read(d/'score_check.json')==dict(code=sha(ROOT/'src'/'properfit.py'),verified=sha(d/'verified.json'))
    v=read(d/'verified.json')
    assert v['source']==sha(d/'complete.json') and v['code']==sha(ROOT/'src'/'structcheck.py')
    cfg=read(d/'complete.json')
    z,T=load(m,a);Y,g,n=world(z,'dev');area=AREACODES[a];ref=references(area,'dev',boards(area,'dev'))
    prev=csvread(OUT/f'fit336_{m}_{a}_all_cases.csv')
    assert [r['uid']for r in prev]==list(ref)
    vals={k:np.array([float(r[k])for r in prev])for k in ('full','soft','wide','hit')}
    from structstats import predictions
    old={k:p for k,p,r,meta,path in predictions(m,a,'first')}
    tab=[]
    for k,r in cfg['cases'].items():
        f=d/(k+'_plandev.json')
        assert sha(f)==r['dev']
        p=read(f)
        y,nodes,edges=score(ref,p);vals[k]=y
        trial=v['stats'][k]['phases']
        def total(key):return sum(x[key]for x in trial)
        count=total('size')
        assert count==len(z['train'])
        tab.append(dict(m=m,a=a,key=k,success=y.mean(),wins=int(y.sum()),nodes=nodes.mean(),edge=edges.mean(),
            train=count,hits=total('hits'),rate=total('hits')/count,nll=total('nll')/count,brier=total('brier')/count,
            expected=total('expected')/count,wall=r['wall'],changed=sum(p[u]!=old['full'][u]for u in p)))
        print(m,a,k,round(100*y.mean(),3),total('hits'),tab[-1]['changed'],flush=True)
    eff={k+'-vs-'+t:vals[k]-vals[t]for k in ('full','hit','brier')for t in vals if t!=k}
    groups=boot(eff,g)
    inputs=[dict(uid=u,group=g[i],tools=n[i],**{k:w[i]for k,w in vals.items()})for i,u in enumerate(z['dev'])]
    for key,table in [('cases',inputs),('summary',tab),('groups',groups)]:
        p=OUT/(name+'_'+key+'.csv');assert not p.exists()
        write(p,table)
if __name__=='__main__':
    for k in sys.argv[1:]:grade(*k,'v1')
