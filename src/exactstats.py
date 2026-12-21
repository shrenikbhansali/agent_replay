"""346. Effect of routing failure supervision when all modules can still learn on approvals."""
from pairstats import columns,verified
from structstats import score
from graphslate import OUT,ROOT,read,sha,load,AREACODES
from graph_engine import boards,references
from graphonestats import world
from factor307 import write
from shop_summary import boot
import numpy as np,sys

def grade(m,a,tag):
    label=f'exact346_{m}_{a}_{tag}'
    d,=[d for d in (ROOT/'runs').glob(label+'_*')if(d/'verified.json').exists()]
    v=read(d/'verified.json');cfg=read(d/'complete.json')
    assert v['src']==sha(d/'complete.json') and v['code']==sha(ROOT/'src'/'exactcheck.py')
    state,info=verified(m,a,'orig')
    z,T=load(m,a)
    Y,g,n=world(z,'dev')
    area=AREACODES[a];ref=references(area,'dev',boards(area,'dev'))
    cases=[];out={}
    first,=[u for u in (ROOT/'runs').glob(f'route341_{m}_{a}_v1_*')if(u/'verified.json').exists()]
    assert sha(first/'complete.json')==read(first/'verified.json')['src']
    other=read(first/'complete.json')
    assert cfg['origin']==other['origin']
    for row in ('hit','full'):
        c={};before={}
        for mask,plan in state[row].items():
            key=row+'_'+mask
            f=d/(key+'_plandev.json');assert sha(f)==cfg['cases'][key]['dev']
            policy=read(f)
            y,node,edge=score(ref,policy)
            c[mask]=y;before[mask]=score(ref,plan)[0]
            prev=first/(key+'_plandev.json')
            oldrow=other['cases'][key]
            assert sha(prev)==oldrow['dev']
            oldpolicy=read(prev)
            out[key+'_vs60']=y-score(ref,oldpolicy)[0]
            cases.append(dict(m=m,a=a,log=row,cell=mask,rate=y.mean(),nodes=node.mean(),edges=edge.mean(),wins=int(y.sum()),
              changed=sum(policy[k]!=oldpolicy[k]for k in policy),oldgrad=oldrow['gradient'],
                iterations=cfg['cases'][key]['steps'],lossdiff=cfg['cases'][key]['objective']-oldrow['objective'],
                original=before[mask].mean(),grad=cfg['cases'][key]['gradient'],**v['terms'][key]))
        # The 60-step replay must reproduce 337. This study measures endpoint change at 300 steps.
        for k in ['000','111']:assert np.array_equal(c[k]-out[row+'_'+k+'_vs60'],before[k])
        f=columns(c);old=columns(before)
        for key,val in c.items():
            f['cell_'+key]=val;f['vs_none_'+key]=val-c['000'];f['vs_all_'+key]=val-c['111']
        for part in 'wrm':
            u='shapley_'+part
            f['deploy_'+part]=old[u]
            f['difference_'+part]=f[u]-old[u]
        for k,x in f.items():out[row+'_'+k]=x
        print('cell',m,a,row,*[round(100.*c[k].mean(),2)for k in sorted(c)],'assignment',
              *[round(100.*f['shapley_'+k].mean(),2)for k in 'wrm'],flush=True)
    groups=boot(out,g)
    samples=[dict(uid=u,group=g[i],n=int(n[i]),**{k:v[i]for k,v in out.items()})for i,u in enumerate(z['dev'])]
    for k,x in [('cases',samples),('groups',groups),('summary',cases)]:
        p=OUT/(label+'_'+k+'.csv');assert not p.exists()
        write(p,x)
if __name__=='__main__':
    for x in sys.argv[1:]:grade(*x,'v1')
