"""333. Grade sealed graph decisions, explicitly separating coverage from choosing a passing proposal."""
from graphslate import load,ROOT,OUT,read,write,sha,AREACODES,K
from graph_engine import boards,references
from shop_summary import boot
from factor307 import write as table
import time,sys,numpy as np
def world(b,split):
    area=AREACODES[b['b']];tasks=boards(area,split);ref=references(area,split,tasks)
    ids=b['train'if split=='stream'else split]
    assert ids==list(ref)
    y=np.zeros((len(ids),K))
    groups=[];gates=[]
    for i,u in enumerate(ids):
        q=ref[u]
        pos={*q['nodes'],*q['links']}
        for j,(names,edges)in enumerate(b['actions'][u]):
            y[i,j]=float(set(map(tuple,names+edges))==pos)
        groups.append(q['group'])
        gates.append(tasks[u].n)
    assert y.sum(1).max()<=1.
    return y,np.array(groups),np.array(gates)
def find(m,a):
    d,=[r for r in (ROOT/'runs').glob(f'graphone333_{m}_{a}_*')if(r/'review.json').exists()]
    v=read(d/'review.json')
    assert v['done']==sha(d/'complete.json')and v['check']==sha(ROOT/'src'/'graphoneaudit.py')
    z=read(d/'complete.json')
    f=d/'decisions.npz'
    assert z['files']['decisions']==sha(f)
    with np.load(f,allow_pickle=False)as x:return z,dict(x.items())
def run(m,a):
    z,p=find(m,a)
    b,D=load(m,a)
    y,g,n=world(b,'dev')
    train,g0,t=world(b,'stream')
    assert not set(g0)&set(g)
    print('coverage',m,a,len(train),train.sum(),len(y),y.sum(),len(set(g)),flush=True)
    v={};data=[];near={}
    for k,action in p.items():
        fam=k.split('_')[0]
        if fam=='prior':fam='joint'
        res=z['results'][fam]
        base=p[fam+'_all']
        ok=y[np.arange(len(y)),action].reshape(-1,len(y))
        acc=ok.mean(1)
        exact=np.mean(action==base)
        info=res['reports'].get(k)
        if info is None:info=res['reports'][fam+'_all'] if k!='prior'else dict(hits=[0],excess=[0.])
        cost=0 if k=='prior'else (int(D['counts'][:len(train)].sum())if (k.endswith('_all')or'_drop_'in k)else len(train))
        excess=np.mean(info['excess'])
        row=dict(m=m,a=a,cell=k,n=len(y),sets=len(set(g)),attempts=len(ok),coverage=y.sum()/len(y),
            match=np.mean(action==base),value=ok.mean(),conditional=ok.sum()/len(ok)/y.sum(),sd=acc.std(),mcse=acc.std()/np.sqrt(len(acc)),
            two=ok[:,n==2].mean(),large=ok[:,n>=3].mean(),cost=cost,positive=np.mean(info['hits']),regret=excess,
            worst=res['upper']if k.endswith('_unique')else (res['midpoint']if k.endswith('_rect')else 0.))
        v[k]=ok.mean(0);data.append(row)
        if k.startswith('joint_')or k.endswith('_unique')or k in ('prior','rm_all','rule_all','raw_all','wr_all','strong_all'):
            print('%s%s %-19s %.3f (%.3f) agree %.3f hits %.1f cost %.0f/%.0f'%(m,a,k,100*ok.mean(),100*acc.std(),exact, row['positive'],excess,row['worst']),flush=True)
    pairs={}
    for k in ('joint_unique','joint_all','joint_prior','joint_priorcenter','strong_unique'):
        for q in ('prior','joint_all','joint_prior','joint_priorpos','joint_unimid','joint_uniquezero','joint_positive','joint_rect','joint_uniformcenter','rule_unique','rm_unique','raw_unique','wr_unique','strong_unique','equal_unique','zero_unique','weak_unique'):
            if k!=q:pairs[k+'-vs-'+q]=v[k]-v[q]
    for k in ('joint','rm','rule','wr','raw','equal','strong','weak','zero'):
        for q in ('positive','unimid','prior','rect'):
            p=k+'_unique';r=k+'_'+q
            pairs[p+'-vs-'+r]=v[p]-v[r]
    for k,rows in [('stats',data),('groups',boot(pairs,g))]:
        f=OUT/f'graphone333_{m}_{a}_{k}.csv';assert not f.exists()
        table(f,rows)
    print('graded',m,a,len(data),len(pairs),flush=True)
if __name__=='__main__':run(*sys.argv[1:])

