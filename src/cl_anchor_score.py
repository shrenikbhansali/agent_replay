"""Verify the two-call training targets with separately withheld keys and effect sizes."""
from cl_anchor import *
from cl_transport_score import parent,gold
from cl_address import load
from cl_delta_report import save,grouped,DEST

def extra(ds,m,s):
    items=list(ROOT.glob(f'runs/anchorlog_{ds}_{m}_{s}_*/complete.json'))
    assert len(items)==1,(ds,m,s,items)
    prev=items[0].parent;d=load(items[0])
    assert d['hashes']['targets']==sha(prev/'targets.npz')
    assert d['hashes']['diagnostics']==sha(prev/'diagnostics.npz')
    assert sha(prev/'code/cl_anchor.py')==sha(ROOT/'src/cl_anchor.py')
    return prev,d
def score(ds,m,s):
    prev,d=parent(ds,m,s)
    x,a=extra(ds,m,s)
    assert a['teacher_hash']==sha(prev/'complete.json')
    assert sha(prev/'teacher.npz')==d['hashes']['teacher']
    assert (d['log'],d['board'])==(a['log'],a['board'])
    hist,rows=schedule(ds,s)
    assert (fp(hist),fp(rows))==(d['log'],d['board'])
    with np.load(prev/'teacher.npz')as data:
        obs=data['cyclic'][:,0];blank=data['blank']
    with np.load(x/'diagnostics.npz')as t:log=dict(t)
    out,info=evaluate_targets(rows,hist,log['unanimous'],obs,blank)
    with np.load(x/'targets.npz')as z:assert all(np.allclose(z[k],t,atol=1e-9) for k,t in out.items())
    assert all(np.allclose(log[k],t,atol=1e-9)for k,t in info.items())
    y,base,slot=gold(ds,s,hist,rows)
    with np.load(prev/'targets.npz')as z:out.update(dict(z))
    nll=info['violation']
    valid=info['valid']
    samples=[]
    for part,i in [('all',valid),('flip',y!=base),('unrelated',(slot<0)&valid),('confirm',(slot>=0)&(base==y))]:
        for method,v in out.items():
            target=np.eye(3)[y[i]]
            dis=0.5*abs(v[i]-target).sum(1)
            win=v[i].argmax(-1)==y[i]
            samples.append(dict(ds=ds,model=m,seed=s,group=part,method=method,n=int(i.sum()),tv=dis.mean(),
                         accuracy=win.mean(),brier=((v[i]-target)**2).sum(1).mean(),violation=nll[i].mean(),
                         over01=(nll[i]>.1).mean(),over05=(nll[i]>.5).mean(),wrong_high=((~win)&(v[i].max(1)>.9)).mean()))
    return samples,dict(ds=ds,model=m,seed=s,old=prev.name,query=x.name,seconds=a['extra_s'],tokens=a['extra']['tokens'],
                          logged=a['total_s'],peak=a['peak_mib'],cycle_tokens=d['queries']['cyclic']['tokens'])
def collect(m='olmo1'):
    dest=DEST/('anchor_'+m)
    data=[];stats=[]
    for d in DSETS:
        for s in SEEDS:
            q,t=score(d,m,s);data.extend(q);stats.append(t)
    av=list(grouped(data,['ds','model','group','method'],['tv','accuracy','brier','violation','over01','over05','wrong_high'],True))
    for name,rows in [('target_means',av),('targets',data),('read',stats)]:save(dest/f'{name}.csv',rows)
    for v in av:
        if v['group']=='all':print(v['ds'],v['method'],*(round(v[k],3)for k in ['tv','accuracy','brier','violation','over01']))
    print('ok',len(stats))
if __name__=='__main__':collect()
