"""329. Recover public neural readout features in the same order as 276. Public menus only."""
from graph_engine import AREACODES,ROOT,load,queries,totals,completed,verify,checked,paths,sha,read,np
from types import SimpleNamespace
import sys,os,time,hashlib,json
def code():
    return [ROOT/'src'/k for k in ['graphbasis.py','skill_prior.py','graph_prior.py','graph_public.py',
                   'graph_split.py','graph_engine.py','solver_data.py','graph_tasks.py','lmcore.py']]+[ROOT/'notes/329_plan_pre.md']
def stem(m,b,i):return 'graphbasis329_'+m+'_'+b+'_'+str(i)
def parts(m,b):
    return range(totals('olmo'+m,AREACODES[b]))
def instruments(m,b,i):
    model='olmo'+m;area=AREACODES[b];total=totals(model,area)
    prior=checked(model,area,i,total)
    p=completed(f'graph276_{model}_{b}_{i}of{total}')
    args=read(p/'args.json')
    assert args['batch']==64
    x=load(area)
    assert list(prior)==list(x)[i::total]
    obs=np.concatenate([v.ravel()for v in prior.values()])
    txt=[t for k in prior for t in queries(area,x[k])]
    assert len(txt)==len(obs)
    return p,obs,txt,prior
def signature(txt):return hashlib.sha256(b'\0'.join(s.encode()for s in txt)).hexdigest()
def run(m,b,s):
    from skill_prior import get_reader
    from lmcore import make_run,meta,now
    import torch
    tic=now()
    r=None
    for ch in s:
        t=now();i=int(ch)
        assert i in parts(m,b)
        p,obs,txt,prior=instruments(m,b,i)
        dst=make_run(stem(m,b,i),SimpleNamespace(m=m,b=b,i=i),code())
        if r is None:
            r=get_reader('olmo'+m,276,dst)
        r.reset()
        order=np.argsort(list(map(len,txt)),kind='stable')
        r.check_suffix(txt[::369])
        gap=r.verify(r.encode(txt[:2]))
        out=np.empty((len(order),r.net.config.hidden_size),np.float32)
        saved=np.empty(len(obs),np.float32)
        with torch.inference_mode():
            r.net.eval()
            for u in range(0,len(order),4096):
                keys=order[u:u+4096];n=64 if len(txt[keys[-1]])<=1200 else 32
                vh=[];vz=[]
                for j in range(0,len(keys),n):
                    z=r.hidden(r.encode([txt[k]for k in keys[j:j+n]]))
                    v=torch.nn.functional.linear(z,r.weights)
                    vh.append(z);vz.append(v[:,1]-v[:,0])
                out[keys]=torch.cat(vh).cpu().numpy();saved[keys]=torch.cat(vz).cpu().numpy()
                print('pass',m,b,i,u+len(keys),float(np.max(np.abs(saved[keys]-obs[keys]))),round(now()-t,2),flush=True)
        delta=float(abs(saved-obs).max())
        assert np.isfinite(out).all() and delta==0.,(m,b,i,delta)
        np.save(dst/'H.npy',out)
        np.save(dst/'W.npy',r.weights.detach().cpu().numpy())
        data=dict(source=p.name,count=len(txt),sig=signature(txt),model=sha(ROOT/'env'/('olmo'+m+'.json')),
          keys=list(prior),rawgap=gap,delta=delta,cost=dict(r.counts),width=out.shape[-1],elapsed=now()-t,files={f:sha(dst/f)for f in ('H.npy','W.npy')})
        assert not r.counts['steps']and not r.counts['train']
        meta(dst/'done.json',data)
        print('complete',dst.name,len(txt),round(now()-t,3),round(now()-tic,3),flush=True)
        del out,txt
def record(m,b,i):
    d=completed(stem(m,b,i))
    verify(d,[p.name for p in code()if p.suffix=='.py'])
    v=read(d/'done.json')
    assert v['model']==sha(ROOT/'env'/('olmo'+m+'.json')) and v['delta']==0.
    for k,z in v['files'].items():assert z==sha(d/k)
    return d,v,np.load(d/'H.npy',mmap_mode='r'),np.load(d/'W.npy')
def audit(m,b,s):
    for ch in s:
        i=int(ch);d,v,x,w=record(m,b,i)
        p,y,txt,prior=instruments(m,b,i)
        assert p.name==v['source']and signature(txt)==v['sig']and v['keys']==[list(k)for k in prior]
        assert x.shape==(len(y),w.shape[1])and np.isfinite(x).all()
        z=w[1].astype(float)-w[0].astype(float)
        err=max(float(np.max(abs(x[j:j+1024].astype(float)@z-y[j:j+1024])))for j in range(0,len(x),1024))
        assert err<.001
        f=d/'review.json';assert not f.exists()
        f.write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],done=sha(d/'done.json'),maxgap=err,
                            model=m,area=b,shard=i)))
        print('verified',d.name,err,sha(f),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':
        for v in sys.argv[2:]:audit(*v.split(','))
    else:run(*sys.argv[1:])

