"""Read immutable score tables after training and evaluate in fresh rooms."""
from skill_experience import *
import argparse

def select(n,m,s,mode):
    matches=sorted((ROOT/'runs').glob(f'skills_w{n}_{m}_{s}_{mode}_*/complete.json'))
    assert len(matches)==1,matches
    dst=matches[0].parent
    z=load(matches[0]);env=load(dst/'environment.json')
    assert (z['n'],z['model'],z['seed'],z['mode'])==(n,m,s,mode)
    assert z['batch']==16 and z['steps']==40 and z['lr']==.00003
    assert z['log']==sha(logname(n,s,m))
    assert env['target']=='full'and env['rank']==8 and z['adapter']==sha(dst/'adapter/adapter_model.safetensors')
    assert all(h==sha(dst/'code'/key) for key,h in load(dst/'hashes.json').items())
    assert z['zero']==sha(dst/'zero.npy')
    assert abs(z['gap']-np.max(np.abs(raw_prior(m)-np.load(dst/'zero.npy'))))<1e-6
    return dst,z
def policy(dst,z,step):
    file=dst/f'step{step}.npy'
    assert sha(file)==z['history'][str(step)]['sha']
    raw=np.load(file)
    assert raw.shape==(3,T,L)and np.isfinite(raw).all()
    return raw.mean(0)
def screen(univ,n,m,s):
    train,test=split(univ,s)
    log=interact(train,prior(m),s)
    assert log==read_traces(logname(n,s,m))
    x=table(*memory(log))
    def variants():
        yield 'base',0,'',prior(m)
        for mode in modes:
            dst,z=select(n,m,s,mode)
            for step in (12,40):
                yield mode,step,dst.name,policy(dst,z,step)
    out=[];data=[]
    for mode,step,file,w in variants():
        for mem,b in [('none',w),('table',x+norm(w))]:
            ep=interact(test,b,s)
            for k in ('any','fresh','assigned'):
                batch=[e for e in ep if k=='any' or new_target(e.task.name,s)==(k=='fresh')]
                results=dict(model=m,seed=s,mode=mode,step=step,memory=mem,target=k,**summary(batch),folder=file)
                out.append(results)
                if mem=='none' and k in ('any','fresh'):
                    print(m,s,mode,step,k,len(batch),*(round(results[key],3)for key in ('first','success','loss')))
            for o,e in zip(test,ep):
                data.append(dict(model=m,seed=s,mode=mode,step=step,memory=mem,scene=o.scene,index=o.index,
                 fresh=int(new_target(e.task.name,s)),first=int(e.trace[0].hit),success=int(e.success),cost=e.cost))
    return out,data
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=512)
    p.add_argument('--seeds',nargs='+',type=int,default=[228])
    p.add_argument('--models',nargs='+',default=['olmo1','olmo7'])
    a=p.parse_args()
    u=rooms(a.n or None)
    out=[];data=[]
    for seed in a.seeds:
        for m in a.models:
            x,y=screen(u,a.n,m,seed)
            out.extend(x);data.extend(y)
    tag=str(a.n)+'_'+str(a.seeds[0])
    dumpcsv(DST/f'weights{tag}.csv',out)
    dumpcsv(DST/f'weights_games{tag}.csv',data)
