"""Development comparison of search priors and nonparametric memory."""
import argparse
from skill_search import *
def controls(log,z):
    yield 'random',np.zeros_like(z)
    yield 'prior',z
    yield 'desk',np.array([[int(l in ('countertop','desk'))for l in locations]]*T)
    for kind,n in (('task',1),('task',8),('all',1),('incidental',1)):
        p,v=memory(log,kind,n)
        t=table(p,v)
        key=kind+('8'if n>1 else '')
        yield key,t
        yield key+'+prior',t+norm(z)
        if kind=='all':
            x=(1+p.sum(0))/(1+v[0])
            yield 'popular',np.repeat(x[None,:],T,axis=0)
            yield 'popular+prior',np.log(x)[None,:]+norm(z)
            yield 'pos',p
            yield 'pos+prior',np.log1p(p)+norm(z)

def run(m,univ,seed):
    tr,te=split(univ,seed)
    z=prior(m)
    log=interact(tr,z,seed)
    p,v=memory(log)
    print(m,seed,'source',len(tr),len(set(o.scene for o in tr)),'test',len(te),len(set(o.scene for o in te)), 'inspections',v[0].sum(),'hits',sum(e.success for e in log),'all_pos',p.sum(),'observed_types',(p.sum(1)>0).sum(),'assigned',len(set(o.task.name for o in tr)))
    out=[]
    for ctrl,x in controls(log,z):
        ep=interact(te,x,seed)
        for key in ('any','fresh','assigned'):
            u=[e for e in ep if key=='any'or new_target(e.task.name,seed)==(key=='fresh')]
            if len(u):out.append(dict(model=m,seed=seed,control=ctrl,target=key,**summary(u)))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=512)
    p.add_argument('--seeds',nargs='+',type=int,default=[228])
    a=p.parse_args()
    u=rooms(a.n or None)
    print('Parsed',len(u),'scenes',len({x.scene for x in u}),'targets',len({x.task.name for x in u}))
    out=[]
    for s in a.seeds:
        for m in ('olmo1','olmo7','olmo13'):
            z=run(m,u,s)
            out.extend(z)
            for r in z:
                if r['target'] in ('any','fresh') and r['control'] in ('task+prior','prior','all+prior','random','desk','all','popular','pos+prior'):
                    print(r['target'],r['control'],r['n'],round(r['success'],4),round(r['loss'],3))
    dumpcsv(DST/f'screen{a.n}_{a.seeds[0]}.csv',out)
