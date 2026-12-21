"""Counterfactual probe score and search endpoint under the same evidence budgets."""
from skill_weights_report import select,policy
from skill_cross import *
import argparse

def read_cross(n,m,s,mode):
    files=sorted((ROOT/'runs').glob(f'skills_x{n}_{m}_{s}_{mode}_*/complete.json'))
    assert len(files)==1,files
    f=files[0].parent
    z=load(files[0])
    assert (z['n'],z['model'],z['seed'],z['mode'])==(n,m,s,mode)
    assert load(f/'environment.json')['target']=='full'
    assert z['log']==sha(logname(n,s,m)) and z['lr']==3e-5 and z['steps']==40
    assert z['score']==sha(f/'step40.npy')and z['adapter']==sha(f/'adapter/adapter_model.safetensors')
    assert all(h==sha(f/'code'/key)for key,h in load(f/'hashes.json').items())
    return np.load(f/'step40.npy').mean(0).astype('float64'),z

def measure(dd,test,z,seed,model,control,style):
    diag=list(assay(dd,z,seed))
    ep=interact(test,z,seed)
    result={}
    for kind in ('any','both'):
        rst=[r for r in diag if r['kind']==kind]
        result[kind]={v:np.mean([d[v]for d in rst])for v in ('acc','both','margin','strict')}
    return dict(model=model,seed=seed,mode=control,style=style,**summary(ep),**result['any'],
          **{'held_'+k:v for k,v in result['both'].items()}),[dict(model=model,seed=seed,mode=control,style=style,**r)for r in diag]
def pilot(test,dd,m,n,seed):
    log=read_traces(logname(n,seed,m))
    pos,seen=memory(log)
    propensity=np.log((1+pos.sum(0,keepdims=True))/(1+seen))
    counts=table(pos,seen)
    stores=[('base',prior(m)),('global',propensity),('memory',counts)]
    for mode in modes:
        path,z=select(n,m,seed,mode)
        stores.append((mode,policy(path,z,40).astype('float64')))
    signatures={}
    for mode in cross_modes:
        w,z=read_cross(n,m,seed,mode)
        signatures[mode]=z['train']
        stores.append((mode,w))
    assert signatures['separate']==signatures['replay']
    out=[];details=[]
    for name,w in stores:
        zero=w-w.mean(0,keepdims=True)
        for style,z in [('raw',w),('demean',zero),('recombine',norm(zero)+propensity),('add',counts+norm(zero))]:
            if name in ('global','memory')and style!='raw':continue
            record,samples=measure(dd,test,z,seed,m,name,style)
            out.append(record);details.extend(samples)
            if style in ('raw','recombine'):
                print(m,seed,name,style,' '.join(f'{record[k]:.4f}'for k in ('acc','both','margin','held_acc','success','loss')))
    return out,details
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=512)
    p.add_argument('--seeds',type=int,nargs='+',default=[228])
    p.add_argument('--models',nargs='+',default=['olmo1','olmo7'])
    a=p.parse_args()
    u=rooms(a.n or None)
    agg=[];data=[]
    for s in a.seeds:
        _,test=split(u,s)
        dd=list(diagnostics(test))
        print('test',len(test),'paired',len(dd),flush=True)
        for m in a.models:
            o,d=pilot(test,dd,m,a.n,s)
            agg.extend(o);data.extend(d)
    tag=str(a.n)+'_'+str(a.seeds[0])
    dumpcsv(DST/f'cross{tag}.csv',agg)
    dumpcsv(DST/f'cross_games{tag}.csv',data)
