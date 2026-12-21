"""Unchanged precommitted estimator on 52 and 53. Additional literal review draws for clipping."""
from stats_io import *
import pros_paths as pp
import square as sq
import square_risk as sr
import rare_risk as rr
import argparse
import time


def clipping(key,pair,reps,seed,pc):
    n=len(pair)
    count=np.bincount(2*pair[:,0]+pair[:,1],minlength=4)
    rng=np.random.default_rng(seed)
    tabs=rr.split_tables(count,reps,rng)
    halves=[sr.Half(tabs[:,i],tabs[:,1-i]) for i in range(2)]
    truth=count@sq.SCORE/n
    B=n*pc//100
    for name in ['reg','all']:
        e=np.zeros((reps,4));v=e.copy();mu=e.copy()
        for h,b in zip(halves,((B+1)//2,B//2)):
            assert not h.edge.any()
            size,d=sr.loadlib(pc,name).get(h.c,b)
            paid=sq.redistribute(size,h.m,b)
            u=sq.edge_weights(sq.SCORE,d)
            first,var,_=h.score(b,d,u,paid)
            share=h.n/n
            v+=share**2*var
            mu+=share*first
            diag=rng.hypergeometric(h.s[:,:,0],h.s[:,:,1],paid)
            diff=diag/np.maximum(paid,1)-h.s[:,:,0]/np.maximum(h.m,1)
            adj=np.einsum('rb,rbj->rj',h.prop*diff,u)
            e+=share*(first+adj)
        obs=truth+e
        clipped=obs.clip([0.,0.,0.,-1.],1.)
        for j,k in enumerate(sq.OBJ):
            mse=e[:,j]**2
            expected=mu[:,j]**2+v[:,j]
            check=mse-expected
            if k=='net' and (name=='reg' or np.max(v[:,j])<1e-22):
                # v vanishes algebraically at a single retained stratum for net, or with the regression weights. Check to floating point precision.
                assert np.max(abs(check))<1e-12 and np.max(v[:,j])<1e-22
                check=np.zeros_like(check)
            out=clipped[:,j]-truth[j]
            assert np.all(out**2<=mse+1e-11)
            yield dict(**key,task=k,method='sq_'+name,n=n,B=B,percent=pc,reps=reps,seed=seed,actual=truth[j],
                rmse=np.sqrt(expected.mean()),sample_rms=np.sqrt(mse.mean()),sq_z=check.mean()*np.sqrt(reps)/max(1e-18,check.std(ddof=1)),
                mean_clipped=out.mean(),clipped_rms=np.sqrt(np.mean(out**2)),
                outside=np.mean(clipped[:,j]!=obs[:,j]),p95=np.quantile(abs(e[:,j]),.95),p99=np.quantile(abs(e[:,j]),.99))


def studies(label):
    if label.startswith('p'):
        j=int(label[1]);h=int(label[2])
        k=list(pp.FAMILIES)[j]
        with np.load(pp.DEST/'validated.npz') as z:
            for i,task in enumerate(pp.SPLITS):
                if i%2!=h:continue
                pair=z[k][z['task']==task].astype(int)
                yield dict(dataset='transfer',family=k,split=task,panel=0),pair,512791+1000*j+137*i
    elif label.startswith('w'):
        import wmt25_data as w
        with np.load(w.GOLD) as z:
            j=int(label[1])
            x,y=w.PAIRS[j]
            for i in [0,1]:
                key=dict(dataset='wmt25',family=w.NAMES[x]+'-to-'+w.NAMES[y],split='all',panel=i)
                yield key,(z['y'][:,[x,y],i]==2).astype(int),213417+1000*j+137*i
    else:raise KeyError(label)


def estimate(label,reps):
    rows=[];aux=[]
    t=time.monotonic()
    for key,pair,seed in studies(label):
        n=len(pair)
        print('start',key,n,seed)
        old=list(rr.benchmark(key,pair,reps,seed))
        meta={k:old[0][k] for k in ('r','G','C_local','hindsight_orientation')}
        extra=list(sr.collect_one(key,pair,reps,seed))
        for r in old:
            for pc in [2,10]:
                if r['B']==n*pc//100:
                    r['percent']=pc
                    rows.append(r)
        for r in extra:r.update(**meta)
        rows+=extra
        for pc in (2,10):
            aux+=list(clipping(key,pair,reps,seed,pc))
        for pc in (5,25):
            B=n*pc//100
            v=rr.var_simple(n,np.bincount(2*pair[:,0]+pair[:,1],minlength=4))*(1/B-1/n)
            base={k:v for k,v in old[0].items() if k not in ['task','method','B','percent','rmse','min_spent','max_spent','mean_spent','mean_error','mean_error_se','mse_se','mc_se','first_rms','second_rms','reps']}
            rows+=list(rr.pack(dict(**base,percent=pc),'srs',B,np.zeros((1,4)),v[None],B))
        print('elapsed',round(time.monotonic()-t,2))
    write('transfer/risks_'+label+'.csv',rows)
    write('transfer/clip_'+label+'.csv',aux)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('--reps',type=int,default=65536)
    a=p.parse_args()
    (RES/'transfer').mkdir(exist_ok=True)
    estimate(a.label,a.reps)
