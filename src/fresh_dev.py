"""295. Exact screening pilot on previously updated models."""
import time,numpy as np,argparse
from dataclasses import replace
from joint_dev import Meta,model,Spec,MODES,save,OUT,squash,evaluate,compact
from fresh_fit import diagnostic,transform

def grid(scope):
    if scope in ('main','tiny','first'):
        yield 'gate5t',Spec(charge=.05,premium=.5)
        if scope!='first':yield 'gate20t',Spec(charge=.2,premium=.5)
        if scope=='tiny':return
        if scope!='first':
            yield 'gate5',Spec(charge=.05)
            yield 'fixed25',Spec(charge=.05,premium=.5,gate='fixed',floor=.25)
        return
    if scope=='alt':
        for c in [.02,.1,.2]:yield 'flat'+str(c),Spec(charge=c,premium=.5,floor=.10,gate='flat')
        return
    raise ValueError(scope)
def run(m,a,practice,seed=286,tag='a',scope='main',strategies=('adverse',)):
    tic=time.monotonic()
    v,y=model(m,a,practice,seed,tag)
    alg=Meta(v.bs,v.book,v.plans)
    label=f'fresh295_{m}_{a}_{practice}_{seed}_{tag}_{scope}_'+'-'.join(strategies)
    print(label,len(v.plans),flush=True)
    sm=[];det=[];it=[]
    for name,p in grid(scope):
        fixed=dict(size=m,area=a,practice=practice,seed=seed,tag=tag,method=name)
        reduced={strat:{}for strat in strategies};full={};cal={}
        rows={strat:[]for strat in strategies}
        for k,f in alg.channels.items():
            for partial,exact,c,result,trace in diagnostic(f,p,v.vals,options=strategies):
                strategy=result['strategy']
                reduced[strategy][k]=partial;full[k]=exact;cal[k]=c
                rows[strategy].append(result)
                det.append(dict(**fixed,channel=k,**result))
                it.extend(dict(**fixed,channel=k,strategy=strategy,**q)for q in trace)
                print(label,name,k,strategy,*[round(result[q],7)for q in
                    ('n','total','fraction','batches','lower','conditioned','over','error','gap','netdiff','ftime','dense_time')],
                    round(time.monotonic()-tic,1),flush=True)
        scale=tuple(cal[k]for k in MODES)
        z={u:squash(x,scale,1.)for u,x in v.vals.items()}
        def trial(fit):
            state=alg.issue(fit)
            cheap,amp=state.emit(v.bs,v.book,v.dev)
            out=list(evaluate(v,y,z,cheap,amp,r=p.r))
            return compact(out),{u:cheap[u]+amp[u]*z[u]for u in v.dev}
        base,bx=trial(full)
        from score_cert import predict
        for strat in strategies:
            q,vals=trial(reduced[strat])
            diff=max(float(np.nanmax(abs(vals[u]-bx[u])))for u in v.dev)
            flips=sum(predict(b,vals[u])!=predict(b,bx[u])for u,b in v.dev.items())
            vals={key:sum(r[key]for r in rows[strat])for key in
                  ('n','calibration','total','ftime','dense_time','lower','required','extra','conditioned','over','missed_required','static')}
            record=dict(**fixed,strategy=strat,**vals,diff=diff,flips=flips,joint=q['joint'],actors=q['act_frac'],
                  teachers=q['teach_frac'],base=base['joint'],fraction=vals['total']/vals['n'],
                  minimum=vals['lower']/vals['n'],after_cal=vals['conditioned']/vals['n'])
            sm.append(record)
            print('result',label,name,strat,*[round(record[k],6)for k in ('fraction','minimum','after_cal','joint','base','diff','flips')],
                 round(time.monotonic()-tic,1),flush=True)
        for key,sch in [('summary',sm),('trace',it),('detail',det)]:save(OUT/f'{label}_{key}.csv',sch)
    print('completed',label,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('sizes');p.add_argument('areas');p.add_argument('practice',nargs='+')
    p.add_argument('--tag',default='a');p.add_argument('--seed',type=int,default=286);p.add_argument('--scope',default='main')
    p.add_argument('--strategies',nargs='+',choices=['adverse','optimistic','reduced','center'],default=['adverse'])
    a=p.parse_args()
    for m in a.sizes:
        for alpha in a.areas:
            for rule in a.practice:run(m,alpha,rule,a.seed,a.tag,a.scope,a.strategies)

