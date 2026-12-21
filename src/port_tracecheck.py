"""Diagnostics for exact sampler reproducibility. Do not write grades or read development answers."""
import time,sys,os
from port_grade import read,State,label,replay,completed,verify_asset,choose
from types import SimpleNamespace
import numpy as np
import port_grade
def debug(q,fit,pre,idx):
    name=label(q)
    d=completed(name)
    data=read(d/f'stage{idx}.json')
    ref=verify_asset(d,data['tickets'],f'lesson{idx}.json')
    test=choose(q,fit,pre,idx)
    teacher=State.load(d,'teach'+str(idx),data['teacher'])
    for k,v in ref['selectors'].items():
        l=pre.models[k];h=test['selectors'][k]
        coef=teacher.plan.program[k];new=pre.state.plan.program[k]
        print('pre',idx,k,'mass',v['mass'],h['mass'],'nnz',v['active'],h['active'],
          'max_coef',max(abs(coef.get(j,0.)-new.get(j,0.))for j in set(coef)|set(new)),
          'rel CPU',l.stats['rel'],'seed gap',teacher.plan.budget[k]['rel'],
          'steps',l.stats['steps'],teacher.plan.budget[k]['steps'],flush=True)
    bad=changed=0;high=0
    for a,b in zip(test['batches'],ref['batches']):
        if a==b:continue
        bad+=1
        for i,j,p,u in zip(a['index'],b['index'],a['params'],b['params']):
            if i!=j:
                changed+=1
                if changed<8:print('changed index',idx,a['mode'],a['step'],i,j,flush=True)
            else:high=max(high,max(abs(np.array(p)-u)))
    print('drift',idx,bad,changed,high,flush=True)
    if len(sys.argv)>2 and int(sys.argv[2])==idx:raise StopIteration
    return test
if __name__=='__main__':
    port_grade.choose=debug
    print('cpu',os.environ.get('OPENBLAS_CORETYPE'),os.environ.get('OMP_NUM_THREADS'),flush=True)
    np.show_runtime()
    x=sys.argv[1].split(',')
    m,a,pol,cost,ac,s,t=x
    try:replay(SimpleNamespace(size=m,area=a,policy=pol,cost=cost,acquire=ac,seed=int(s),tag=t))
    except StopIteration:pass

