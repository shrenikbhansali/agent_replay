"""What can a harness do with a second adapter? Evaluate protocol-only routing."""
import argparse,importlib,csv
import numpy as np
from collections import defaultdict
from cl_alias_report import read as earlier,expected,HIST,TABLE
from cl_delta_report import save,DEST
from cl_reopen import PRIMARY,SEEDS

def calculate(model,study,base):
    module=importlib.import_module('cl_'+study+'_report')
    target=DEST/('reopen_'+model+(''if study=='reopen'else '_'+study))
    rows=list(csv.DictReader(open(target/'agents.csv')))
    index={(int(r['seed']),int(r['h']),r['arm'],int(r['step']),r['cohort']):r for r in rows if r['subset']=='all'}
    cases=[];pool=defaultdict(list)
    for s,h,k,t,c in index:
        if t!=PRIMARY or c!='B':continue
        parent=base[s,h]
        new=module.read(model,s,h,k,parent)[0][t]
        col,usual=expected(s,h,'B','other')
        required=TABLE.T[col]
        # Every test uses the public query flags. Require a match to route to the new adapter.
        reads=new['B_active'].argmax(-1)
        checked=parent['B_fallback'].argmax(-1)
        active=(reads==required).all(1)
        valid=(checked==usual[:,None]).all(1)
        revised=(new['B_fallback'].argmax(-1)==usual[:,None]).all(1)
        baseline=(parent['B_active'].argmax(-1)==required).all(1)
        a=index[s,h,k,0,'A'];b=index[s,h,k,0,'B'];z=index[s,h,k,t,'B']
        delta=active.astype(float)*(valid.astype(float)-revised)
        assert np.allclose([active.mean(),valid.mean(),(active&revised).mean(),(baseline&valid).mean()],
                         [float(i[j])for i,j in [(z,'direct_F'),(b,'fallback'),(z,'direct_full'),(b,'direct_full')]])
        stats=dict(prior_A=float(a['direct_full']),new_A=float(index[s,h,k,t,'A']['direct_full']),
            prior_B=(baseline&valid).mean(),active_B=active.mean(),new_B=(active&revised).mean(),
            routed_B=(active&valid).mean(),help=(delta>0).mean(),hurt=(delta<0).mean(),delta=delta.mean())
        assert np.isclose(stats['routed_B']-stats['new_B'],stats['delta'])
        cases.append(dict(seed=s,h=h,arm=k,**stats))
        for split in [s,'all']:pool[k,split].append(stats)
    summary=[]
    for (k,s),z in pool.items():
        assert len(z)==(4 if s!='all'else 12)
        summary.append(dict(arm=k,seed=s,**{j:np.mean([q[j]for q in z])for j in z[0]}))
        if s=='all':print(model,study,k,*['%.2f'%(100*q)for q in list(summary[-1].values())[2:]],flush=True)
    save(target/'route.csv',cases)
    save(target/'route_mean.csv',summary)
    print('checked',len(cases),'paired routes',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7','both'])
    p.add_argument('studies',nargs='+')
    a=p.parse_args()
    for m in (['olmo1','olmo7']if a.model=='both'else [a.model]):
        base={(s,h):earlier(m,s,h,'other')[0]for s in SEEDS for h in HIST}
        for study in a.studies:calculate(m,study,base)
