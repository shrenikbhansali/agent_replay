"""Independently seal selection rules for 379/380, using public execution and old commitments alone."""
from contrastpanel import ROOT,read,write,sha,public,source,datafile,replay,learn,panel,possibilities,NS
from matrix368 import records,manifest as previous
import paircheck,samplecheck,sys
def setup(s,k):
    assert s in ('1','7')
    extras=[]
    if k=='379':
        m=paircheck;d=m.OUT/f'panels379_{s}'
        body=dict(m.verified(s)['records'])
        body.update({key:g for key,g in records(s).items()if key.split('.')[0]in ['D','M','X','DM']})
        extras+=[previous(s,k)for k in ('M','X','DM')]+[ROOT/'src'/f for f in ('matrix368.py','contextcheck.py')]
        configs={v:('DMX','DMG','DXG','DMXG')for v in m.COND}
        configs.update({v:('DMX',)for v in ['D','M','X','DM']})
    elif k=='380':
        m=samplecheck;d=m.HERE/f'panels380_{s}'
        body=m.verified(s)['records']
        configs={v:('DMX','DMG','DAB','MCE','DCE','MAB','DMC','DMA')for v in 'DM'}
    else:raise ValueError(k)
    panels={v+'_'+g:[v+'.'+r for r in g]for v,tags in configs.items()for g in tags}
    assert set(body)=={p for l in panels.values()for p in l}and len(body)<32
    plan=source(s)+[m.manifest(s),datafile(s),ROOT/'notes'/'374_select_pre.md',*extras]+[ROOT/'src'/(p+'.py')for p in
         ('contrastpanel','retune','versiontests','querybasis','graph_tasks','panelverify','laterpanel','samplecheck','paircheck')]
    return NS(s=s,k=k,d=d,body=body,keys=list(body),panels=panels,configs=configs,dep=set(),w=public(),
        inputs={p.name:sha(p)for p in plan},record=d/'public.json',f=d/'sealed.json',choice=d/'policy.json')
def run(s,k):
    a=setup(s,k)
    a.d.mkdir(exist_ok=True)
    assert not any(p.exists()for p in (a.record,a.f,a.choice))
    r,f=replay(a)
    print('sealed',write(a.record,r),write(a.f,dict(inputs=a.inputs,fp=f)),flush=True)
    z=learn(a,r)
    print('frozen',s,k,write(a.choice,dict(inputs=a.inputs,data=sha(a.record),panels=z)))
if __name__=='__main__':run(*sys.argv[1:])
