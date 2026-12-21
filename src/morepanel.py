"""Independently seal selection rules for 390, using public execution and old commitments alone."""
from contrastpanel import ROOT,read,write,sha,public,source,datafile,replay,learn,panel,possibilities,NS
from matrix368 import records,manifest as previous
import morecheck as m,sys
def setup(s,k):
    assert s in ('1','7')
    k=int(k)
    d=m.HERE/f'panels390_{s}_{k}'
    body=m.verified(s,k)['records']
    configs={v:('DMX','DMG','DAB','MCE','DCE','MAB','DMC','DMA')for v in 'DM'}
    panels={v+'_'+g:[v+'.'+r for r in g]for v,tags in configs.items()for g in tags}
    assert set(body)=={p for l in panels.values()for p in l}and len(body)<32
    plan=source(s)+[m.manifest(s,k),datafile(s),ROOT/'notes'/'374_select_pre.md']+[ROOT/'src'/(p+'.py')for p in
         ('contrastpanel','retune','versiontests','querybasis','graph_tasks','panelverify','morepanel','morecheck')]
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
