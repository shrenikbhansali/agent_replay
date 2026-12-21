"""414. Verify every replayed choice, then grade and compare with existing DMX, MCE."""
from panel414 import setup,GROUPS
from panelgrade import check,panelout,finish,read,sha,contrasts,diff
from moregrade import FOCUS
from rep373 import OUT
import sys,numpy as np
def prev(s,k):return OUT/'sample380'/f'panels380_{s}' if k==3731 else OUT/'sample390'/f'panels390_{s}_{k}'
def run(s,k):
    a=check(setup(s,k));tags=panelout(a)
    old=prev(a.s,a.k)
    assert sha(old/'policy.json')==read(old/'scores.json')['files']['policy.json']
    prior=read(old/'policy.json')['panels']
    for v in 'DM':
        for g in ('DMX','MCE'):
            key=v+'_'+g
            assert a.plan[key]['keys']==prior[key]['keys']
            assert a.plan[key]['choices']==prior[key]['choices']
    metrics=[]
    for g in GROUPS:
        table={v:tags[v+'_'+g]for v in 'DM'}
        data=contrasts(a.s,table,[('M','D')])
        a.fx.update({g+'_'+h:x for h,x in data.items()})
        metrics.extend(g+'_M-D_'+m for m in FOCUS)
    finish(a,['panel414','check414','grade414','moregrade'],metrics)
if __name__=='__main__':run(*sys.argv[1:])
