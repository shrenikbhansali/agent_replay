"""Reproduce choices on both arrays and verify the fixed per-call distributions."""
from panel439 import setup,labels,GREEDY,SLOTS,HERE,parent
from panelgrade import check,panelout,finish,read,sha
from prompts414 import HERE as PRIOR
import sys,numpy as np,itertools
PARS=('single','union','chosen','duplicate','miss','distinct','valid','vote','first','prompt','completion')
STEPS=('greedy','straight','different','shared','anchor')
DIFF=list(zip(STEPS,STEPS[1:]))+[('greedy','anchor')]
def compares(V):
    Z={}
    for v in 'DM':
        for n,record in V[v].items():
            for f,x in record.items():Z[n+'_'+v+'_'+f]=x
    for t in STEPS:
        for f in PARS:Z[t+'_M-D_'+f]=Z[t+'_M_'+f]-Z[t+'_D_'+f]
    Z['independent_M-D_union']=Z['independent_M_union']-Z['independent_D_union']
    for v in ('D','M','M-D'):
        for l,h in DIFF:
            for f in PARS:Z[l+'-'+h+'_'+v+'_'+f]=Z[l+'_'+v+'_'+f]-Z[h+'_'+v+'_'+f]
        for f in PARS:
            parts=sum(Z[l+'-'+h+'_'+v+'_'+f]for l,h in DIFF[:-1])
            assert np.allclose(parts,Z['greedy-anchor_'+v+'_'+f])
    return Z
def cards(same,diff,g):
    return dict(greedy=(g,),straight=(diff[0],),different=diff,shared=same,anchor=(same[0],))
def assemble(tags,v,same,diff,g):
    A=cards(same,diff,g)
    def avg(r,p):return np.stack([tags[v+'_'+key][p]for key in A[r]]).mean(0)
    out={k:{p:avg(k,p)for p in PARS}for k in A}
    for key in ('single','prompt','completion','valid'):
        assert np.allclose(out['different'][key],out['shared'][key])
    delta=lambda name:out['different'][name]-out['shared'][name]
    assert np.allclose(delta('union'),-delta('duplicate'))
    assert np.allclose(delta('chosen'),delta('union')-delta('miss'))
    failures=1.
    for j in range(3):
        mean=[]
        for arr in (same,diff):
            mean.append(np.stack([tags[v+'_'+key]['route'+key[j]]for key in arr]).mean(0))
        assert np.array_equal(*mean)
        failures=failures*(1-mean[0])
    out['independent']=dict(union=1-failures)
    return out
def run(s,k):
    assert all((parent(s,k,g)/'policy.json').exists()for g in GREEDY)
    old=PRIOR/f'panels414_{s}_{k}'
    assert sha(old/'policy.json')==read(old/'scores.json')['files']['policy.json']
    prior=read(old/'policy.json')['panels']
    for g in GREEDY:
        a=check(setup(s,k,g))
        same,diff,ref=labels(g)
        for v in 'DM':
            for x in (same[0],ref):
                key=v+'_'+x
                assert a.plan[key]['choices']==prior[key]['choices'] and a.plan[key]['keys']==prior[key]['keys']
        tags=panelout(a)
        fx=compares({v:assemble(tags,v,same,diff,ref)for v in 'DM'})
        a.fx.update(fx)
        for v in 'DM':
            for tag in same+diff+(ref,):
                for f in PARS:a.fx[tag+'_'+v+'_'+f]=tags[v+'_'+tag][f]
        print('population',s,k,g)
        finish(a,['panel439','check439','grade439','call439'],['different-shared_M-D_'+p for p in ('union','chosen')])
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
