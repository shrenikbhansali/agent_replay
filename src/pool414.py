"""414. Paired by question and database, conditional on archived sampling and optimizer draws."""
from repsummary import ROOT,OUT,read,readraw,records,sha,write,np,sys,csvfile,dump
from skills399 import simultaneous
from rep373 import SEEDS
from prompts414 import HERE
import itertools
from panel414 import GROUPS as PROCEDURES
from pool390 import case as prior
GROUPS=PROCEDURES+('DMG',)
PATH=('DMX-MJK','MJK-MPQ','MPQ-MCE')
CROSS=(*PATH,'XUV-XTW','XTW-XRS','XRS-MCE','XUV-MJK','MPQ-XTW','MJK-MCE','XUV-XRS','MJK-XUV')
PARS=('single','union','chosen','duplicate','miss','distinct','valid','vote','first','prompt','completion')
def case(s,k):
    d=HERE/f'panels414_{s}_{k}'
    b=read(d/'scores.json')
    assert all(sha(d/f)==h for f,h in b['files'].items())
    assert all(sha(ROOT/'src'/(p+'.py'))==h for p,h in b['code'].items())
    uid,tags,A=readraw(d)
    G=records(d/'groups.csv')
    assert [r['contrast']for r in G]==tags
    assert np.allclose(A.mean(0),[float(r['mean'])for r in G])
    t={g:A[:,i]for i,g in enumerate(tags)}
    Y={};proof={'samples':sha(d/'scores.json')}
    ref,former,mark=prior(s,k)
    assert uid==ref
    proof['parent']=mark
    for a in PROCEDURES:
        for v in 'DM':
            u=lambda g:t[a+'_'+v+'_'+g]
            Z=np.stack([t[v+'.'+j]for j in a])
            assert np.array_equal(Z.max(0),u('union'))and np.allclose(Z.mean(0),u('single'))
            assert np.array_equal(u('union')-u('miss'),u('chosen'))
            assert np.array_equal(t[v+'_'+a+'_set'],u('chosen'))
            for f in PARS:Y[f'{a}_{v}_{f}']=u(f)
        for f in PARS:
            q=f'{a}_M-D_{f}'
            Y[q]=Y[f'{a}_M_{f}']-Y[f'{a}_D_{f}']
            if q in t:assert np.allclose(t[q],Y[q])
    for a in ('DMX','MCE','DMG'):
        for v,f in itertools.product(('M-D','M','D'),PARS):
            tag=a+'_'+v+'_'+f
            if a=='DMG':Y[tag]=former[tag]
            else:assert np.allclose(Y[tag],former[tag])
    for v in ('M-D','M','D'):
        for base in GROUPS:
            for other in GROUPS:
                if base==other or (base not in ('DMX','DMG') and base+'-'+other not in CROSS):continue
                for f in PARS:
                    m=f'{base}-{other}_{v}_{f}'
                    Y[m]=Y[f'{base}_{v}_{f}']-Y[f'{other}_{v}_{f}']
                    if m in t:assert np.allclose(t[m],Y[m])
    for f in PARS:
        assert np.allclose(Y['DMX-MCE_M-D_'+f],sum(Y[u+'_M-D_'+f]for u in PATH))
    for a,v,z in itertools.product(PROCEDURES,'DM',('DMX','DMG')):
        Y[f'{a}_{v}-{z}_D']=Y[f'{a}_{v}_chosen']-Y[f'{z}_D_chosen']
    return uid,Y,proof
def run(s):
    assert s in ('1','7')
    d=HERE/('repeats_'+s);d.mkdir(exist_ok=True)
    assert not (d/'complete.json').exists()
    seed=[];proof={};data={};ref=None
    for k in SEEDS:
        uid,x,h=case(s,k)
        if ref is None:ref=uid
        assert ref==uid;proof[str(k)]=h;data[k]=x
        seed.append(dict(size=s,seed=k,**{f:float(y.mean())for f,y in x.items()}))
    csvfile(d/'perseed.csv',seed)
    db=np.array([g for u,g in ref])
    scores=[]
    focus=[f'{g}_M-D_{key}'for g in PATH for key in ('union','chosen')]
    for name,ks in [('all',SEEDS)]:
        Z={a:np.mean([data[k][a]for k in ks],0)for a in x}
        out=dump(d,name,db,np.ones(len(db),bool),Z)
        simultaneous(d,db,Z,focus)
        for a in GROUPS:
            for v in ('D','M','M-D'):
                scores.append(dict(size=s,subset=name,calls=a,train=v,
                     **{key:out[f'{a}_{v}_{key}']['mean']for key in PARS}))
        for tag in focus+['DMX-MCE_M-D_chosen','MJK_M-D_chosen','XUV_M-D_chosen']:
            print('effect',s,name,tag,*[round(100*out[tag][f],3)for f in ('mean','low','high')])
    csvfile(d/'scores.csv',scores)
    print('frozen',s,write(d/'complete.json',dict(inputs=proof,code={f:sha(ROOT/'src'/(f+'.py'))for f in
        ['pool414','pool390','repsummary','skills399','querystats']},files={p.name:sha(p)for p in d.glob('*.csv')})))
if __name__=='__main__':run(sys.argv[1])

