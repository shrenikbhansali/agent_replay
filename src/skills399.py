"""399. Replayed edit-gate comparisons with matched database inference after averaging paired training seeds."""
from edits396 import path,OUT,ROOT,read,write,sha
from quality398 import COMBOS
from querystats import csvfile,dump
import collections,csv,sys,numpy as np,itertools
def rows(p):
    with p.open()as f:return list(csv.DictReader(f))
def table(s,v,k):
    f=path(s,v,k);d=f/'utility398';z=read(d/'score.json');y=read(f/'measured.json')
    assert z['parent']==sha(f/'measured.json')and y['data']==sha(f/'complete.json')
    assert y['code']==sha(ROOT/'src'/'grade396.py')and z['input']==sha(d/'learned.json')
    assert all(sha(ROOT/'src'/(p+'.py'))==h for p,h in z['code'].items())
    for a,b in [(f,y),(d,z)]:assert all(sha(a/p)==h for p,h in b['files'].items())
    orig=rows(f/'cases.csv');new=rows(d/'cases.csv')
    def key(t):return [(r['uid'],r['db'])for r in t]
    uid=key(orig)
    assert uid==key(new)and len(uid)==1244
    X={k:np.array([int(r[k])for r in t])for t in (orig,new)for k in t[0]if k not in ('uid','db')}
    for g,k2 in [('base','base_chosen'),('access','edits_access'),('refit','edits_chosen'),('fourth','fourth_chosen')]:
        assert np.array_equal(X[g],X[k2])
    X['delta_sql']=X['edits_sql']-X['base_sql']
    X['fourth_sql_cost']=X['fourth_sql']-X['base_sql']
    X['extra_coverage']=X['edits_coverage']-X['fourth_coverage']
    for a in COMBOS:X['vs_'+a]=X['joint_gate_chosen']-X[a+'_gate_chosen']
    X['interaction']=X['prefix_gate_chosen']-X['actual_gate_chosen']-X['synthetic_gate_chosen']+X['base']
    assert np.all(X['joint_gate_gain']==X['joint_gate_fix']-X['joint_gate_harm'])
    return uid,X,sha(d/'score.json')
def simultaneous(D,db,x,cols):
    tags=list(cols)
    y=np.stack([x[k]for k in cols],1);n=len(db)
    d,i=np.unique(db,return_inverse=True);m=len(d)
    W=np.eye(m)[i];mu=y.mean(0);N=W.sum(0);B=W.T@y
    influence=(B-N[:,None]*mu)/n*np.sqrt(m/(m-1))
    se=np.linalg.norm(influence,axis=0)
    leave=(n*mu-B)/(n-N)[:,None]
    rng=np.random.default_rng(399)
    out=[]
    for kind in ('sign','normal'):
        mult=rng.standard_normal((100000,m))if kind=='normal'else rng.choice([-1.,1.],size=(100000,m))
        t=mult@(influence/np.maximum(se,1.e-15))
        cut=float(np.quantile(np.max(abs(t),axis=1),.95))
        for i,key in enumerate(tags):
            out.append(dict(name=key,kind=kind,mean=mu[i],se=se[i],cut=cut,low=mu[i]-cut*se[i],high=mu[i]+cut*se[i],
                            minleave=leave[:,i].min(),maxleave=leave[:,i].max()))
    csvfile(D/'simultaneous.csv',out)
def summarize(s,keys):
    d=OUT/('stats399_'+s+'_'+'_'.join(map(str,keys)));d.mkdir(exist_ok=True)
    assert not (d/'manifest.json').exists()
    cases=[];raw={};proof={};ref=None
    for k in keys:
        for v in 'DM':
            u,x,h=table(s,v,k)
            if ref is None:ref=u
            assert ref==u
            raw[v,k]=x
            proof[v+'_'+str(k)]=h
            cases.append(dict(size=s,training=v,seed=k,**{t:int(a.sum())for t,a in x.items()}))
    csvfile(d/'perseed.csv',cases)
    db=np.array([q[1]for q in ref]);assert len(set(db))==28
    f={v+'_'+t:np.mean([raw[v,k][t]for k in keys],axis=0)for v in 'DM'for t in x}
    f.update({'M-D_'+t:f['M_'+t]-f['D_'+t]for t in x})
    out=dump(d,'results',db,np.ones(len(db),bool),f)
    report=[t for t in ['base','fourth','access','edits_coverage','extra_coverage','refit','joint_gate_chosen',
        'joint_gate_gain','joint_gate_overfourth','joint_gate_overfit','joint_gate_fix','joint_gate_harm','joint_gate_changed',
        'vs_next','vs_prefix','vs_actual','vs_synthetic','delta_sql']]
    for v in ('D','M','M-D'):
        print('joint',s,v,'seeds',*keys)
        for t in report:
            w=out[v+'_'+t]
            print(t,*(round(100*w[h],3)for h in ('mean','low','high','equal')))
    if s=='7':simultaneous(d,db,f,[v+'_'+key for v in 'DM'for key in ['joint_gate_gain','joint_gate_overfourth']])
    print('frozen',s,keys,write(d/'manifest.json',dict(input=proof,code=sha(ROOT/'src'/'skills399.py'),
        files={p.name:sha(p)for p in d.glob('*.csv')})),flush=True)
def run(s):
    for keys in ([3732,3733],[3731,3732,3733],[3731]):summarize(s,keys)
if __name__=='__main__':run(sys.argv[1])
