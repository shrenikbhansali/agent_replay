"""398. Verify fits from the same released evidence before revealing any score."""
from quality398 import cache,compute,folder,ROOT,read,write,sha,np,sys,SETS
from querystats import dump,csvfile
from queryoracle import lookup,checks
import csv,math
def verify(a):
    d=folder(a);q=read(d/'learned.json')
    assert q['inputs']==a.proof
    repeat=compute(a,q['which'])
    assert repeat['actions']==q['actions']
    for z,g in q['learned'].items():
        assert np.allclose(repeat['learned'][z]['w'],g['w'],atol=.0001)
    print('matched',a.s,a.variant,a.k,flush=True)
    return q
def assess(a,h,acts):
    n=a.n
    prior=read(a.d/'measured.json')
    assert prior['data']==sha(a.d/'complete.json')and prior['private']==checks('7',4)
    assert all(sha(a.d/t)==v for t,v in prior['files'].items())
    f=a.d/'signatures.json'
    assert sha(f)==read(a.d/'complete.json')['priv']
    fp=read(f);t,_=lookup('7',4)
    J=[a.keys.index(k)for k in SETS[h]]
    U=a.ids[n:]
    db=np.array([a.w['work'][u]['db']for u in U])
    y=np.array([[int(t[u]is not None and fp[u][j]is not None and fp[u][j][t[u][0]]==t[u][1])for j in J]for u in U])
    idx=np.arange(len(U));B=np.array(a.result['base']['action'][n:])
    cert=y[:,:3].max(1);access=y.max(1)-cert
    base=y[idx,B]
    assert len(U)==1244 and len(set(db))==28
    with open(a.d/'cases.csv')as f:prev=list(csv.DictReader(f))
    assert U==[z['uid']for z in prev]
    def old(k):return np.array([int(r[k])for r in prev])
    assert np.array_equal(base,old('base_chosen'))and np.array_equal(access,old(h+'_access'))
    refit=old(h+'_chosen');fourth=old('fourth_chosen')
    effects=dict(base=base,refit=refit,fourth=fourth,access=access)
    for key,t in acts.items():
        j=np.asarray(t,int);change=(j!=B).astype(int)
        assert np.array_equal(change,j>=3)
        for i in np.flatnonzero(change):
            g=a.public['obs'][U[i]]['eq'][1]
            assert g[J[j[i]]]>=0 and g[J[j[i]]]not in [g[x]for x in J[:3]]
        cand=y[idx,j];diff=cand-base
        opened=cand*(1-cert)
        assert np.all(opened<=access)and np.all(opened==cand*change)
        fixes=(1-base)*cand;harm=(1-cand)*base
        assert np.all(fixes==opened)and np.all(fixes+harm<=change)
        data=dict(chosen=cand,gain=diff,fix=fixes,harm=harm,changed=change,miss=change-fixes-harm,overfit=cand-refit,overfourth=cand-fourth)
        effects.update({key+'_'+k:v for k,v in data.items()})
        print('result',a.s,a.variant,key,*[int(v.sum())for v in data.values()],flush=True)
    return U,db,effects
def report(d,a,h,acts,src,program='gategrade'):
    U,db,effects=assess(a,h,acts)
    group=dump(d,'effects',db,np.ones(len(U),bool),effects)
    for key in group:
        if key.endswith('_gain')and key.startswith('joint'):
            print('estimate',a.s,a.variant,key,*[round(100*group[key][k],3)for k in ('mean','low','high','equal')],flush=True)
    data=[dict(uid=u,db=db[i],**{k:int(y[i])for k,y in effects.items()})for i,u in enumerate(U)]
    csvfile(d/'cases.csv',data)
    print('frozen',a.s,a.variant,a.k,write(d/'score.json',dict(input=sha(src),parent=sha(a.d/'measured.json'),
        code={n:sha(ROOT/'src'/(n+'.py'))for n in ('gategrade',program)},files={p.name:sha(p)for p in d.glob('*.csv')})))
def run(s,v,k):
    a=cache(s,v,k);d=folder(a)
    assert not (d/'score.json').exists()
    z=verify(a)
    report(d,a,z['which'],z['actions'],d/'learned.json')
if __name__=='__main__':run(*sys.argv[1:])
