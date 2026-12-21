"""396. Reconstruct candidate edits, replay submitted-judgment fitting, and only then open private labels."""
from edits396 import make,choices,runexec,select,ROOT,sha,read,write,SETS
from queryoracle import lookup,checks
from querystats import dump,csvfile
import sys,numpy as np,csv
def check(s,v,k):
    a=make(s,v,k)
    assert not (a.d/'measured.json').exists()
    z=read(a.d/'complete.json');assert z['inputs']==a.inputs
    for i,p in [('acts','choices'),('docs','edits'),('obs','public'),('priv','signatures')]:
        assert z[i]==sha(a.d/(p+'.json'))
    choices(a)
    assert {k:a.body[k]for k in sorted(a.dep)}==read(a.d/'edits.json')
    r,fp=runexec(a)
    assert r==read(a.d/'public.json')and fp==read(a.d/'signatures.json')
    result=select(a,r);old=read(a.d/'choices.json')
    for h,z in result.items():
        assert {k:b for k,b in z.items()if k!='fit'}=={k:b for k,b in old[h].items()if k!='fit'}
        assert np.allclose(z['fit']['w'],old[h]['fit']['w'],atol=.0001)
    print('reproduced',s,v,k,flush=True)
    return a,r,fp,result
def grade(s,v,k):
    a,r,fp,res=check(s,v,k)
    truth,past=lookup('7',4)
    n=len(r['probe']);ids=a.ids
    db=np.array([a.w['work'][u]['db']for u in ids])
    assert set(db[:n]).isdisjoint(set(db[n:]))and len(set(db[n:]))==28
    y=[];eq=[]
    for i,u in enumerate(ids):
        t=truth[u];j=a.r['old'][i]if i<n else -1
        assert fp[u][-1]==(past[u][j]if j>=0 else None)
        y.append([int(t is not None and g is not None and g[t[0]]==t[1])for g in fp[u]])
        eq.append(r['obs'][u]['eq'])
    y=np.array(y);eq=np.array(eq)
    assert y[:n,-1].tolist()==r['y']and not y[n:,-1].any()
    x=np.arange(len(y));dev=x>=n;fx={}
    U=y[:,:3].max(1);B=y[x,res['base']['action']]
    src=a.prev/'cases.csv'
    assert sha(src)==read(a.prev/'scores.json')['files']['cases.csv']
    with src.open()as f:old=list(csv.DictReader(f))
    assert list(ids[n:])==[z['uid']for z in old]
    for j,key in enumerate('DMGX'):
        assert y[n:,j].tolist()==[int(z[v+'.'+key])for z in old]
    assert B[n:].tolist()==[int(z[v+'_DMG_set'])for z in old]
    for h,labels in SETS.items():
        cols=np.array([a.keys.index(j)for j in labels])
        A=cols[np.array(res[h]['action'])]
        F=cols[np.array(res[h]['guard'])]
        V=y[:,cols].max(1);C=y[x,A]
        new=(A>=3)&(eq[x,1,A]>=0)&(eq[x,1,A,None]!=eq[:,1,:3]).all(1)
        assert np.array_equal(new,res[h]['novel'])
        assert np.all((V-U)>=0)
        sql=np.array([r['bytask'][u][h]for u in ids])
        summary=dict(coverage=V,chosen=C,guard=y[x,F],novel=new.astype(int),access=V-U,distinct=np.array(
            [len(set(q[1,cols])-{-1})for q in eq]),valid=(eq[:,0,cols]>=0).sum(1),sql=sql,accepted=(A>=3).astype(int),
            new_right=new*C,new_bad=new*(1-C),opened=C*(1-U),damage=new*(1-C)*B,
            choicegain=C-B,help=C*(1-B),harm=(1-C)*B,miss=V-C,guardgain=y[x,F]-B)
        for tag,w in summary.items():fx[h+'_'+tag]=w
        print('results',s,v,k,h,*[int(w[dev].sum())for w in summary.values()],flush=True)
    for h in ['top','edits','often']:
        for key in ('coverage','chosen','guard'):
            fx[h+'-fourth_'+key]=fx[h+'_'+key]-fx['fourth_'+('chosen'if key=='guard'else key)]
    stats=dump(a.d,'groups',db,dev,fx)
    for key in ('edits_choicegain','edits_access','edits_guardgain','edits-fourth_chosen','edits-fourth_coverage'):
        print('effect',s,v,k,key,*[round(stats[key][n]*100,3)for n in ('mean','low','high')],flush=True)
    cases=[dict(uid=ids[i],db=db[i],**{tag:int(w[i])for tag,w in fx.items()})for i in x[dev]]
    csvfile(a.d/'cases.csv',cases)
    print('frozen',s,v,k,write(a.d/'measured.json',dict(data=sha(a.d/'complete.json'),private=checks('7',4),
        code=sha(ROOT/'src'/'grade396.py'),files={p.name:sha(p)for p in a.d.glob('*.csv')})))
if __name__=='__main__':grade(*sys.argv[1:])
