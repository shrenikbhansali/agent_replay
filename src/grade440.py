"""Grade fixed seed and training allocations. All reference matches from the previous evaluations."""
from seed440 import *
from repsummary import readraw,csvfile,records,dump
from skills399 import simultaneous
from share438 import HERE as MATCH
from collections import Counter
PARS=('single','union','chosen','duplicate','miss','vote','prompt','output')
def condition(u,v):return ('cross'if u[0]!=v[0]else 'same')+'_'+('apart'if u[1]!=v[1]else 'paired')
SETS={name:tuple(p for p in PAIRS if condition(*p)==name)
      for name in ('same_paired','cross_paired','same_apart','cross_apart')}
SETS.update({v+'_'+h:tuple((u,w)for u,w in pairs if u[0]==v)
             for h,pairs in list(SETS.items())if h.startswith('same_')for v in 'DM'})
def grade(s):
    x=public(s);rec=read(path(s))
    assert rec['proof']==x.proof and set(rec['config'])==set(ARCH)
    prev=MATCH/f'pooled{s}'
    mark=read(prev/'complete.json')
    assert mark['results']['all.csv']==sha(prev/'all.csv')
    old={r['contrast']:float(r['mean'])for r in records(prev/'all.csv')}
    table={};paid=[];provenance=[]
    for i,r in enumerate(x.runs):
        d=r.d;z=read(d/'scores.json')
        assert all(sha(d/name)==h for name,h in z['files'].items())
        assert all(sha(ROOT/'src'/(k+'.py'))==b for k,b in z['code'].items())
        ids,tags,A=readraw(d)
        provenance.append(sha(d/'scores.json'))
        assert [u for u,g in ids]==x.t['dev']
        for j,label in enumerate(tags):
            if len(label)==3 and label[1]=='.'and label[0]in 'DM':
                table[label[0]+str(i)+label[1:]]=A[:,j]
    out={};info=[];ref=[];cells=[]
    n=len(x.t['probe']);N=len(ids)
    for g in ARCH:
        a,t=setup(x,g);z=rec['config'][g];vals={}
        for u,v in PAIRS:
            name=key(u,v);b=panel(a,t,name);f=fit(b,'set')
            assert np.allclose(f['w'],z[name]['rules']['set']['w'],atol=1.e-4)
            arr=np.stack([table[l]for l in b.tag],axis=1)
            success={}
            for w,rule in [('set',f),('vote',dict(rule='vote012'))]:
                ix=deploy(b,w,rule)
                assert ix.tolist()==z[name]['choices'][w]
                success[w]=arr[np.arange(N),ix[n:]]
            anywin=arr.max(1);ids0=x.t['dev']
            vals[u,v]=dict(single=arr.mean(1),union=anywin,chosen=success['set'],duplicate=arr.sum(1)-anywin,
                  miss=anywin-success['set'],vote=success['vote'],
                  prompt=np.array([sum(a.body[l][q]['inp']for l in b.tag)for q in ids0]),
                  output=np.array([sum(a.body[l][q]['out']for l in b.tag)for q in ids0]))
            assert np.min(vals[u,v]['miss'])>=0
            cells.append(dict(arch=g,greedy=u,other=v,group=condition(u,v),
                    **{p:y.mean()for p,y in vals[u,v].items()}))
        Z={}
        for label,pairs in SETS.items():
            if label.startswith(('same','cross')):
                assert all(Counter(q[j]for q in pairs)==Counter({c:len(pairs)//6 for c in NAMES})for j in range(2))
            Z[label]={p:np.mean([vals[u,v][p]for u,v in pairs],0)for p in PARS}
            info.append(dict(arch=g,config=label,**{p:row.mean()for p,row in Z[label].items()}))
        for a0,h in [('same_paired','shared'),('cross_paired','first')]:
            for p in PARS:assert np.isclose(Z[a0][p].mean(),old[g+'_'+h+'_'+p])
        for l,h,name in [('cross_apart','same_apart','context_apart'),('cross_paired','same_paired','context_paired'),
                         ('cross_apart','cross_paired','seed_cross'),('same_apart','same_paired','seed_same'),
                         ('context_apart','context_paired','interaction')]:
            z=Z[name]={p:Z[l][p]-Z[h][p]for p in PARS}
            for p in ('single','prompt','output'):assert np.allclose(z[p],0)
            assert np.allclose(z['union'],-z['duplicate'])and np.allclose(z['chosen'],z['union']-z['miss'])
        for v in 'DM':
            h=v+'_same_apart'
            Z['vs_'+v]={p:Z['cross_apart'][p]-Z[h][p]for p in PARS}
        for h,panel0 in Z.items():
            for p,y in panel0.items():out[g+'_'+h+'_'+p]=y
        print('checked',s,g,flush=True)
    d=HERE/f'grade{s}';d.mkdir(exist_ok=True)
    assert not (d/'complete.json').exists()
    db=np.array([g for u,g in ids])
    result=dump(d,'all',db,np.ones(N,bool),out)
    csvfile(d/'populations.csv',info);csvfile(d/'cells.csv',cells)
    focus=[g+'_context_apart_'+p for g in ARCH for p in ('union','chosen')]
    simultaneous(d,db,out,focus)
    for tag in focus+['MCE_seed_same_chosen','MCE_context_paired_chosen','MCE_interaction_chosen']:
        print('effect',s,tag,*[round(100*result[tag][p],3)for p in ('mean','low','high')])
    print('complete',s,write(d/'complete.json',dict(parents=provenance,earlier=sha(prev/'complete.json'),
         choices=sha(path(s)),results={t.name:sha(t)for t in d.glob('*.csv')},
         code={k:sha(ROOT/'src'/(k+'.py'))for k in ['grade440','repsummary','querystats','skills399']})))
if __name__=='__main__':grade(sys.argv[1])
