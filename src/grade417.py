"""Evaluate the frozen fallback procedures including proposal counts and paired effects."""
from decide417 import ROOT,DEST,sha,write,read,np,panel,dest,source,seeds,build,NS
from querystats import dump,csvfile
import csv,sys,collections,itertools
def grade(s,k):
    a=read(dest(s,k))
    assert a['inputs']==source(s,k)and a==build(s,k)
    d=panel(s,k);z=read(d/'scores.json')
    assert all(z['files'][f]==sha(d/f)for f in ('cases.csv','policy.json','public.json'))
    with (d/'cases.csv').open()as f:rows=list(csv.DictReader(f))
    ids=[(r['uid'],r['db'])for r in rows]
    assert [u for u,g in ids]==a['dev']and len(ids)==1244
    raw=np.array([[int(t[j])for j in a['names']]for t in rows])
    r={};ii=np.arange(len(ids))
    for name,h in a['agents'].items():
        p=np.array(h['choice']);q=np.array(h['q']);x=np.array(h['cost'])
        y=raw[ii,p]
        v,t=name.split('/',1);base=np.array([int(row[v+'_DMX_set'])for row in rows])
        if t in ('base','third/'+v+'.X'):assert np.array_equal(base,y)
        if not t.startswith('third'):assert np.all(base<=y)
        if t.startswith('third')or t=='base':assert np.all(q==3)
        if t=='all':assert q.max()<=10
        assert np.all((q>=3)&(q<=11))
        r[name]=dict(score=y,calls=q,prompt=x[:,0],completion=x[:,1],gain=y-base,
                     repair=y*(1-base),harm=base*(1-y))
    z=read(ROOT/'results'/'skills'/'spider'/'learn348'/'refresh363'/'reps373'/'design416'/('summary_'+s)/'complete.json')
    path=ROOT/'results'/'skills'/'spider'/'learn348'/'refresh363'/'reps373'/'design416'/('summary_'+s)/'perseed.csv'
    assert sha(path)==z['files'][path.name]
    with path.open()as f:vals=[float(q['incumbent'])for q in csv.DictReader(f)if int(q['seed'])==k]
    assert np.allclose(r['D/all']['score'].mean(),vals)and len(vals)>0
    return ids,r,dict(policy=sha(dest(s,k)),parent=sha(d/'scores.json'),pilot=sha(path))
def run(s):
    info={};agent={};ref=None;individual=[]
    for k in seeds(s):
        ids,r,proof=grade(s,k)
        if ref is None:ref=ids
        assert ref==ids
        info[str(k)]=proof;agent[k]=r
        individual.extend(dict(seed=k,name=name,**{m:float(x.mean())for m,x in z.items()})for name,z in r.items())
    rows=[];y={};effects={}
    for name,z in r.items():
        t={m:np.mean([q[name][m]for q in agent.values()],axis=0)for m in z}
        y[name]=t['score']
        effects[name]=t['gain']
        rows.append(dict(name=name,**{m:float(x.mean())for m,x in t.items()}))
    for v,q in [('D','M'),('M','D')]:
        for tag in ('extra','third'):
            for x in [q+'.D',q+'.M',q+'.X',q+'.G']:
                for t in [v+'.G',v+'.A',v+'.B',v+'.C',v+'.E']:
                    a=v+'/'+tag+'/'
                    effects[a+x+'-'+t]=y[a+x]-y[a+t]
        for x in ['all','ours','theirs','panel/'+q+'_DMX']:
            for t in ('ours','theirs','panel/'+v+'_MCE','panel/'+v+'_DAB','panel/'+v+'_DMG'):
                if t!=x:effects[v+'/'+x+'-'+t]=y[v+'/'+x]-y[v+'/'+t]
    d=DEST/('results_'+s);d.mkdir()
    db=np.array([g for u,g in ref])
    stat=dump(d,'paired',db,np.ones(len(db),bool),effects)
    for t in rows:
        h=stat[t['name']]
        assert abs(t['gain']-h['mean'])<1.e-10
        t.update(low=h['low'],high=h['high'])
        if t['name'].split('/',1)[1]in ('base','all','ours','theirs','panel/M_DMX','panel/D_MCE','extra/M.D','third/M.D','third/approved'):
            print('fallback',s,t['name'],round(t['calls'],3),*[round(100*t[m],3)for m in ('score','gain','low','high','harm')],flush=True)
    csvfile(d/'summary.csv',rows);csvfile(d/'perseed.csv',individual)
    print('frozen',s,write(d/'complete.json',dict(data=info,code={v:sha(ROOT/'src'/(v+'.py'))for v in
        ('grade417','decide417','querystats')},files={p.name:sha(p)for p in d.glob('*.csv')})))
if __name__=='__main__':run(sys.argv[1])
