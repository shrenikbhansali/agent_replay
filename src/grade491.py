"""Independent grade of ordinary and reconfigured tasks. Require replay agreement with 483."""
from past491 import ROOT,load,place,verified,sha,Path,read,write,os,sys
from grade483 import indicators,locked,output,earlier,execute,passed,template,lookup,checks,SQL,dump,csvfile,POLICIES,np
from grade482 import measure,load as installed,selftest
from board491 import native
from grade469 import describe
from eval473 import execute as execute_local
from collections import defaultdict,Counter
def summarize(d,label,values,db,groups):
    actors=sorted(set(k for k,n in values));arms=sorted(set(k[0]for k in actors))
    assert arms in [list('LW'),list('DLMW')]
    keys=sorted(set(n for k,n in values));fx={};draw=[]
    for name in keys:
        for v in arms:
            fx[v+'_'+name]=np.stack([values[k,name]for k in actors if k.startswith(v)]).mean(0)
        for a,b in ['LW','LD','LM','WD','WM','MD']:
            if a in arms and b in arms:fx[a+'-'+b+'_'+name]=fx[a+'_'+name]-fx[b+'_'+name]
    for s,ix in groups.items():
        if not ix.any():continue
        dump(d,label+s,db,ix,fx)
        for k in actors:
            draw.append(dict(panel=label+s,actor=k,n=int(ix.sum()),**{n:float(values[k,n][ix].mean())for n in keys}))
    csvfile(d/(label+'_draws.csv'),draw)
    np.savez_compressed(d/(label+'.npz'),**{k+'_'+n:x for (k,n),x in values.items()})
def ordinary(d,m,stage,new):
    root=output(m,stage)
    s,old=locked(m,stage)
    ref=read(root/'graded.json')
    assert sha(root/'seal.json')==ref['seal']and all(sha(root/f)==h for f,h in ref['files'].items())
    assert all(sha(ROOT/'src'/f)==h for f,h in ref['scripts'].items())
    gen={**old,**{k:x['native']for k,x in new.items()}}
    z=native();req=z['req'];v,g,h=earlier()
    assert len(gen)==2*len(new)and len(req)==626
    q={(k,t):{u:gen[k][r['keys'][t]]['sql']for u,r in req.items()}for k in gen for t in POLICIES}
    solved,n=execute(dict(v,dev=list(req)),q)
    truth,_=lookup('7',4);gold=read(SQL/'answers_train.json')
    info=[];data=defaultdict(list);status=Counter()
    for u,r in req.items():
        same=any(template(gold[u]['query'])==template(h['approved'][j])for j in r['near'])
        info.append(dict(u=u,db=r['db'],match=int(same),sim=r['sim'],broken=int(r['keys']['J']!=r['keys']['H'])))
        for k in gen:
            out={};valid={};cases={}
            for p in POLICIES:
                stat,fp=solved[u][k,p]
                status[k,p,stat[0]]+=1;out[p]=passed(truth[u],fp);valid[p]=int(fp is not None)
                cases[p]=gen[k][r['keys'][p]]
            for name,x in indicators(out,valid,cases).items():data[k,name].append(x)
    csvfile(d/'requests.csv',info)
    assert sha(d/'requests.csv')==sha(root/'requests.csv')
    values={k:np.array(x,dtype=float)for k,x in data.items()}
    checked=0
    with np.load(root/'raw.npz',allow_pickle=False)as f:
        for (k,name),x in values.items():
            if k in old:assert np.array_equal(x,f[k+'_'+name]),(k,name);checked+=1
        assert checked==len(f.files)
    by=np.array([t['db']for t in info]);match=np.array([t['match']==1 for t in info]);low=np.array([t['sim']<.35 for t in info])
    summarize(d,'natural',values,by,dict(all=np.ones(len(by),bool),new=~match,repeated=match,low=low))
    csvfile(d/'status.csv',[dict(actor=k,policy=p,result=t,n=a)for (k,p,t),a in sorted(status.items())])
    return dict(calls=n,tables=checked,reference=sha(root/'graded.json'))
def local(d,z):
    raw=execute_local({k:c['local']for k,c in z.items()})
    v={}
    for j,a in enumerate(raw['arms']):
        x=describe(raw['out'][j],raw['fp'][j],raw['weak'][j])
        x['balanced']=(x['U_accuracy']+x['conflict_accuracy'])/2
        for f,r in x.items():v[a,f]=r
    summarize(d,'local',v,np.array(raw['op']),{'':np.ones(len(raw['op']),bool)})
    return raw['count']
def field(d,z):
    def extract(a,u):
        return {p:{k:[a[t][u][k]for t in stages]for k in ('sql','inp','out')}
                 for p,stages in [('H',('H0','H1')),('N',('N','N'))]}
    t=installed();actors=sorted(z)
    programs={k:{u:extract(z[k],u)for u in t['index']}for k in actors}
    data,meta,_,n=measure(actors,programs,t,'NH')
    values={(k,p+'_'+f):x for (k,p,f),x in data.items()}
    for k,p,f in data:
        if p=='H':values[k,'H-N_'+f]=data[k,p,f]-data[k,'N',f]
    ix=np.array([r['sides']==2 for r in meta])
    flip=np.array([r['flip']==1 for r in meta])
    summarize(d,'field',values,np.array([r['db']for r in meta]),{'':ix,'_single':~ix,'_flip':flip&ix})
    return n
def run(m,stage):
    selftest();doc=load();s,z=verified(m,stage);d=place(m,stage)
    assert not (d/'graded.json').exists() and doc['batches']['native']==native()['pool']
    other={k:{p:{u:x['diagnostic'][idx]for u,idx in pairs.items()}for p,pairs in doc['tasks'].items()}for k,x in z.items()}
    a=ordinary(d,m,stage,z);b=local(d,other);c=field(d,other)
    print('graded',write(d/'graded.json',dict(files={p.name:sha(p)for p in sorted(d.iterdir())if p.suffix in ('.csv','.npz')},
        scripts={p.name:sha(p)for p in [Path(__file__)]+[ROOT/'src'/(n+'.py')for n in ('grade482','grade483','grade469','eval473')]},
        seal=sha(d/'seal.json'),oracle=checks('7',4),natural=a,local=b,field=c)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
