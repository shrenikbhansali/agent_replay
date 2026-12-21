"""Ordinary future queries in the same deployment. One locked greedy query per context."""
from native483 import ROOT,OUT,load,locked,output,earlier,POLICIES,read,write,sha,Path,sys,os
from schoolscore import execute
from queryoracle import lookup,checks
from grade482 import template,passed,SQL
from querystats import dump,csvfile
from collections import Counter,defaultdict
import numpy as np
def indicators(out,valid,candidates):
    y={}
    for k in POLICIES:
        y[k+'_acc']=out[k];y[k+'_valid']=valid[k]
        for t in ('inp','out'):y[k+'_'+t]=candidates[k][t]
    for a,b in ['HN','HP','HR','HJ','HT','TN','RN','PN','JN']:
        first=a+'-'+b
        y[first+'_acc']=out[a]-out[b]
        y[first+'_valid']=valid[a]-valid[b]
        y[first+'_improve']=out[a]*(1-out[b])
        y[first+'_damage']=out[b]*(1-out[a])
        y[first+'_same']=int(candidates[a]['sql']==candidates[b]['sql'])
        assert y[first+'_improve']-y[first+'_damage']==y[first+'_acc']
    return y
def run(m,stage):
    s,gen=locked(m,stage);d=output(m,stage)
    assert not (d/'graded.json').exists()
    z=load();req=z['req'];v,g,h=earlier();A=s['actors'];G='DM'
    assert set(gen)==set(A)and len(req)==626
    qs={(k,label):{u:gen[k][t['keys'][label]]['sql']for u,t in req.items()}for k in A for label in POLICIES}
    solved,n=execute(dict(v,dev=list(req)),qs)
    truth,_=lookup('7',4);gold=read(SQL/'answers_train.json')
    info=[];data=defaultdict(list);status=Counter()
    for u,r in req.items():
        near=[h['approved'][t]for t in r['near']]
        same=any(template(gold[u]['query'])==template(a)for a in near)
        info.append(dict(u=u,db=r['db'],match=int(same),sim=r['sim'],broken=int(r['keys']['J']!=r['keys']['H'])))
        for k in A:
            out={};valid={};cases={}
            for p in POLICIES:
                stat,fp=solved[u][k,p]
                status[k,p,stat[0]]+=1
                out[p]=passed(truth[u],fp);valid[p]=int(fp is not None)
                cases[p]=gen[k][r['keys'][p]]
            for name,x in indicators(out,valid,cases).items():data[k,name].append(x)
    fx={};values={k:np.asarray(x,dtype=float)for k,x in data.items()}
    keys=sorted(set(n for k,n in values))
    for name in keys:
        for v0 in G:fx[v0+'_'+name]=np.stack([values[k,name]for k in A if k.startswith(v0)]).mean(0)
        fx['M-D_'+name]=fx['M_'+name]-fx['D_'+name]
    db=np.array([t['db']for t in info]);match=np.array([t['match']==1 for t in info]);low=np.array([t['sim']<.35 for t in info])
    panels=dict(all=np.ones(len(db),bool),new=~match,repeated=match,low=low)
    per=[]
    for b,ix in panels.items():
        if not ix.any():continue
        dump(d,b,db,ix,fx)
        for k in A:per.append(dict(panel=b,actor=k,n=int(ix.sum()),**{n:float(values[k,n][ix].mean())for n in keys}))
    by=[]
    for domain in sorted(set(db)):
        ix=db==domain
        by.append(dict(db=domain,n=int(ix.sum()),**{k:float(x[ix].mean())for k,x in fx.items()if k.endswith('_acc')}))
    csvfile(d/'draws.csv',per);csvfile(d/'requests.csv',info);csvfile(d/'databases.csv',by)
    csvfile(d/'status.csv',[dict(actor=k,policy=p,result=t,n=a)for (k,p,t),a in sorted(status.items())])
    np.savez_compressed(d/'raw.npz',**{k+'_'+n:v for (k,n),v in values.items()})
    print('receipt',write(d/'graded.json',dict(files={p.name:sha(p)for p in [d/'raw.npz',*sorted(d.glob('*.csv'))]},
        scripts={p.name:sha(p)for p in (Path(__file__),ROOT/'src/grade482.py')},seal=sha(d/'seal.json'),
        oracle=checks('7',4),executions=n,panels={q:int(t.sum())for q,t in panels.items()})))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
