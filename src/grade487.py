"""Evaluate the balanced placement reversal on the same three environments as prior runs."""
from order487 import ROOT,place,verified,load,Path,sha,read,write,sys,os
from grade469 import describe
from eval473 import execute
from grade482 import measure,load as physical,selftest,checks,passed
from queryoracle import lookup
from history480 import load as earlier
from schoolscore import execute as native_execute
from querystats import dump,csvfile
from world465 import REF
import numpy as np
def merged(values):
    names=sorted(values);labels=sorted(set(k[:2]for k in names))
    metrics=sorted(values[names[0]])
    assert labels==sorted(v+p for v in 'DMFS'for p in 'FS')
    out={}
    for f in metrics:
        r={t:np.stack([values[k][f]for k in names if k.startswith(t)]).astype(float).mean(0)for t in labels}
        assert all(y.ndim==1 for y in r.values())
        # Training F means memory first. Moving the memory in that policy gives FS minus FF.
        w={v+'_move_late':r[v+'S']-r[v+'F']for v in 'DMFS'}
        change=(w['F_move_late']-w['S_move_late'])/2
        prior=w['M_move_late']-w['D_move_late']
        assert np.allclose(change,(r['FS']+r['SF']-r['FF']-r['SS'])/2)
        combined={**r,**w,'mismatch':change,'position':(w['F_move_late']+w['S_move_late'])/2,
                 'prior':prior,'train_S-F':(r['SF']+r['SS']-r['FF']-r['FS'])/2,
                 'F_at_F_vs_D':r['FF']-r['DF'],'S_at_S_vs_D':r['SS']-r['DS'],
                 'MF-DF':r['MF']-r['DF'],'MS-DS':r['MS']-r['DS']}
        out.update({k+'_'+f:x for k,x in combined.items()})
    return out
def summarize(d,prefix,val,groups,sets=None):
    g=np.array(groups);fx=merged(val)
    if sets is None:sets={'':np.ones(len(g),bool)}
    per=[]
    for label,ix in sets.items():
        dump(d,prefix+label,g,ix,fx)
        for k,row in val.items():
            per.append(dict(panel=prefix+label,actor=k,n=int(ix.sum()),**{f:float(y[ix].mean())for f,y in row.items()}))
    csvfile(d/(prefix+'_draws.csv'),per)
    np.savez_compressed(d/(prefix+'.npz'),**{k+'_'+f:v for k,row in val.items()for f,v in row.items()})
def flatten(doc,gen):
    # Both orders on the same actor. Duplicating the no-history row sets its position effect to exactly zero.
    out={}
    for k,answers in gen.items():
        for c in 'FS':
            key=k[0]+c+k[1:]
            out[key]={t:{u:answers[h if t=='N'else h[c]]for u,h in text.items()}for t,text in doc['tasks'].items()}
    return out
def local(d,z):
    raw=execute({k:c['local']for k,c in z.items()})
    result={}
    for j,a in enumerate(raw['arms']):
        x=describe(raw['out'][j],raw['fp'][j],raw['weak'][j]);result[a]=x
        x['balanced']=(x['U_accuracy']+x['conflict_accuracy'])/2
    summarize(d,'local',result,raw['op'])
    return raw['count']
def deployed(d,z):
    def extract(a,u):
        r=[a[t][u]for t in ('H0','H1')]
        return dict(H={k:[node[k]for node in r]for k in ('sql','inp','out')})
    public=physical()
    actors=sorted(z)
    programs={k:{u:extract(z[k],u)for u in public['index']}for k in actors}
    data,meta,_,n=measure(actors,programs,public,'H')
    result={a:{name:y for (k,p,name),y in data.items() if k==a}for a in actors}
    ix=np.array([r['sides']==2 for r in meta])
    flip=np.array([r['flip']==1 for r in meta])
    summarize(d,'field',result,[r['db']for r in meta],{'':ix,'_single':~ix,'_flip':flip&ix})
    return n
def native(d,z):
    v,g,h=earlier()
    us=[u for group in g.values()for u in group['future']]
    assert len(us)==626 and all(set(z[k][p])==set(us)for k in z for p in 'HJN')
    q={(k,p):{u:z[k][p][u]['sql']for u in us}for k in z for p in 'HJN'}
    reg,n=native_execute(dict(v,dev=us),q)
    truth,_=lookup('7',4)
    result={}
    for k in z:
        x=result[k]={}
        for p in 'HJN':
            x[p+'_acc']=np.array([passed(truth[u],reg[u][k,p][1])for u in us])
            x[p+'_valid']=np.array([int(reg[u][k,p][1]is not None)for u in us])
            for f in ['inp','out']:x[p+'_'+f]=np.array([z[k][p][u][f]for u in us])
        for y in ['acc','valid']:
            for p in 'JN':x['H-'+p+'_'+y]=x['H_'+y]-x[p+'_'+y]
    for k in result:
        a,b=k[:1]+'F'+k[2:],k[:1]+'S'+k[2:]
        for t in 'HJ':assert np.array_equal(result[a][t+'_inp'],result[b][t+'_inp'])
        for y in ['acc','valid','out','inp']:assert np.array_equal(result[a]['N_'+y],result[b]['N_'+y])
    summarize(d,'native',result,[v['work'][u]['db']for u in us])
    return n
def fixture():
    rng=np.random.default_rng(487)
    y={k+p+str(i):dict(score=rng.random(12),aligned=np.ones(12)*int(k==p),last=np.ones(12)*int(p=='S'))
       for p in 'FS'for k in 'DMFS'for i in range(3)}
    table=merged(y)
    assert all(table['mismatch_aligned']==-1)and all(table['mismatch_last']==0)and all(table['position_last']==1)
    print('validated mismatch direction and position null')
def run(m,stage):
    fixture();selftest()
    d=place(m,stage);lock,gen=verified(m,stage)
    assert not (d/'graded.json').exists()
    z=flatten(load(),gen)
    counts=dict(local=local(d,z),field=deployed(d,z),native=native(d,z))
    print('completed',counts,write(d/'graded.json',dict(files={p.name:sha(p)for p in sorted([*d.glob('*.csv'),*d.glob('*.npz')])},
        seal=sha(d/'seal.json'),oracle=checks('7',4),ref=sha(REF),evaluations=counts,
        scripts={p.name:sha(p)for p in [Path(__file__)]+[ROOT/'src'/(k+'.py')for k in ('eval473','grade469','grade482','schoolscore')]})))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':fixture()
    else:run(*sys.argv[1:])
