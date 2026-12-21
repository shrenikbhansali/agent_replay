"""Independent audit of matched assignments and historical submission choices. No training, no new grading."""
import csv,json,hashlib,itertools,os,math
from collections import Counter
from fractions import Fraction
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]
S=R/'results'/'skills'/'spider'/'learn348'/'refresh363'/'reps373'/'sharing439'
OUT=R/'results'/'program'/'460'
seeds=(3731,3732,3733)
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csvrows(p):
    with p.open() as f:return list(csv.DictReader(f))
def marginal(rows):
    return [{v:Fraction(n,len(rows))for v,n in Counter(vals).items()}for vals in zip(*rows)]
def equal(rows,alt):
    assert len(set(map(len,rows+alt)))==1 and marginal(rows)==marginal(alt)
def score(y,f):
    # Order by first occurrence of an executable output. For 3 calls discard a valid first
    # candidate only if the remaining two agree. Invalid entries have code zero.
    n=len(y);idx=np.arange(n)
    c=np.where((f[:,0]==0)|( (f[:,1]!=0)&(f[:,1]==f[:,2])&(f[:,0]!=f[:,1]) ),np.where(f[:,1]!=0,1,2),0)
    ret=y[idx,c]
    assert (y<=(f!=0)).all()
    return np.stack([y.mean(1),y.any(1),ret],axis=1).astype(float)
def unit():
    rows=[(i,i,i)for i in range(3)]
    alt=list(itertools.permutations(range(3)))
    equal(rows,alt)
    for a,b in [(rows,alt[:-1]),(rows,alt[:-1]+[alt[0]])]:
        try:equal(a,b)
        except AssertionError:pass
        else:raise RuntimeError('negative control escaped')
    n=0
    for fp in itertools.product(range(4),repeat=3):
        for y in itertools.product(*[range(2)if x else [0]for x in fp]):
            single,hit,vote=score(np.array([y]),np.array([fp]))[0]
            want=max(range(3),key=lambda j:fp.count(fp[j])if fp[j] else 0)
            assert vote==y[want] and hit==max(y) and vote==round(3*single)-(sum(y)-hit)-(hit-vote)
            n+=1
    return n
def check(s,g,layout):
    same=list(layout)
    split=[''.join(r[j] for j,r in enumerate(seq))for seq in itertools.permutations(same)]
    equal(same,split)
    out={};full={};order=[];cert={};choices=0
    tags={};answers={};macros=[]
    for k in seeds:
        d=S/f'panels_{s}_{k}_{g}'
        hist=read(d/'scores.json')
        assert all(sha(d/f)==h for f,h in hist['files'].items())
        cert[str(k)]=sha(d/'scores.json')
        tab=csvrows(d/'cases.csv')
        ids=[r['uid'] for r in tab]
        if not order:order=ids
        assert len(set(ids))==1244 and ids==order
        inp=read(d/'public.json')
        assert ids==inp['dev']
        records=read(d/'sealed.json')['fp'];idx=inp['keys']
        pol=read(d/'policy.json')
        assert pol['data']==sha(d/'public.json')
        for key in idx:
            j=idx.index(key)
            def encode(x):
                if x is None:return 0
                return tags.setdefault(x[0],len(tags)+1)
            answers[k,key]=([int(r[key])for r in tab],[encode(records[u][j])for u in ids])
        for v in 'DM':
            for group,rows in zip(('shared','different'),(same,split)):
                metrics=[]
                for row in rows:
                    p=v+'_'+row
                    b=pol['panels'][p]
                    assert b['keys']==[v+'.'+a for a in row]
                    Y,F=map(lambda a:np.array(a).T,zip(*(answers[k,key]for key in b['keys'])))
                    values=score(Y,F)
                    chosen=Y[np.arange(len(ids)),b['choices']['set'][-len(ids):]]
                    assert np.array_equal(values[:,2],[int(r[p+'_vote'])for r in tab])
                    assert np.array_equal(chosen,[int(r[p+'_set'])for r in tab])
                    choices+=len(ids)
                    metrics.append(np.column_stack((values,chosen)))
                macros.append((k,v,group,np.mean(metrics,axis=0).mean(0)))
    # Independent enumeration conditional on every slot's exact model, draw and input.
    for training,mixed in [('same',False),('mixed',True)]:
        for group,rows in [('shared',same),('split',split)]:
            events=[]
            for (l,r),v,row in itertools.product(itertools.permutations(seeds,2),'DM',rows):
                w='DM'[v=='D'] if mixed else v
                events.append(((l,v+'.'+row[0]),(r,w+'.'+row[1]),(r,w+'.'+row[2])))
            if full:equal(next(iter(full.values())),events)
            full[training,group]=events
            scores=[]
            for event in events:
                Y,F=map(lambda a:np.array(a).T,zip(*(answers[k]for k in event)))
                scores.append(score(Y,F).mean(0))
            out[training,group]=np.mean(scores,axis=0)
    old={r['contrast']:float(r['mean'])for r in csvrows(S/'cross458'/f'{s}_{g}.csv')}
    new={a+'_'+b+'_'+metric:v for (a,b),nums in out.items()for metric,v in zip(('single','reach','vote'),nums)}
    A={v+'_'+m:np.mean([r for k,x,y,r in macros if x==v and y==m],axis=0)for v,m in itertools.product('DM',('shared','different'))}
    for r in csvrows(S/f'pooled_{s}'/'scores.csv'):
        i=r['train']+'_'+r['policy']
        if r['source']==g and i in A:
            for key,z in zip(('single','union','vote','chosen'),A[i]):assert abs(z-float(r[key]))<=1e-11
    assert all(abs(old[n]-v)<=1e-11 for n,v in new.items())
    I=A['M_different']-A['M_shared']-A['D_different']+A['D_shared']
    J=out['mixed','split']-out['mixed','shared']-out['same','split']+out['same','shared']
    assert abs(I[0])+abs(J[0])<1e-11
    print(s,g,'I',I,'J',J,'verified decisions',choices,flush=True)
    return dict(cert=cert,choices=choices,one={a:v.tolist()for a,v in A.items()},two=new,I=I.tolist(),J=J.tolist())
if __name__=='__main__':
    r=dict(tests=unit(),script=sha(Path(__file__)))
    for s in ['7','1']:
        for g,layout in [('near',('MCE','Jij','Kkl')),('rand',('XRS','Umn','Vop'))]:
            r[s+g]=check(s,g,layout)
    dest=OUT/('audit_'+os.environ['SLURM_JOB_ID']+'.json')
    with dest.open('x')as f:json.dump(r,f,indent=2)
    print('complete',r['tests'],sha(dest))
