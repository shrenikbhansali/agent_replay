"""First-stage solver and observable inputs. Grade files and experiment marks live separately."""
import agent_signals
from streams import ROOT,HOME,read,write,sha,hashed,NS,raw,start,init,base,features,apply,batches
from draftexec import partition,deps
from refresh import retrieve,multiple,normalize
import numpy as np,math,itertools,sys
OUT=HOME/'inside448'
SIZES=('7','1');SEEDS=(4481,4482,4483);ARMS=('D','M','F');TEACHER='DGH'
PRIMARY='DMS'
CELLS=tuple(''.join(a)for a in itertools.product(ARMS,'MH','SV'))
def opts(s,b,k):
    assert s in SIZES and b in ARMS and int(k)in SEEDS
    return NS(size=s,arm=b,seed=int(k),peak=1.e-4,rank=8,epochs=2,batch=16,limit=160,study=448)
def board(s):return OUT/f'original{s}.json'
def release(s,k):return OUT/f'approved{s}_{k}.json'
def proof(s):
    files=[HOME/'manifest.json',HOME/'prompts.json',*(HOME/f'{f}{s}.json'for f in ('choices','obs','fp_')),
        *(ROOT/'src'/f'{t}.py'for t in ('board448','streams','querybasis','draftexec','school','retune',
        'versiontests','drafts','draftcheck','refresh','agent_signals')),ROOT/'notes'/'448_inside_pre.md']
    return {p.name:sha(p)for p in files}
def vote(obs):
    e=obs['eq'][0]
    return max((j for j in range(len(e))if e[j]>=0),key=lambda j:e.count(e[j]),default=-1)
def win(p,u):
    j=p['choice'][u]
    return p['fp'][u][j]if j>=0 else None
def original(s):
    v,x,o=raw(s,4);t=read(HOME/f'fp_{s}.json')
    assert t['files']==deps(s)
    ids=v['stream']+v['dev'];assert len(set(ids))==len(ids)==6991
    assert not set(v['work'][u]['db']for u in v['stream'])&set(v['work'][u]['db']for u in v['dev'])
    panels={};choice={};fp={}
    docs=start(s,v,ids);cols=[1,0,3]
    for u in ids:
        f=t['items'][u];assert partition(f)==o[u]['group']
        fp[u]=[f[j]for j in cols]
        obs=panels[u]=dict(docs=docs[u],meta=[o[u]['meta'][j]for j in cols],eq=partition(fp[u]))
        choice[u]=vote(obs)
    rat=apply(init(v),ids,panels,None)
    assert all(rat[u]['inc']==choice[u]for u in ids)
    return dict(s=s,U=v['stream'],T=v['dev'],panel=panels,choice=choice,fp=fp,files=proof(s))
def checked(s):
    p=read(board(s));assert p['files']==proof(s)and p['s']==s
    return p
def create():
    for s in SIZES:
        assert not board(s).exists()
        b=original(s)
        print('teacher',s,len(b['U']),sum(b['choice'][u]>=0 for u in b['U']),write(board(s),b),flush=True)
def load(s,k):
    assert s in SIZES and k in SEEDS
    t=checked(s);r=read(release(s,k))
    assert set(r)=={'study','s','k','source','wins'}and r['source']==sha(board(s))and r['study']==448
    assert r['s']==s and r['k']==k
    v=raw(s,4)[0]
    A=r['wins'];U=t['U'];T=t['T']
    assert list(A)==[u for u in U if u in A]
    assert all(A[u]==t['choice'][u]>=0 for u in A)
    q={u:t['panel'][u]['docs'][j]['sql']for u,j in A.items()}
    assert all(isinstance(z,str)and z for z in q.values())
    return NS(t=t,v=v,e=init(v),U=U,T=T,ids=U+T,A=list(A),q=q,
        proof=dict(archive=sha(release(s,k)),teacher=sha(board(s))))
def contexts(b):
    m,_=retrieve(b.v,b.A,b.ids)
    z={}
    for u in b.ids:
        d=base(b.e,u,1);ex=[(b.v['work'][i]['q'],b.q[i])for i in m[u]]
        assert len(set([b.v['work'][t]['db']for t in [u]+m[u]]))==4 and u not in m[u]
        z[u]=dict(D=d,G=base(b.e,u,0),H=base(b.e,u,3),M=multiple(ex,d))
    return m,z
def examples(a,b,x):
    if a.arm=='F':return [],[]
    rows=[[u,x[u][a.arm],b.q[u]]for u in b.A]
    steps=batches(10*a.seed+1,len(rows),math.ceil(len(rows)*a.epochs/a.batch),a.batch)
    assert sorted(sum(steps,[])[:len(rows)])==list(range(len(rows)))
    return rows,steps
def tasks(a,b,x):
    return {v:[[u,x[u][v]]for u in b.ids]for v in ('M'if a.arm=='F'else 'DGMH')}
if __name__=='__main__':create()
