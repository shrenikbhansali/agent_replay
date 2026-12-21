"""State-conditioned episodic action transfer. The source and query are public observations."""
import sqlite3,sys,os,math,collections,time,functools
import practice535 as practice
from practice535 import ROOT,Path,load,put,hx,sha,compiler as c
from audit514 import write
import numpy as np
NOTE=ROOT/'notes/543_pre.md'
OUT=ROOT/'results/program/543'
KINDS=('raw','relations','both','independent')
K=5
def fields(q,obs,past,desc):
    guards,sel,options=desc
    last=past[-1]['cmd']if past else ''
    short=c.words(q)
    goal=set(short)|set(zip(short,short[1:]))
    obswords=c.words(obs)
    present={v for v in obswords if not v.isdigit()}
    focus=set(c.words(last))|{'V'+str(i)+'='+c.verb(s['cmd'])for i,s in enumerate(reversed(past[-4:]))}
    return (goal,guards,set(sel),present,focus)
def prior(d,rows):
    for i,g in enumerate(rows):
        past=[]
        for j,x in enumerate(g['steps']):
            q=g['goal'];obs=x['obs'];menu=x['menu']
            desc=c.describe(d,q,obs,menu,past)
            yield i,j,(q,obs,past,desc),x['cmd']
            past=[*past,dict(obs=obs,menu=menu,cmd=x['cmd'])]
def signature(d,g):
    return hx(['source543',d,g['case']])
class Memory:
    def __init__(self,d,rows,skip=()):
        self.d=d;skip=set(skip)
        self.ids=[signature(d,g)for g in rows]
        self.rows=[];self.attr=[];self.tie=[]
        ix=[collections.defaultdict(list)for w in range(5)]
        for i,j,args,cmd in prior(d,rows):
            if i in skip:continue
            g,s,a=args[-1]
            possible=tuple(sorted(k for k,v in s.items()if v==cmd))
            idx=len(self.rows)
            stamp=hx([self.ids[i],j])
            self.rows.append((i,j,cmd,possible))
            self.tie.append(int(stamp[:14],16))
            sizes=[]
            for lookup,z in zip(ix,fields(*args)):
                for val in z:lookup[val].append(idx)
                sizes.append(max(1,len(z)))
            self.attr.append(sizes)
        self.lookup=[{k:np.array(v,np.int32)for k,v in table.items()}for table in ix]
        self.norm=np.sqrt(np.asarray(self.attr,dtype=np.float64).T)if self.attr else None
        self.tie=np.asarray(self.tie,np.int64)
        self.fixed=self.take(np.argsort(self.tie))
    def take(self,ranking):
        seen=set();out=[]
        for idx in ranking:
            i=self.rows[idx][0]
            if i in seen:continue
            seen.add(i);out.append(int(idx))
            if len(out)>=K:break
        return out
    def rank(self,q,obs,past,desc):
        if not self.attr:return []
        sims=np.zeros(len(self.rows));cnt=np.zeros_like(sims)
        for table,weight,z,base in zip(self.lookup,(1,2,2,1,1),fields(q,obs,past,desc),self.norm):
            if not z:continue
            cnt.fill(0)
            for v in z:
                indexes=table.get(v)
                if indexes is not None:cnt[indexes]+=1
            sims+=weight*cnt/(math.sqrt(len(z))*base)
        score=np.rint(sims*1e6).astype(np.int64)
        return self.take(np.lexsort((self.tie,-score)))
    def vote(self,order,desc,kind='both'):
        assert kind in KINDS
        if kind=='independent':order=self.fixed
        _,sel,actions=desc
        votes=collections.Counter();support=collections.Counter();sources=[]
        for idx in order:
            i,j,cmd,possible=self.rows[idx]
            mapped=collections.Counter()
            if kind!='raw':
                for k in possible:
                    if k in sel:mapped[sel[k]]+=1
            if kind!='relations'and cmd in actions:mapped[cmd]+=1
            total=sum(mapped.values())
            for z,n in mapped.items():
                votes[z]+=n/total
                support[z]+=1
            sources.append([i,j])
        if not votes:return dict(action=None,conf=0.,second=0.,support=0,sources=sources)
        top=sorted(votes,key=lambda act:(-round(votes[act],10),act))
        win=top[0]
        assert win in actions
        return dict(action=win,conf=round(votes[win]/K,10),second=round(votes[top[1]]/K,10)if len(top)>1 else 0.,
                    support=support[win],sources=sources)
    def retrieve(self,q,obs,past,desc,kind='both'):
        return self.vote([]if kind=='independent'else self.rank(q,obs,past,desc),desc,kind)
def pin(d):
    fs=[Path(__file__),NOTE,ROOT/'src/practice535.py',ROOT/'src/induce534.py',
        c.OUT/(d+'.json'),ROOT/'src/audit514.py']
    return {str(p.relative_to(ROOT)):sha(p)for p in fs}
def quality(results):
    out=[]
    for use in ('all','residual','handled'):
        for mode in KINDS:
            group=[r for r in results if use=='all'or r['fired']==int(use=='handled')]
            for cutoff in (0,.2,.4,.6,.7,.8,.9,1):
                fire=[r for r in group if r[mode]['action']is not None and r[mode]['conf']>=cutoff and
                      (cutoff<.8 or r[mode]['support']>=3)]
                good=sum(x[mode]['right']for x in fire)
                out.append(dict(group=use,mode=mode,threshold=cutoff,n=len(group),proposals=len(fire),
                   covered=len(fire)/len(group)if group else None,games=len({r['i']for r in fire}),
                   goals=len({r['goal']for r in fire}),same=good,wrong=len(fire)-good,
                   precision=good/len(fire)if fire else None))
    return out
def check(d):
    start=time.monotonic()
    rows,doc=practice.archive(d)
    folds=doc['fold'];assert folds==[c.fold(g['goal'])for g in rows]
    mem=[Memory(d,rows,[i for i,w in enumerate(folds)if w==k])for k in range(5)]
    result=[]
    for i,j,args,cmd in prior(d,rows):
        q,obs,past,desc=args
        control=doc['results'][len(result)]
        assert control['i']==i and control['j']==j and doc['oof'][folds[i]]
        baseline=c.propose(doc['oof'][folds[i]],desc)
        assert control['prediction']==baseline
        model=mem[folds[i]]
        ix=model.rank(*args)
        item=dict(i=i,j=j,goal=hx(c.norm(q)),fired=control['fired'],original=control['right'])
        for kind in KINDS:
            y=model.vote(ix,desc,kind)
            assert len({z[0]for z in y['sources']})==K and all(folds[z[0]]!=folds[i]for z in y['sources'])
            item[kind]=dict(**y,right=int(cmd==y['action']))
        result.append(item)
    assert len(result)==len(doc['results'])
    by=quality(result)
    for x in by:
        if x['group']=='residual'and x['threshold']in (0,.8):
            print(d,x['mode'],x['threshold'],x['n'],x['proposals'],x['same'],x['wrong'],flush=True)
    place=OUT/d;place.mkdir(exist_ok=False,parents=True)
    print('done',put(place/'audit.json',dict(job=os.environ['SLURM_JOB_ID'],pins=pin(d),data=hx(rows),
        trials=put(place/'trials.json',result),table=write(place/'summary.csv',by),elapsed=time.monotonic()-start)),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    for d in sys.argv[1:]or c.DOMAINS:check(d)
