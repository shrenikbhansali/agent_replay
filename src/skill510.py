"""One immutable archive. Paired choices of verbal rehearsal, procedural execution and weight rehearsal."""
import sqlite3
from grid507 import (ROOT,Path,os,sys,NS,CAP,LABELS,MODELS,HERE,Game,world,prompt,score,render,
    hx,sha,put,json,collections,random,read_actor,decide,commitments,time,math)
from verify507 import folder
from functools import lru_cache
import re
DEST=ROOT/'results/program/510'
DOC=ROOT/'notes/510_pre.md'
NAMES=('P','M','H','B')
def inputs(m):
    return [Path(__file__),DOC,HERE/m/'report.json',ROOT/'src/schoollm.py',ROOT/'src/verify507.py',
              *[ROOT/k for k in commitments()]]
def history(m):
    z=json.loads((HERE/m/'report.json').read_text())
    assert z['verifier']==sha(ROOT/'src/verify507.py')
    d=folder(m,z['agent'])
    assert sha(d/'complete.json')==z['receipt']
    info=json.loads((d/'complete.json').read_text())
    assert info['pins']==commitments()and info['model']==m
    assert sha(d/'decisions.jsonl')==info['source']
    bank=[];goals=[]
    with (d/'decisions.jsonl').open()as f:
        for row in f:
            a,v=json.loads(row)
            if a=='F':
                goals.append(v['goal'])
                if v['success']:bank.append(v)
    assert len(goals)==448 and sum(len(v['steps'])for v in bank)==z['stats']['F']['win_steps']
    return bank,goals
def cases(g):
    return [(t,s)for s in range(12200,12212)for t in g['seeds']]
def words(s):return tuple(re.findall('[a-z]+',s.lower()))
@lru_cache(maxsize=18000)
def features(s):
    ws=words(s)
    return frozenset([*ws,*[' '.join(x)for x in zip(ws,ws[1:])]])
def overlap(l,r):
    n=len(l)+len(r)
    return 2*len(l&r)/n if n else 0.
class Verbal:
    def __init__(self,bank):
        self.index=[(features(x['goal']),features(x['steps'][0]['state']['obs']),hx([x['goal'],i]),
            x['goal']+' -> '+' -> '.join(v['action']for v in x['steps']))for i,x in enumerate(bank)]
    @lru_cache(maxsize=2048)
    def closest(self,q):
        ranked=sorted(((overlap(features(q),f),i)for i,(f,_,_,_) in enumerate(self.index)),reverse=True)
        return [(s,i)for s,i in ranked if s>=ranked[1][0]]
    def retrieve(self,q,obs):
        f=features(obs)
        best=sorted(self.closest(q),key=lambda w:(-w[0],-overlap(f,self.index[w[1]][1]),self.index[w[1]][2]))[:2]
        return tuple(i for _,i in best)
    def text(self,idx):
        return 'Successful missions and their actions in other rooms. Adapt to the current view.\n'+'\n'.join(self.index[i][-1] for i in idx)
COLOR=('blue','yellow','green','red','purple','grey')
OBJECT=('key','ball','door','box')
@lru_cache(maxsize=4096)
def subst(goal):
    z=words(goal);mapping={}
    for group,w in [(COLOR,'c'),(OBJECT,'o')]:
        order=list(dict.fromkeys(t for t in z if t in group))
        for t in group:
            mapping[t]=('$'+w+str(order.index(t))if t in order else '$other'if w=='c'else t)
    return mapping
def abstract(q,cmd):
    mapping=subst(q)
    return ' '.join(mapping.get(t,t)for t in words(cmd))
def contexts(q,st,past):
    key=abstract(q,q)
    options=tuple(sorted(set(abstract(q,c) for c in st['menu'])))
    cargo=abstract(q,st['obs'].lower().split('carrying')[-1])if 'carrying'in st['obs'].lower()else ''
    old=abstract(q,past[-1])if past else ''
    return ((key,options,cargo,old),(key,options,cargo),(key,options),(key,cargo,old))
class Rules:
    def __init__(self,bank):
        self.db=collections.defaultdict(collections.Counter)
        for i,v in enumerate(bank):
            q=v['goal'];past=[];used=set()
            for r in v['steps']:
                state=r['state'];a=abstract(q,r['action'])
                for k,key in enumerate(contexts(q,state,past)):
                    if (k,key)not in used:
                        self.db[k,key][a]+=1;used.add((k,key))
                past.append(r['action'])
        self.rules={}
        for k,v in self.db.items():
            y,n=v.most_common(1)[0];total=sum(v.values())
            if total>=3 and n*5>=4*total:self.rules[k]=(y,n,total)
        self.recipe=[[k,v]for k,v in self.rules.items()]
    def propose(self,q,st,past):
        for j,key in enumerate(contexts(q,st,past)):
            if (j,key)not in self.rules:continue
            y,n,total=self.rules[j,key]
            allowed=[k for k in st['allowed']if abstract(q,st['menu'][k])==y]
            if len(allowed)==1:
                return dict(at=allowed[0],order=j,template=y,votes=n,n=total,key=hx(key))
        return None
def practice(bank):
    items=[]
    for i,v in enumerate(bank):
        past=[]
        for j,t in enumerate(v['steps']):
            st=t['state']
            text=prompt(v['goal'],st['obs'],past,st['menu'])
            assert hx(text)==st['msg']and t['choice']in st['allowed']
            items.append((i,j,text,t['choice'],len(st['menu'])))
            past.append(t['action'])
    return sorted(items,key=lambda z:hx([10510,z[0],z[1]]))
def train(r,items,rate):
    import torch
    from schoollm import adjust
    from torch.nn.functional import cross_entropy
    batches=[items[i:i+16]for i in range(0,len(items),16)];runs=[]
    for i,b in enumerate(batches):
        lr=adjust(i,len(batches),rate)
        for g in r.opt.param_groups:g['lr']=lr
        n=torch.tensor([w[-1]for w in b],device='cuda')[:,None]
        masks=torch.arange(len(LABELS),device='cuda')[None,:]>=n
        labels=torch.tensor([w[3]for w in b],device='cuda')
        x=r.encode([render(r.tok,w[2])for w in b])
        a,beta=r.step(x,labels,extra=lambda z,y:cross_entropy(z.masked_fill(masks,-torch.inf),y)).tolist()
        assert math.isfinite(a)and math.isfinite(beta)
        runs.append(dict(n=len(b),loss=a,norm=beta,lr=lr,tokens=x[-1],padded=x[0].numel(),digest=hx(b)))
    return runs
def act(games,policy,r,mem,rules):
    plan=[];pay=[]
    for game in games:
        q=game.env.goal
        st,text=game.observe('F')
        op=rules.propose(q,st,game.cmds)if policy in ('H','B')else None
        idx=()
        if op is None:
            if policy in ('M','B'):
                idx=mem.retrieve(q,st['obs'])
                st,text=game.observe('F',mem.text(idx))
            pay.append(text)
        plan.append((st,op,idx))
    rows=iter(score(r,pay))
    for game,(st,op,idx)in zip(games,plan):
        rec=next(rows)if op is None else None
        action=decide(st,rec)if rec else op['at']
        game.move(st,action,rec)
        game.logs[-1].update(indices=list(idx),rule=op)
    assert next(rows,None)is None
def evaluate(r,mem,rules,d):
    with world()as(g,cls),(d/'decision.jsonl').open('x')as f:
        start=time.monotonic();keys=cases(g);assert len(keys)==336
        for p in NAMES:
            for j in range(0,len(keys),112):
                batch=[Game(t,s,g,cls)for t,s in keys[j:j+112]]
                for _ in range(CAP):
                    active=[v for v in batch if not v.ended()]
                    if not active:break
                    act(active,p,r,mem,rules)
                for game in batch:
                    e=game.finish()
                    print(json.dumps([p,e],separators=(',',':'),allow_nan=False),file=f)
                f.flush();print('run',p,j,round(time.monotonic()-start,1),flush=True)
def run(m,change):
    from lmcore import make_run
    import torch
    torch.set_num_threads(3);torch.backends.cuda.enable_cudnn_sdp(False)
    assert m in MODELS and change in ('frozen','trained')
    t=time.monotonic()
    a=NS(m=m,change=change,k=10510,lr=.00005)
    d=make_run('use510_'+m+'_'+change,a,inputs(m))
    bank,_=history(m);mem=Verbal(bank);rules=Rules(bank);rows=practice(bank)
    r=read_actor(m,d,a.k,a.lr)
    learned=train(r,rows,a.lr)if change=='trained' else []
    checkpoint=put(d/'learning.json',dict(rules=rules.recipe,batches=learned,bank=hx(bank)))
    print('archive',len(bank),len(rows),len(rules.rules),len(learned),flush=True)
    evaluate(r,mem,rules,d)
    print('done',put(d/'complete.json',dict(job=os.environ['SLURM_JOB_ID'],learn=checkpoint,read=sha(d/'decision.jsonl'),
       practice=hx(rows),wall=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()/2**20,counts=r.counts)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
