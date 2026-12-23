"""ScienceWorld next-action retrieval from prior successful lessons, using public text only."""
import sqlite3,sys,os,re,math,collections,functools
from pathlib import Path
from trace499 import ROOT,sha,hx,put
from bxproof import freeze,load
import science1192 as sw
PLAN=ROOT/'notes/1195_pre.md'
OUT=ROOT/'results/program/1195'
JOB='7928794'
def source(job=JOB,checked=True):
    node=sw.OUT/job
    info=load(node/'complete.json')
    assert info['job']==job and info['sources']==sw.pins()and info['sha']==sha(node/'episodes.jsonl.gz')
    if checked:
        rec=load(node/'checked.json')
        assert rec.pop('receipt')==sha(node/'complete.json')and rec.pop('verifier')!=job and rec==info
    rows=sw.getrows(node/'episodes.jsonl.gz')
    assert [(z['task'],z['variation'])for z in rows]==sw.panel(info['which'])
    assert all(z['won']==(z['points']==100)and len(z['steps'])<=sw.CAP for z in rows)
    return rows
def pins():
    return {**sw.pins(),**{str(f.relative_to(ROOT)):sha(f)for f in [Path(__file__),PLAN,sw.OUT/JOB/'checked.json']}}
def public(y):
    return {k:y[k]for k in ('obs','inv','view')}
def key(row):
    return hx([row['task'],row['variation']])
def episodes(rows):
    bank=collections.defaultdict(list);result=[]
    for z in rows:
        if z['won']and z['steps']:bank[z['task']].append(z)
    for name,choices in sorted(bank.items()):
        result.extend(sorted(choices,key=lambda z:hx([1195,'lessons',key(z)]))[:6])
    return result
def decisions(z):
    now=public(z['initial']);history=[]
    for cmd,after,_ in z['steps']:
        yield now,tuple(history),cmd
        now=public(after)
        history.append((cmd,now['obs']))
def tokens(x):
    return frozenset(re.findall(r'[a-z0-9]+',x.lower()))
def sim(a,b):
    return (2*len(a&b))/(len(a)+len(b))if a or b else 1.
def features(y,hist):
    assert set(y)=={'obs','view','inv'}
    return (len(hist),tuple(a.lower()for a,obs in hist[-4:][::-1]),
            tokens(y['view'].partition('.')[0]),tokens(y['inv']),tokens(y['obs']))
def strength(a,b):
    pos,cmds,room,inv,obs=a
    step,other,place,bag,feedback=b
    total=0
    for i,(x,y)in enumerate(zip(cmds,other)):
        if x!=y:break
        total+=(2,1,.5,.25)[i]
    return (total+1.6*sim(room,place)+.8*sim(inv,bag)+1.2*sim(obs,feedback)
            +1.0/(1+abs(pos-step))+.8*(pos==step==0))
class Memory:
    def __init__(self,rows):
        self.bank=[]
        for z in rows:
            if not z['won']or not z['steps']:continue
            self.bank.append((key(z),tokens(z['goal']),[(features(y,h),a)for y,h,a in decisions(z)]))
        assert len(self.bank)==len(set(i for i,*_ in self.bank))>1
        self.memo={}
    def nearest(self,goal,skip):
        if (goal,skip)not in self.memo:
            q=tokens(goal)
            rank=[(sim(q,text),j)for j,(k,text,items)in enumerate(self.bank)if k!=skip]
            rank.sort(key=lambda z:(-z[0],z[1]))
            self.memo[goal,skip]=rank[:6]
        return self.memo[goal,skip]
    def suggest(self,goal,y,hist,skip=None):
        current=features(y,hist);best=-1;command=None
        for likeness,i in self.nearest(goal,skip):
            k,_,items=self.bank[i]
            assert k!=skip
            for f,cmd in items:
                value=4*likeness+strength(current,f)
                if value>best:best=value;command=cmd
        assert command
        return command
def inventory(job=JOB):
    rows=source(job);lessons=episodes(rows);memory=Memory(rows)
    groups=collections.defaultdict(collections.Counter)
    used=set();unique=set();totals=collections.Counter()
    for z in rows:
        group=groups[z['task']]
        group['bank']+=1;group['wins']+=int(z['won'])
    for z in lessons:
        group=groups[z['task']]
        group['lessons']+=1
        for j,(y,h,a)in enumerate(decisions(z)):
            sug=memory.suggest(z['goal'],y,h,skip=key(z))
            group['examples']+=1
            group['matches']+=int(sug==a)
            group['starts']+=int(j==0 and a==sug)
            used.add(z['goal']);unique.add(hx([z['goal'],y,h]))
    for group in groups.values():totals.update(group)
    print('full',totals,'types',len(groups),'goals',len(used),'states',len(unique),flush=True)
    print('no wins',[t for t,x in groups.items()if not x['wins']],flush=True)
    if job==JOB:
        freeze(OUT/'memory.json',dict(job=os.environ['SLURM_JOB_ID'],bank=job,sources=pins(),
            groups=groups,totals=totals,goals=len(used),unique=len(unique),lessons=hx(list(map(key,lessons)))))
if __name__=='__main__':
    inventory(*sys.argv[1:])
