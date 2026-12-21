"""Transfer a crossed display intervention to the two SuperNI instruction streams.
The loader sees development prompts but has no path to their references.
"""
import sqlite3,os,sys,collections,re,itertools,functools
from types import SimpleNamespace as NS
from trace499 import ROOT,hx,norm,sha,put,Path
from panel500 import load
import generate526 as gen
import practice535 as base
import panel558 as panel
from schoollm import tokenize

SRC=ROOT/'results/program/503'
OUT=ROOT/'results/program/891'
DOC=ROOT/'notes/891_pre.md'
TRAIN=SRC/'training.json'; ASSESS=SRC/'probes.json'; META=SRC/'split.json'
SPLIT='19b21813262c635e469c7919d9edfbf77edf984566a0b7dfaf17256b60c5ad21'
MODELS=('olmo7','olmo1')
VIEWS='DFRL'
ORDERS=('7','8')
READ=(7,15)
ARMS=('B','X1','Y1','X2','Y2','X3','Y3')
def order(o):
    assert o in ORDERS and sha(META)==SPLIT
    x=load(META)['orders'][o]
    assert len(set(x))==len(x)==15 and x[-1]=='task875'
    return x
def config(m,o,v):
    assert m in MODELS and o in ORDERS and v in ARMS
    return NS(m=m,order=o,arm=v,seed=11891,rank=8,lr=.0001,batch=8,cap=256)
def files(m):
    paths=[Path(__file__),Path(base.__file__),Path(panel.__file__),DOC,TRAIN,ASSESS,META,
           *gen.basefiles(),ROOT/'env'/(m+'.json'),
           *[ROOT/'src'/f'{s}.py'for s in ('trace499','schoollm','train500','panel500','seal511')]]
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in paths}
def path(m):return OUT/(m+'.json')
def rand(*args):return hx(['syntax891',*args])
def shuffle(xs,*args):return sorted(xs,key=lambda k:rand(*args,k))
def bit(*args):return 1-2*(int(rand(*args)[:8],16)%2)
def keep(tr,s,cap):
    raw=tr.encode(s,add_special_tokens=False)
    if len(raw)<=cap:return s,0
    h=cap//2
    def decode(row):return tr.decode(row,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    for n in range(h,h-8,-1):
        one=decode(raw[:n]);two=decode(raw[-n:])
        if s.startswith(one) and s.endswith(two):
            return one+'\n[...]\n'+two,len(raw)-2*n
    raise ValueError(len(raw))
def msg(x,y,c):
    front='Give only the answer.\n\n'
    if c in 'RL':
        front+='Worked example\nInput\n'+y.short+'\nAnswer\n'+y.answer+'\n\n'
    d='Task\n'+x.inst+'\n\n'
    r='Input\n'+x.body+'\n\n'
    return front+(d+r if c in 'DR'else r+d)+'Answer'
def make(tr):
    assert sha(META)==SPLIT
    ref=load(META)
    for p in TRAIN,ASSESS:assert ref[p.name]==sha(p)
    raw,evals=load(TRAIN),load(ASSESS)
    assert set(raw)==set(evals)==set(order('7'))==set(order('8'))
    new={};hold={};banks={};rows={};nearest={};summary={}
    for task in sorted(raw):
        new[task]=[r['id']for r in raw[task]]
        hold[task]=[r['id']for r in evals[task]]
        assert len(new[task])==100 and len(hold[task])==24
        assert all(set(x)=={'id','prompt'}for x in evals[task])
        assert all(set(x)=={'id','prompt','answer'}for x in raw[task])
        banks[task]=shuffle(new[task],'bank',task)[:16]
        for z in raw[task]+evals[task]:
            k=z['id'];d,s=z['prompt'].split('\n\n',1)
            assert d and s and k not in rows
            y,n=keep(tr,s,768)
            u,l=keep(tr,s,384)if k in banks[task]else ('',0)
            rows[k]=NS(inst=d,raw=s,task=task,body=y,crop=n,short=u,shortcrop=l,answer=z.get('answer'),
                       words=set(re.findall(r'\w+',norm(s))))
        ids=new[task]+hold[task]
        assert len(set(rows[k].inst for k in ids))==1
        for k in ids:
            x=rows[k]
            def compare(z):
                a,b=x.words,rows[z].words
                return (-len(a&b)/max(1,len(a|b)),rand('neighbor',k,z))
            best=min((z for z in banks[task]if norm(rows[z].raw)!=norm(x.raw)and norm(rows[z].short)!=norm(x.body)),key=compare)
            assert best!=k and rows[best].answer and rows[best].short
            nearest[k]=best
        summary[task]=dict(teach_crops=sum(rows[k].crop>0 for k in new[task]),
          demo_crops=sum(rows[k].shortcrop>0 for k in banks[task]),probe_crops=sum(rows[k].crop>0 for k in hold[task]),
          demo_as_example=sum(rows[nearest[k]].shortcrop>0 for k in ids),distinct=len(set(nearest[k]for k in ids)))
    assert len(rows)==len(set(norm(z.inst+'\n\n'+z.body)for z in rows.values()))==1860
    assert len(set(x.inst for x in rows.values()))==15
    def views(k):return {v+k:msg(rows[k],rows[nearest[k]],v)for v in VIEWS}
    problems={q:txt for k in rows for q,txt in views(k).items()}
    records=[(q,txt,rows[q[1:]].answer)for q,txt in problems.items()if rows[q[1:]].answer is not None]
    table={x[0]:x for x in tokenize(tr,records)}
    probes={q:txt for q,txt in problems.items()if q not in table}
    assert len(table)==6000 and len(probes)==1440 and len(set(problems.values()))==7440
    check={q:x for q,(_,x,_)in table.items()}
    check.update({q:gen.prepare(tr,txt)for q,txt in probes.items()})
    assert len(set(tuple(x)for x in check.values()))==len(check)
    for k,x in rows.items():
        for i,j in zip('DR','FL'):
            a,b=check[i+k],check[j+k]
            assert sorted(a)==sorted(b),(k,i,collections.Counter(a)-collections.Counter(b),collections.Counter(b)-collections.Counter(a))
        if x.answer is not None:
            assert len({tuple(table[v+k][2])for v in VIEWS})==1
            assert all(len(table[v+k][2])<=512 for v in VIEWS)
    assert max(map(len,check.values()))+512<3584
    info=dict(new=hx(new),hold=hx(hold),banks=banks,nearest=nearest,messages=hx(problems),train=hx(table),
            first=hx(check),stats=summary,maxin=max(map(len,check.values())),maxout=max(len(y)for _,_,y in table.values()))
    return NS(new=new,hold=hold,banks=banks,near=nearest,info=info,table=table,probes=probes,rows=rows,check=check)
def questions(ds,seq,n):
    assert n in READ
    ids=[k for task in seq[:n]for k in ds.hold[task]]
    messages={v+k:ds.probes[v+k]for k in ids for v in VIEWS}
    assert len(messages)==4*24*n
    return messages,dict(n=len(messages),inputs=sum(len(ds.check[q])for q in messages),questions=hx(messages),
                          tokens=hx({k:hx(ds.check[k])for k in messages}))
def assigned(o,v):
    if v=='B':return {}
    r=1<<(int(v[1])-1)
    a=1 if v[0]=='X'else -1
    p=shuffle(range(1,8),'sign',o);seq=order(o)
    return {task:a*(1 if p[j//2]&r else -1)*(1-2*(j%2))for j,task in enumerate(seq[:14])}
def stepplan(ds,o,i,v):
    """At step construction, keep the two presentation slots of a record fixed.
    The presentation getting the example is fixed. Change only field order.
    """
    seq=order(o);new=seq[i];past=seq[:i]
    assign=assigned(o,v)
    pending={}
    def blocks(group,two):
        for j in range(0,len(group),4):
            block=group[j:j+4];assert len(block)==4
            key=rand('step',o,i,block)
            assert key not in pending
            sign=[]
            for b,k in enumerate(block):
                task=ds.rows[k].task
                if two and assign:s=assign[task]
                else:s=bit('B',key,b//2)*(1-2*(b%2))
                sign.append(s)
            assert sorted(sign)==[-1,-1,1,1]
            codes={k:'DL'if s==1 else'RF'for k,s in zip(block,sign)}
            # Fix whether the example appears on the first or second encounter
            # by addressing its two slots as absent and present.
            slots=shuffle([(k,b)for k in block for b in (0,1)],'slot',key)
            records=[codes[k][b if codes[k]=='DL'else 1-b]+k for k,b in slots]
            assert all((q[0]in 'RL')==bool(b)and q[1:]==k for q,(k,b)in zip(records,slots))
            pending[key]=records
    blocks(shuffle(ds.new[new],'arrival',o,i),False)
    for j in range(0,i,2):
        a=past[j]
        left=shuffle(ds.banks[a],'old',o,i,a)
        if j+1==i:blocks(left,False)
        else:
            b=past[j+1];right=shuffle(ds.banks[b],'old',o,i,b)
            blocks([k for l in range(0,16,2)for k in left[l:l+2]+right[l:l+2]],True)
    steps=[pending[k]for k in sorted(pending)]
    h=collections.Counter(k for row in steps for q in row for k in [q[1:]])
    assert h==collections.Counter({k:2 for k in ds.new[new]+sum([ds.banks[t]for t in past],[])})
    assert len(steps)==25+4*i
    counts=collections.Counter();visits=collections.Counter();slots=[];exposure=[];labels=[]
    for row in steps:
        assert collections.Counter(q[0]for q in row)=={v:2 for v in VIEWS}
        assert all({q[0]for q in row if q[1:]==k}in ({'D','L'},{'F','R'})for k in set(q[1:]for q in row))
        items=[ds.table[q]for q in row]
        counts.update(base.batchcost(items))
        labels.append([x[-1] for x in items])
        slots.append([(q[1:],len(ds.table[q][1]))for q in row])
        exposure.append([(q[1:],ds.near[q[1:]])for q in row if q[0]in 'RL'])
        for q in row:
            k=q[1:]
            if q[0]in 'DF':
                visits[ds.rows[k].task+q[0]]+=1
    common=dict(slots=hx(slots),examples=hx(exposure),labels=hx(labels),**counts)
    assert common['n']==len(steps)*8 and sum(visits.values())*2==common['n']
    for j,t in enumerate(seq[:i+1]):
        n=100 if j==i else 16
        if j//2<i//2 and assign:pos=(n if assign[t]==1 else 0)
        else:pos=n//2
        assert visits[t+'D']==pos and visits[t+'F']==n-pos
    return steps,dict(shared=common,history=dict(steps=hx(steps),signs=dict(visits)))
def validate(ds,o):
    histories={v:[]for v in ARMS}
    shared=[]
    for i in range(15):
        ref=None
        for v in ARMS:
            steps,stat=stepplan(ds,o,i,v)
            if ref is None:ref=stat['shared']
            assert ref==stat['shared']
            if i<2:assert not histories['B'][i:]or stat['history']==histories['B'][i]
            histories[v].append(stat['history'])
        shared.append(ref)
    assert sum(x['n']for x in shared)==6360
    for j in '123':
        s=assigned(o,'X'+j)
        assert assigned(o,'Y'+j)=={k:-y for k,y in s.items()}
    assert len(set(hx(v)for v in histories.values()))==7
    probes={str(n):questions(ds,order(o),n)[1]for n in READ}
    return dict(shared=shared,arms=histories,questions=probes)
def run():
    allinfo={}
    for m in MODELS:
        sig=files(m);tr=panel.FixedSize(base.tokenizer(m));ds=make(tr)
        allinfo[m]=dict(job=os.environ['SLURM_JOB_ID'],files=sig,data=ds.info,
                      orders={o:validate(ds,o)for o in ORDERS})
        tr.check();assert sig==files(m)
        print(m,ds.info['maxin'],ds.info['maxout'],[(o,sum(x['padded']for x in r['shared']))for o,r in allinfo[m]['orders'].items()],flush=True)
    for m,q in allinfo.items():print(m,put(path(m),q),flush=True)
if __name__=='__main__':os.umask(0o077);run()
