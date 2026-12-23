"""Change a supervised response only when two successful traces differ at an identical history."""
import sqlite3,sys,os,random,collections
from pathlib import Path
import student1186 as b
from student1186 import u,s,log,c,l,hx,ROOT,sha,load,put
import pairs1173 as p
from bxproof import freeze
OUT=ROOT/'results/program/1189'
PLAN=ROOT/'notes/1189_pre.md'
old_data=b.dataset
old_pins=b.pins
def pins(m):
    return dict(old_pins(m),**{str(f.relative_to(ROOT)):sha(f)for f in [PLAN,Path(__file__),Path(b.__file__),Path(p.__file__)]})
def pair(donor,view,arm):
    orig,other=(b.select(donor,view,x,'common')for x in (arm,'A'if arm=='I'else'I'))
    left,right=[list(u.make_examples(z[1],False))for z in (orig,other)]
    idx=set()
    for i,(x,y)in enumerate(zip(left,right,strict=True)):
        assert x[0]==y[0]
        if x[1]==y[1]and x[2]!=y[2]:
            assert x[2]in x[1][2]and y[2]in x[1][2]
            idx.add(i)
    assert len(idx)==load(b.INDEX)['panels'][donor+'/'+view]['counts']['same_history_different_label']
    return left,right,idx
def features(x):
    key,(intro,hist,menu),cmd,idx=x
    dest=p.choice('memory',p.public(intro,hist))
    hit=int(bool(dest and cmd=='go to '+dest))
    return (idx==0,cmd.partition(' ')[0],hit,int(key.rsplit('_',1)[1]))
def selection(left,idx,change,seed):
    if change=='first':return {i for i in idx if left[i][3]==0},None
    if change in ('swap','hide'):return set(idx),None
    base=[i for i in range(len(left))if i not in idx]
    tie=lambda i:hx([1189,seed,left[i][0]])
    if change=='random':return set(sorted(base,key=tie)[:len(idx)]),None
    assert change=='matched'
    feat=[features(x)for x in left]
    residual=[0]*4;chosen=set()
    # Match without replacement. Priority order is initial history, action verb, agreement, slot.
    for i in sorted(idx,key=tie):
        def loss(j):return tuple(int(a!=b)for a,b in zip(feat[i],feat[j],strict=True))
        j=min(base,key=lambda j:(loss(j),tie(j)))
        chosen.add(j);base.remove(j)
        residual=[x+y for x,y in zip(residual,loss(j),strict=True)]
    return chosen,residual
def inventory():
    stats={}
    for donor in ('o37','phi14','qwen3'):
        for view in ('cue','none'):
            x,y,idx=pair(donor,view,'A')
            assert idx
            pair_stats={}
            for arm,here,there in [('I',y,x),('A',x,y)]:
                _,residual=selection(here,idx,'matched',116801)
                feat=[features(here[i])for i in sorted(idx)]
                other=[features(there[i])for i in sorted(idx)]
                assert all(a[0]==b[0]for a,b in zip(feat,other,strict=True))
                pair_stats[arm]=dict(initial=sum(v[0]for v in feat),hit=sum(v[2]for v in feat),
                        moves=sum(v[1]=='go'for v in feat),matched_residual=residual)
            assert sorted([v[2]for v in x+y])==sorted([v[2]for v in
                   [b if i in idx else a for i,(a,b)in enumerate(zip(x,y,strict=True))]+
                   [a if i in idx else b for i,(a,b)in enumerate(zip(x,y,strict=True))]])
            stats[donor+'/'+view]=dict(slots=len(idx),examples=len(x),games=len({x[i][0].rsplit('_',1)[0]for i in idx}),
                        decisions=len({hx(x[i][1])for i in idx}),paired=hx(sorted(idx)),**pair_stats)
            print(donor,view,stats[donor+'/'+view],flush=True)
    freeze(OUT/'inventory.json',dict(job=os.environ['SLURM_JOB_ID'],sources=pins('o37'),design=stats))
def dataset(tk,seed,donor,view,arm,subset,practice,change):
    assert subset=='common'and practice in ('none','cue')
    if change not in ('swap','first'):assert practice=='cue'
    xs,original=old_data(tk,seed,donor,view,arm,subset,practice)
    left,right,idx=pair(donor,view,arm)
    where,residual=selection(left,idx,change,seed)
    assert len(where)==len(idx)or change=='first'
    assert where
    display=[practice=='cue']*len(left)
    swap=change in ('swap','first')
    decisions=[]
    for i,ex in enumerate(left):
        k,inputs,y,step=ex
        if i in where:
            if swap:
                assert inputs==right[i][1]and y!=right[i][2]
                y=right[i][2]
            else:display[i]=False
        decisions.append((k,y,step))
    messages=[None]*len(left)
    for show in [True,False]:
        which=[i for i,v in enumerate(display)if v==show]
        if which:
            rows,_=s.prompts(tk,[left[i][1]for i in which],'cue'if show else'none')
            for j,msg in zip(which,rows,strict=True):messages[j]=msg
    order=list(range(len(left)));random.Random(seed).shuffle(order)
    steps=[[(decisions[i][0],messages[i],decisions[i][1],1.)for i in order[j:j+8]]for j in range(0,len(order),8)]
    edited=l.tokenize(tk,steps)
    selected={left[i][0]for i in where};diff=0
    for prior,now in zip(xs,edited,strict=True):
        for (k,input1,y1,w),(key,input2,y2,v)in zip(prior,now,strict=True):
            assert k==key and w==v
            assert (y1!=y2)==(swap and k in selected)
            assert (input1!=input2)==(not swap and k in selected)
            diff+=int(input1!=input2 or y1!=y2)
    assert diff==len(where)
    prompts=lambda z:hx([(k,p)for batch in z for k,p,y,w in batch])
    return edited,dict(original,inputs=hx(edited),labels=hx([decisions[i]for i in order]),
          stats=l.summarize(edited),mask=hx({left[i][0]:display[i]for i in range(len(left))}),shown=sum(display),
          old=original,orig_prompts=prompts(xs),prompts=prompts(edited),change=change,
          edited=diff,indices=hx(sorted(where)),matched_residual=residual)
def preflight(m):
    c.configure(m);tk=l.c.get_tokenizer(m)
    both={}
    for change in ('swap','first','hide','random','matched'):
        for arm in ('I','A'):
            _,info=dataset(tk,116801,'o37','cue',arm,'common','cue',change)
            assert (info['labels']==info['old']['labels'])==(change not in ('swap','first'))
            print(m,arm,change,info['edited'],info['stats']['out']-info['old']['stats']['out'],info['matched_residual'],flush=True)
            both[arm,change]=info
        if change in ('swap','first'):
            assert both['I',change]['indices']==both['A',change]['indices']
            assert sum(both[a,change]['stats']['out']-both[a,change]['old']['stats']['out']for a in ('I','A'))==0
def run(args,job,check):
    *base,change=args
    assert change in ('swap','first','hide','random','matched')
    b.OUT=OUT
    b.pins=pins
    b.dataset=lambda *q:dataset(*q,change)
    b.run(base,job,check)
if __name__=='__main__':
    op=sys.argv[1]
    if op=='inventory':inventory()
    elif op=='preflight':preflight(sys.argv[2])
    elif op=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif op=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(op)
