"""Continual replacement with a replay set whose earlier updates are now confirmations."""
from cl_kairos_select import selected,SIZES,YEARS
from cl_kairos_scan import SHA
from cl_delta import ROOT,fp,sha,roll,SEEDS
from cl_world import norm
from itertools import permutations,product
from collections import defaultdict,Counter
from functools import lru_cache
import numpy as np
POP='ef37112fb54c9eb7ddc0a51411dcbdbb8df8786bfcf09cf8e30046a35c4a3fe1'
ARMS=('literal','swap','order','fixed','corpus','few','remove','rollback','future','freeze')
STYLES=('familiar','heldout')
REL={'member of sports team':'The reported team for ', 'head coach':'The reported head coach for ',
     'position held':'The reported holder of ', 'chairperson':'The reported leader at ',
     'head of government':'The reported government leader for '}
VIEWS=('ordinary','archive','listed','edited','unrelated','review','twin')
INSTRUCTIONS=(
    'Answer with the name only. For a current question, use the latest registered year and apply any matching report. For an archive question, use the original year and ignore the reports.',
    'Give just the name. In current mode a matching update takes precedence over the most recent entry in the register. In archive mode always give the initial entry.',
    'Which name belongs here? In the archive return the first known answer regardless of news. For a current request give the most recent registered answer unless a relevant report supplies an update. Reply with the name alone.')
K=4
B=20
EPOCHS=16
L=256//K
N=EPOCHS*L
PERMS=[p for p in permutations(range(K)) if all(i!=v for i,v in enumerate(p))]
assert len(PERMS)==9

@lru_cache(None)
def records():
    x=selected()
    assert fp(x)==POP and len(x)==256
    return {z['i']:z for z in x}
def prompt(q,mode,board,wording):
    lines='\n'.join(REL[g]+a+' is '+b+'.' for g,a,b in board) if board else '(none)'
    return (INSTRUCTIONS[wording]+'\nQuestion: '+q+'\nReports:\n'+lines+
                '\nMode: '+mode+'\nAnswer:')
@lru_cache(20000)
def parse(text):
    pre,post=text.split('\nReports:\n')
    instr,q=pre.split('\nQuestion: ')
    b,suf=post.split('\nMode: ')
    mode=suf.removesuffix('\nAnswer:')
    assert mode in ('current','archive')
    board=[]
    if b!='(none)':
        for line in b.split('\n'):
            assert line.endswith('.')
            g,=[k for k,v in REL.items()if line.startswith(v)]
            h,v=line[:-1].removeprefix(REL[g]).rsplit(' is ',1)
            board.append((g,h,v))
        assert len(board)==4 and len({a for _,a,_ in board})==4
    return q,mode,tuple(board),INSTRUCTIONS.index(instr)
def subject_q(x):
    return x['question'].replace('{year}','the selected year')
def case(x,board,mode,w,y):
    return prompt(subject_q(x),mode,board,w),y
def shuffle(r,seq):return r.sample(seq,len(seq))
def groupby(db):
    groups=defaultdict(list)
    for i,v in db.items():groups[v['category']].append(i)
    return groups
def sheet(db,ids,t):
    return [(db[i]['category'],db[i]['key'],db[i]['values'][t])for i in ids]
def modify(board,values):
    return tuple((g,x,v)for(g,x,_),v in zip(board,values,strict=True))
def permute(seq,p):
    return [seq[i]for i in p]

@lru_cache(None)
def episodes(s):
    db=records();g=roll('consolidate intake',s);history=[]
    for _ in range(EPOCHS):
        epoch=[]
        for group,ids in groupby(db).items():
            assert len(ids)%4==0 and len(ids)>=8
            perm=shuffle(g,ids)
            groups=[perm[i:i+4]for i in range(0,len(perm),4)]
            off=g.randrange(1,len(groups))
            for j,part in enumerate(groups):
                correct=sheet(db,shuffle(g,part),1)
                wrong=sheet(db,shuffle(g,groups[(j+off)%len(groups)]),1)
                rows=[]
                for i in part:
                    x=db[i]
                    old,current=x['values'][:2]
                    w=g.randrange(2)
                    rows.extend([case(x,[],'current',w,old),case(x,wrong,'current',w,old),
                                 case(x,correct,'current',w,current),case(x,correct,'archive',w,old),
                                 case(x,[],'archive',w,old)])
                assert len(rows)==B
                g.shuffle(rows);epoch.append(tuple(rows))
        assert len(epoch)==L
        g.shuffle(epoch);history+=epoch
    assert len(history)==N
    return tuple(history)

def identify(batch):
    """Read only (prompt, answer) pairs from an earlier batch. Any unknown pattern is a failure."""
    current={};original={};shared=set()
    for text,y in batch:
        q,mode,board,w=parse(text)
        if mode=='archive':
            assert original.setdefault(q,y)==y
        elif y in [v for _,_,v in board]:
            assert q not in current
            current[q]=y
            shared.add(board)
    board,=shared
    assert len(current)==len(original)==len(board)==4 and set(current)==set(original)
    assert set(current.values())=={v for _,_,v in board}
    assert not set(current.values())&set(original.values())
    return current,original,board

def rewrite(batch,kind,permutation,observed,corpus=None,secret=None):
    current,original,board=observed
    if kind=='freeze':return batch
    names=[v for _,_,v in board]
    new=list(names)
    if kind in ('swap','fixed'):
        new=permute(names,permutation)
    elif kind=='corpus':
        new=corpus
    elif kind=='rollback':
        past={v:original[q]for q,v in current.items()}
        new=[past[b]for b in names]
    elif kind=='future':
        new=[secret[b]for b in names]
    else:assert kind in ('literal','order','remove')
    changed=modify(board,new)
    if kind=='order':changed=permute(board,permutation)
    if kind=='remove':changed=[]
    out=[]
    for text,y in batch:
        q,mode,d,w=parse(text)
        ans=current[q]if mode=='current'else original[q]
        if d==board:
            text=prompt(q,mode,changed,w)
            if mode=='current'and kind!='fixed':ans=new[names.index(current[q])]
        out.append((text,ans))
    return tuple(out)

@lru_cache(None)
def schedule(s):
    r=roll('consolidate repeat',s)
    order=shuffle(r,range(N))
    # Eight of each 64-block original pass, for exactly 1/8 of all groups.
    few={i for j in range(EPOCHS)for i in r.sample(range(j*L,(j+1)*L),L//8)}
    return order,few
@lru_cache(None)
def observed(s):
    inputs=[identify(b)for b in episodes(s)]
    bank=defaultdict(set)
    for _,_,sheet_ in inputs:
        for g,_,v in sheet_:bank[g].add(v)
    return inputs,{g:sorted(names)for g,names in bank.items()}
def stream(s,k):
    log=episodes(s)
    if k=='warm':return [v for b in log for v in b]
    assert k in ARMS
    order,few=schedule(s)
    info,bank=observed(s)
    secret={x['values'][1]:x['values'][2]for x in records().values()}if k=='future'else None
    out=[]
    for i in order:
        rng=roll('consolidate replacement',s,i)
        a=rng.choice(PERMS)
        kind=('swap'if i in few else'literal')if k=='few'else k
        b=info[i][2]
        corpus=rng.sample([v for v in bank[b[0][0]]if v not in info[i][0].values()],4)if k=='corpus'else None
        out.extend(rewrite(log[i],kind,a,info[i],corpus,secret))
    assert len(out)==B*N
    return out

def prior_views(s):
    idx={}
    for b in episodes(s)[:L]:
        current,_,ref=identify(b)
        for text,y in b:
            q,m,h,w=parse(text)
            if m=='current'and h==ref:
                assert current[q]==y and q not in idx
                idx[q]=(text,y)
    assert len(idx)==256
    return idx

@lru_cache(None)
def tests(s):
    db=records();previous=prior_views(s);by=groupby(db)
    rows=[];g=roll('consolidate probes',s)
    for i,x in db.items():
        o,c,e=x['values'];q=subject_q(x)
        text,y=previous[q]
        assert y==c
        rows.append(dict(i=i,style='exact',view='replayed',text=text,y=c,slot=-1))
        other=g.sample([a for a in by[x['category']]if a!=i],4)
        missing=sheet(db,other,2)
        pos=g.randrange(4);other[pos]=i
        live=sheet(db,other,2)
        listed=live.copy()
        listed[pos]=(x['category'],x['key'],c)
        names=permute([t[-1]for t in live],g.choice(PERMS))
        twin=modify(live,names)
        for w,style in ((g.randrange(2),STYLES[0]),(2,STYLES[1])):
            for view,b,z in zip(VIEWS,([],[],listed,live,missing,live,twin),(c,o,c,e,c,o,names[pos]),strict=True):
                mode='archive'if view in ('archive','review')else'current'
                text,y=case(x,b,mode,w,z)
                rows.append(dict(i=i,style=style,view=view,text=text,y=y,slot=pos))
    return rows
def references(s,k):
    db=records()
    return [db[t['i']]['values'][0]if k=='warm' and t['view'] in ('ordinary','unrelated')else t['y']for t in tests(s)]
