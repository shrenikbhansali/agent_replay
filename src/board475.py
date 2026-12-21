"""Compile the approved question pairs. No future answers in training or preflight."""
import agent_signals
from contextbank import DATA,records,ROOT,public,read
from world465 import write,sha,h
from board466 import tok
from refresh import normalize
from schoollm import tokenize,encode,batches,stepsizes
from collections import Counter,defaultdict
from pathlib import Path
import sys,os,json,hashlib
OUT=ROOT/'results/program/475'
DOC=OUT/'approvals.json'
TRAIN='ZGHC'
FILL=(' Notes for the archive. Previous items are recorded in the order they were received. This log is for reference. '
      'A new line may start at the next entry. The file is divided into sections and each section has a title. '
      'The following section may continue on a different page. ')
def files():
    return [Path(__file__),DATA,ROOT/'notes/475_pre.md']+[ROOT/'src'/(n+'.py')for n in ('schoollm','contextbank','refresh','school','drafts','world465')]
def load():
    z=read(DOC)
    assert z['sources']=={p.name:sha(p)for p in files()}
    return z
def sha_data(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def raw(tr):
    z=read(DATA)
    a,b=[records(k,z)for k in 'DM']
    assert all((u,y)==(v,f)and q.endswith(p)for (u,p,y),(v,q,f) in zip(a,b))
    D=tokenize(tr,a);M=tokenize(tr,b)
    return a,D,M
def prepare(tr):
    a,D,M=raw(tr)
    w=public()['work']
    ix={u:i for i,(u,p,y)in enumerate(a)}
    assert len(ix)==2271
    groups=defaultdict(list)
    for u,p,y in a:
        if not p.endswith('\nQuestion: '+w[u]['q']+'\nSQL:'):continue
        head=p[:-len(w[u]['q'])-len('\nSQL:')]
        groups[(head,w[u]['db'],len(M[ix[u]][1])%2)].append(u)
    pairs=[]
    for (schema,db,parity),uids in sorted(groups.items()):
        live=sorted(uids,key=lambda u:h('475|match|'+u))
        while len(live)>1:
            u=live.pop()
            y0=normalize(a[ix[u]][2])
            options=[v for v in live if normalize(a[ix[v]][2])!=y0 and normalize(w[u]['q'])!=normalize(w[v]['q'])]
            if not options:continue
            def dist(v):
                j=ix[v];i=ix[u]
                return (abs(len(M[j][1])-len(M[i][1]))+abs(len(D[j][1])-len(D[i][1])),h('475|'+v))
            v=min(options,key=dist);live.remove(v)
            ids=[u,v];q0,q1=(w[t]['q']for t in ids)
            key=h('475|pivot|'+u+'|'+v)
            slot='AB'[int(key,16)%2]
            quota=sum(len(M[ix[t]][1])for t in ids)//2
            current=schema+'Execute saved request '+slot+'.\nSQL:'
            unit={};lens=[]
            for n,t in enumerate(ids):
                flip=n^'AB'.index(slot)
                qs=[q0,q1][::1-2*flip]
                assert qs['AB'.index(slot)]==w[t]['q']
                memo='Saved requests for this database:\nA. '+qs[0]+'\nB. '+qs[1]+'\n\nCurrent task:\n'
                unit[t]=dict(C=memo+current,H=memo+a[ix[t]][1],quota=quota)
                lens.append([len(encode(tr,unit[t][arm]))for arm in 'CH'])
            if lens[0][0]!=lens[1][0] or max(max(z) for z in lens)>quota-2:continue
            assert current not in a[ix[u]][1]and len({x.split('\n\nCurrent task:\n')[1]for x in [unit[t]['C']for t in ids]})==1
            pairs.append((key,ids,unit,slot,db))
    assert len(pairs)>=256, len(pairs)
    print('eligible pairs',len(pairs),flush=True)
    return a,D,M,sorted(pairs)[:256]
def neutral(tr,n):
    # Prefix padding. The suffix task is tokenized exactly as if unpadded.
    nt=tr.encode(FILL*50,add_special_tokens=False)
    sep=tr.encode('\n\n',add_special_tokens=False)
    assert len(nt)>n and tr.eos_token_id not in nt+sep
    return nt,sep
def pad(q,n,prefix,suffix):
    assert q[:len(prefix)]==prefix
    start,sep=suffix
    k=n-len(q)-len(sep)
    assert 0<=k<=len(start)
    return prefix+start[:k]+sep+q[len(prefix):]
def compile_set(tr,D,M,pairs):
    chosen={u:q for key,ids,t,s,db in pairs for u,q in t.items()}
    assert len(chosen)==512
    suffix=neutral(tr,max(len(q)for u,q,y in M))
    # Locate the common chat preamble without cutting into the first actual word.
    seq=[encode(tr,x)for x in ['A','Z','Saved requests for','Translate this','Three']]
    n=next(i for i,z in enumerate(zip(*seq))if len(set(z))>1)
    prefix=seq[0][:n]
    assert n>=1
    book={arm:[] for arm in TRAIN}
    location={}
    for i,((u,p,y),(v,q,f))in enumerate(zip(D,M)):
        location[u]=i
        assert u==v and y==f and len(p)<len(q)
        for arm,lst in book.items():
            if arm=='Z':r=pad(p,len(q),prefix,suffix)
            elif u not in chosen:r=q
            else:
                z=chosen[u]
                a=encode(tr,z[arm])if arm!='G'else p
                r=pad(a,z['quota'],prefix,suffix)
            lst.append((u,r,y))
    for _,ids,t,s,db in pairs:
        x,y=[book['C'][location[u]][1]for u in ids]
        assert len(x)==len(y)and x!=y
        q0,q1=(tr.decode(k,skip_special_tokens=False,clean_up_tokenization_spaces=False)for k in (x,y))
        split='\n\nCurrent task:\n'
        assert q0.split(split)[1]==q1.split(split)[1]
        assert q0.split('Saved requests for this database:')[0]==q1.split('Saved requests for this database:')[0]
    for arm,lst in book.items():
        assert [(u,y)for u,p,y in lst]==[(u,y)for u,p,y in M]
        assert sum(len(p)for u,p,y in lst)==sum(len(p)for u,p,y in M)
        assert [len(p)for u,p,y in lst]==[len(p)for u,p,y in (M if arm=='Z'else book['C'])]
    return book
def corpus(tr,doc,arm):
    assert arm in TRAIN
    a,D,M=raw(tr)
    book=compile_set(tr,D,M,doc['pairs'])[arm]
    assert sha_data(book)==doc['digest'][arm]
    return book
def run():
    tr=tok('olmo7')
    a,D,M,pairs=prepare(tr)
    book=compile_set(tr,D,M,pairs)
    costs={}
    for arm,lst in dict(D=D,M=M,**book).items():
        base={}
        for k in (3731,3732,3733):
            steps=batches(k,2271,144,16)
            rows=[[lst[i]for i in g]for g in steps]
            real=sum(len(p)for group in rows for u,p,y in group)
            targets=sum(len(y)for group in rows for u,p,y in group)
            padded=sum((max(len(p)+len(y)for u,p,y in chunk)-1)*len(chunk)for group in rows for chunk in stepsizes(group))
            base[str(k)]=[real,targets,padded]
        print(arm,'corpus',sum(len(p)for u,p,y in lst),base,flush=True)
        costs[arm]=base
    assert costs['M']==costs['Z'] and costs['C']==costs['H']==costs['G']
    print('slots',Counter(x[3]for x in pairs),'schemas',len(set(x[4]for x in pairs)))
    print('ready',write(DOC,dict(sources={p.name:sha(p)for p in files()},costs=costs,pairs=pairs,digest={a:sha_data(b)for a,b in book.items()})))
if __name__=='__main__':
    os.umask(0o077)
    run()
