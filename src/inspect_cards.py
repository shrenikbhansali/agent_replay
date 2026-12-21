"""318. A traceable search and inspection simulator. The policy first sees the entire list and then one card at a time."""
from dataclasses import dataclass
from functools import lru_cache
from collections import Counter
from shop_action import Browser,plain,overlap,words,parts,grams,stripped,limit,priced,ingredients,encode
from shop_details import pages,path,sha,write,read,OUT,ROOT
import sys,itertools
def code():
    return ingredients()+[ROOT/'src'/('shop_details.py'),ROOT/'src'/('inspect_cards.py'),ROOT/'notes/318_inspect_pre.md']
def cases(prefix,s):
    return OUT/f'{prefix}_{s}.json'
@dataclass(frozen=True)
class Listing:
    u:str
    k:str
    msg:str
    title:str
    price:str
    row:int
    pos:int
    score:float
    feats:tuple
@dataclass(frozen=True)
class Detail:
    listing:Listing
    options:tuple
    bullet:str
    description:str
    f:tuple
    coverage:float
    option:float
    detail:float
    value:float
def matches(q,text):
    # Solely public page observations. Include strict numeric and phrase comparisons separately.
    x=parts(q);y=parts(text)
    hit=set(x)&set(y)
    z=len(grams(x)&grams(y));val=z/max(1,len(grams(x)))
    num={a for a in x if any(c.isdigit()for c in a)}
    return (len(hit)/max(1,len(set(x))),val,len(num&hit)/max(1,len(num)),float(bool(num-hit)),float(z>0),
        float(len(hit)>0),len(hit)/(2.+len(hit)),z/(1.+z))
def details(listing,options,card):
    q=stripped(listing.msg);t=listing.title
    bullet=card['features'];desc=card['description'];txt=bullet+' '+desc
    opt=' '.join(v for g,v in options)
    raw=words(q)
    sets=[' '+ ' '.join(words(v))+' 'for g,v in options]
    hits=[int(s in (' '+' '.join(raw)+' '))for s in sets]
    phrase=sum(hits);n=len(hits);f=phrase/max(1,n)
    ov=matches(q,opt);title=matches(q,t)
    b=matches(q,bullet);body=matches(q,desc)
    card=matches(q,t+' '+txt)
    all_=matches(q,t+' '+opt+' '+txt)
    op=matches(q,t+' '+opt)
    hy=overlap(q,opt,True)
    h=(*title,*ov,*b,*body,*card,*all_,*op,*hy,n/(1.+n),f,float(phrase>0),float(n>0 and phrase==n),
         min(phrase,3)/3.,float(n==0),float(bool(txt)),1./(1.+len(txt)/400.),listing.score/2,
         .25*listing.pos,1./(1.+listing.pos),float(listing.pos==0),float(listing.pos<2))
    option=.44*f+.12*ov[0]+.26*(op[0]-title[0])+.1*ov[2]+.08*hy[10]
    detail=.65*card[0]+.28*card[1]+.18*card[2]
    value=.68*listing.score+option+detail
    return Detail(listing,options,bullet,desc,h,all_[0],option,detail,value)
class Tour:
    def __init__(self,split,browser=None):
        self.b=browser or Browser(split)
        assert self.b.split==split
        self.uids=self.b.uids
        self.cards,dig=pages(split)
        self.sigs={**self.b.sigs,'pages':dig}
        assert set(self.cards)==set(self.b._goods)
        self.split=split
    @lru_cache(12000)
    def menu(self,u):
        t=self.b.tasks[u];msg=t['instruction'];q='keywords'
        d=self.b.result(u,q)
        if d is None:return ()
        order=sorted(range(len(d.ids)),key=lambda i:-d.naive[i])
        return tuple(Listing(u,d.ids[i],msg,d.obs[i],self.b._goods[d.ids[i]]['price'],i,j,d.naive[i],
                            d.feats[i])for j,i in enumerate(order))
    @lru_cache(28000)
    def read(self,u,j):
        # The caller must have selected a listed product. Finish its options as 306 would.
        item=self.menu(u)[j];k=item.k
        cs=self.b.inspect(u,'keywords',k)
        options=tuple((d.key[-1],d.ids[max(range(len(d.ids)),key=d.naive.__getitem__)])for d in cs)
        return details(item,options,self.cards[k])
    def trace(self,u,ordered,pick):
        # ordered is a series of distinct visible-list positions, in the lexical sort.
        entries=self.menu(u);q=self.b.tasks[u]['forms']['keywords']
        h=[['search','keywords',q]]
        if not entries:
            assert not ordered and pick is None
            return h
        assert 1<=len(ordered)<=4 and len(set(ordered))==len(ordered)and ordered[0]==0
        assert all(0<=j<len(entries)for j in ordered)and pick in ordered
        for i,j in enumerate(ordered):
            if i:h.append(['back'])
            rec=self.read(u,j);k=entries[j].k
            h.extend([['open',k],['features'],['description']])
        if pick!=ordered[-1]:h.extend([['back'],['open',entries[pick].k]])
        options=self.read(u,pick).options
        h.extend([['select',g,v]for g,v in options]);h.append(['commit'])
        return h
    def play(self,ids,policy):
        # Access to controls of one decision is restricted to public state.
        out={};current={u:self.menu(u)for u in ids}
        history={u:[] for u in ids}
        for u in ids:
            if current[u]:history[u].append(self.read(u,0))
            else:out[u]=self.trace(u,[],None)
        for t in range(1,5):
            living=[u for u in ids if u not in out]
            if not living:break
            batches=[(current[u],tuple(history[u]))for u in living]
            result=policy(batches)
            assert len(result)==len(living)
            for u,(move,h)in zip(living,result):
                order=[v.listing.pos for v in history[u]]
                assert len(order)==t and 0<=h<len(current[u])
                if move=='open':
                    assert h not in order and len(order)<4
                    history[u].append(self.read(u,h))
                else:
                    assert move=='commit'and h in order
                    out[u]=self.trace(u,order,h)
        return {u:out[u] for u in ids}
def publish(w,tag,src,actions,info):
    assert list(w.uids)==list(actions)
    assert not cases(tag,'seal').exists()and not cases(tag,'actions').exists()
    sig=write(cases(tag,'actions'),actions)
    return write(cases(tag,'seal'),dict(split=w.split,inputs=w.sigs,code={p.name:sha(p)for p in src},
      tag=tag,n=len(actions),actions=sig,info=info))
def strip_trace(trace):
    if len(trace)==1:return trace
    assert trace[-1]==['commit']
    p=max(j for j,z in enumerate(trace)if z[0]=='open')
    return [trace[0],trace[p]]+[z for z in trace[p+1:] if z[0]in ('select','commit')]
def baseline(o,k):
    def one(menu,h):
        if len(h)<min(k,len(menu)):
            if o!='early'or not any(d.coverage>=.9 and (not d.options or d.option>.4)for d in h):
                return 'open',len(h)
        def score(d):
            l=d.listing
            return dict(base=l.score,option=l.score+d.option,detail=.68*l.score+d.detail,
                   all=d.value,early=d.value,cover=d.coverage+.1*l.score)[o]
        return 'commit',max(h,key=score).listing.pos
    return lambda batch:[one(v,h)for v,h in batch]
def baselines():
    return [('base',1),('all',2),('all',3),('all',4),('option',4),('detail',4),('cover',4),('early',4)]
def tag(o,k):return f'tour318_{o}_{k}'
def run():
    w=Tour('dev')
    for o,k in baselines():
        key=tag(o,k)
        seq=w.play(w.uids,baseline(o,k))
        if k==1:
            s=read(OUT/'base306_keywords_lex_actions.json')
            # 306 collapses duplicate query strings to the first equivalent template.
            same=[u for u,h in s.items()if h[0][1]!='keywords']
            assert len(same)==1
            for u in same:
                q=s[u][0]
                assert q[1]=='specific'and q[2]==w.b.tasks[u]['forms']['keywords']
                assert w.b.tasks[u]['results']['specific']==w.b.tasks[u]['results']['keywords']
                s[u][0]=[q[0],'keywords',q[2]]
            assert {u:strip_trace(z)for u,z in seq.items()}==s
        print(key,publish(w,key,code(),seq,dict(kind=o,limit=k)),sum(map(len,seq.values())),flush=True)
if __name__=='__main__':run()
