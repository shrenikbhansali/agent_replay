"""Pinned public News Commentary parallel data and feasibility counts."""
from pathlib import Path
import numpy as np
from euro_source import ROOT,words
from sent import digest
import gzip,sys
from collections import Counter

BASE=ROOT/'external/news-v1'
SRC=BASE/'en-fr.tsv.gz'
URL='https://data.statmt.org/news-commentary/v18.1/training/news-commentary-v18.en-fr.tsv.gz'
SIG='7129d44ae978262418b3fd6d4ec14040c02aadc01c1c72cd4d885caa0c6a9493'

def pairs(reporter=None):
    assert digest(SRC)==SIG
    article=0
    with gzip.open(SRC,'rt',encoding='utf8')as f:
        for i,rec in enumerate(f):
            fields=rec.rstrip('\r\n').split('\t')
            if reporter is not None:reporter['total']+=1;reporter[f'cols{len(fields)}']+=1
            if not rec.strip():
                article+=1
                if reporter is not None:reporter['separator']+=1
                continue
            if len(fields)!=2 or not all(v.strip()for v in fields):continue
            x,y=[' '.join(v.split())for v in fields]
            if reporter is not None:reporter['valid']+=1;reporter['equal']+=int(x==y)
            yield i,article,x,y


def prefix(x,n):
    count=0;parts=x.split()
    for j,v in enumerate(parts):
        if any(c.isalpha()for c in v):count+=1
        if count==n:return ' '.join(parts[:j+1])
    return x


def profile():
    stats=Counter()
    by=Counter();items=[]
    for i,d,a,b in pairs(stats):
        x,y=words(a),words(b)
        for lo,hi in [(1,4),(5,9),(10,19),(20,30),(12,24),(14,24),(14,28)]:
            if lo<=x<=hi and lo<=y<=hi:by[lo,hi]+=1
        if 14<=x<=24 and 14<=y<=24 and a!=b:items.append((i,d,a,b))
    print('shape',stats,by,'source articles',len({d for i,d,a,b in items}))
    order=np.random.default_rng(117592).permutation(len(items))
    for k in [1,2,3,4,8]:
        taken=set();n=0;docs=Counter()
        for pos in order:
            i,d,a,b=items[pos]
            x,y=prefix(a,k),prefix(b,k)
            if x in taken or y in taken or x==y:continue
            taken.update([x,y]);n+=1;docs[d]+=1
        print('unique pairs of',k,'words',n,len(docs),'documents','maximum',max(docs.values(),default=0))
if __name__=='__main__':profile()
