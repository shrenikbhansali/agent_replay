"""Cheap features for the locked secondary analysis of News Commentary.
No neural predictions or model scores are opened or used.
"""
from pathlib import Path
from collections import Counter
import math,time
import numpy as np
from euro_source import pairs as euro_pairs
from news_source import pairs as news_pairs,prefix
from news import *
import stats_io as io

NOTE=ROOT/'notes/118_pre.md'
PIN='ad50e4699b09abdc777d3f1f79b95ac4814830075379144487c09e82f053d03f'
DIR=ROOT/'external/assist'
OUT=ROOT/'results/assist'
NAMES=['intercept','english','accent','log_length','correct_score','negative','confidence']

def trigrams(text):
    z='  '+text.lower()+'  '
    return [z[i:i+3]for i in range(len(z)-2)]


class Language:
    def __init__(self,pairs):
        scores=[Counter(),Counter()]
        n=0
        for a,b in pairs:
            n+=1
            scores[0].update(trigrams(a))
            scores[1].update(trigrams(b))
        assert n==4096
        self.total=[sum(z.values())for z in scores]
        vocab=set(scores[0]).union(scores[1])
        self.v=len(vocab)
        self.offset=math.log((self.total[1]+self.v+1)/(self.total[0]+self.v+1))
        self.diff={w:math.log((1+scores[0][w])/(1+scores[1][w]))for w in vocab}

    def features(self,text,key):
        ng=trigrams(text)
        value=self.offset+math.fsum(self.diff.get(x,0.)for x in ng)/len(ng)
        if key:value=-value
        alpha=[x for x in text if x.isalpha()]
        assert alpha
        return [1,int(key==0),sum(ord(x)>127 for x in alpha)/len(alpha),
                math.log(1+len(text)),value,int(value<0),abs(value)]


def training():
    sel=euro.data(0,'train')
    order=sel['id'][::2]
    ids=set(order)
    assert np.array_equal(sel['key'],np.arange(8192)%2)
    docs={i:(a,b)for i,a,b in euro_pairs()if i in ids}
    assert len(docs)==len(ids)==4096
    return [docs[k]for k in order]


def get_features(k):
    info=load(DIR/'manifest.json')
    assert info['plan']==digest(NOTE)==PIN and info['code']==digest(Path(__file__))
    return restore(DIR/'features.npz',info['file'])[f'band{k}']


def main():
    assert digest(NOTE)==PIN
    design()
    start=time.monotonic()
    DIR.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    train=training()
    t=time.monotonic()
    lm=Language(train)
    after=time.monotonic()
    print('training',lm.v,lm.total,after-t)
    head=restore(BASE/'selection.npz',load(PREP)['selection'])
    ids=set(head['id'])
    lines={i:(x,y)for i,doc,x,y in news_pairs()if i in ids}
    assert len(lines)==N//2
    out={};meta=[]
    for b,k in enumerate(CUTS):
        t1=time.monotonic()
        text=[lines[int(i)][key]for i,key in zip(head['id'],head['key'])]
        if k:text=[prefix(x,k)for x in text]
        x=np.array([lm.features(a,key)for a,key in zip(text,head['key'])])
        assert x.shape==(N,7)and np.isfinite(x).all()
        assert (x[:,0]==1).all()and (x[:,1]==1-head['key']).all()
        out[f'band{b}']=x
        u,s,_=np.linalg.svd(x,full_matrices=False)
        d=(s>1.e-11*s.max()).sum()
        lever=(u[:,:d]**2).sum(1)
        assert np.isclose(lever.sum(),d)and d==7
        item=dict(band=b,task=TASKS[b],rank=int(d),max_leverage=float(lever.max()),
                  median_leverage=float(np.median(lever)),scaled=float(lever.max()*N),condition=float(s.max()/s[d-1]),
                  incorrect=int((x[:,4]<0).sum()),ties=int((x[:,4]==0).sum()),seconds=time.monotonic()-t1)
        print(item,flush=True);meta.append(item)
    io.write('assist/features.csv',meta)
    sig=save(DIR/'features.npz',**out)
    print('locked',stamp(DIR/'manifest.json',dict(file=sig,plan=PIN,code=digest(Path(__file__)),names=NAMES,
         euro=digest(euro.PREP),news=digest(PREP),train_seconds=after-t,grams=lm.v,total=lm.total,sets=meta,
         elapsed=time.monotonic()-start)))

if __name__=='__main__':main()
