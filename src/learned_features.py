"""Prospective free features for 121. Same trainer as 118."""
import time
from assist_features import NAMES,Language,training,news_pairs,prefix
from learned import *
import stats_io as io

def main():
    design()
    start=time.monotonic()
    REPORT.mkdir(exist_ok=True)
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
        chosen=[]
        for j in range(7):
            v=x[:,chosen+[j]]
            v=np.c_[v[:,:1],v[:,1:]-v[:,1:].mean(0)]
            n=np.linalg.norm(v,axis=0)
            if min(n)==0:continue
            s=np.linalg.svd(v/n,compute_uv=False)
            if s[-1]>=1.e-10*s[0]:chosen.append(j)
        x=x[:,chosen]
        out[f'band{b}']=x
        u,s,_=np.linalg.svd(x,full_matrices=False)
        d=(s>1.e-11*s.max()).sum()
        lever=(u[:,:d]**2).sum(1)
        assert np.isclose(lever.sum(),d)and d==len(chosen)
        item=dict(band=b,task=TASKS[b],rank=int(d),chosen=chosen,max_leverage=float(lever.max()),
                  median_leverage=float(np.median(lever)),scaled=float(lever.max()*N),condition=float(s.max()/s[d-1]),
                  incorrect=int((x[:,4]<0).sum()),ties=int((x[:,4]==0).sum()),seconds=time.monotonic()-t1)
        print(item,flush=True);meta.append(item)
    io.write('learned/features.csv',meta)
    sig=save(BASE/'features.npz',**out)
    print('locked',stamp(FEATURES,dict(file=sig,plan=digest(PLAN),code=digest(Path(__file__)),names=NAMES,
         euro=digest(euro.PREP),news=digest(PREP),train_seconds=after-t,grams=lm.v,total=lm.total,sets=meta,
         elapsed=time.monotonic()-start)))

if __name__=='__main__':main()
