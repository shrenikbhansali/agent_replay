"""Freeze continuous ranking and learned groups for every condition before opening trial marks."""
from rule423 import public,flatten,squash
from rule432 import ROOT,OUT,decisions,checked,load,read,sha,write,PRIMARY
from credit432 import CELLS,locked,name,DIR as ELECTIONS
from drafts import hashed
import numpy as np,sys
DIR=OUT/'rank434'
RANKS=(PRIMARY,'structure','B_DM','D_D','D_M','M_DM','only_D','all')
def identifiers():
    return {p:sha(ROOT/'src'/p)for p in ('order434.py','credit432.py','rank433.py','rule423.py','rule432.py')}|{
        'protocol':sha(ROOT/'notes'/'434_rank_sql_pre.md')}
def file(s,k,w):return DIR/(name(s,k,w)+'.json')
def sortids(I,z):return sorted(range(len(z)),key=lambda i:(-z[i],hashed('rank434|'+I[i])))
def make(b,r,data):
    I=r['ids'];P=r['train'];X,_=flatten(data,I,P);z,_,_=public(b,I)
    panels={}
    for rank in RANKS:
        h=r['coef'][rank];keys=h['keys'];coef=np.array(h['w'])
        design=np.column_stack(([z]if h['hand']else [z[:,:1]])+[squash(X[key])for key in keys])
        f=design@coef
        assert np.array_equal(f>0,r['deploy'][rank])
        f=f.round(10)
        assert np.array_equal(f>0,r['deploy'][rank])
        out=dict(values=f.tolist(),order=sortids(I,f))
        if rank==PRIMARY:
            assert keys==['DD','DM']and h['hand']and design.shape[1]==len(coef)==z.shape[1]+8
            c1=design[:,-8:-4]@coef[-8:-4]
            c2=design[:,-4:]@coef[-4:]
            assert np.max(abs(f-z@coef[:-8]-c1-c2))<1.e-9
            out['skill']=((c1.round(10)>0).astype(int)+2*(c2.round(10)>0).astype(int)).tolist()
            out['direct']=c1.round(10).tolist();out['retrieval']=c2.round(10).tolist()
        panels[rank]=out
    return dict(ids=I,panels=panels)
def sealed():
    p=read(DIR/'ranked.json')
    assert p['policy']==locked()and p['files']==identifiers()and p['rankings']=={name(*c):sha(file(*c))for c in CELLS}
    return sha(DIR/'ranked.json')
def run():
    assert not (ELECTIONS/'mc.json').exists()and not (ELECTIONS/'decided.json').exists()
    proof=locked();DIR.mkdir(exist_ok=True);out={}
    for s,k,w in CELLS:
        b=load(k,w);r=decisions(s,k,w,b);raw=checked(s,k,w,b)
        z=make(b,r,raw);p=file(s,k,w)
        if p.exists():
            assert read(p)==z
            sig=sha(p)
        else:sig=write(p,z)
        out[name(s,k,w)]=sig
        print('ranked',s,k,w,sig,len(z['ids']),len(z['panels']),flush=True)
    assert not (DIR/'ranked.json').exists()
    write(DIR/'ranked.json',dict(policy=proof,files=identifiers(),rankings=out))
    print('frozen',sealed(),flush=True)
if __name__=='__main__':run()

