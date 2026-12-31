"""Locked post-generation agreement, format and validity diagnostics."""
import os,json,re,sys
from pathlib import Path
from collections import Counter
import numpy as np
from rank2.identity_data import ROOT,DIR,sha,read,LOCK
from rank2.identity_rbench import TAGS
from rank2.identity_controls import four,reduce,combine,R
from rank2.identity_verify import Shared,proof,TARGET
from rank2.rbench_bank import load,check_manifest,solution
from rank2.rbench_enroll import ids,part,flags,hid
from rank2.rbench_encode import HOME
from rank2.menu import primary
from rank2.mt_eval import top
from rank2.mt_filters import serve
from rank2.decision import save

DETAILS=ROOT/'prereg/rank2_identity_details.md'
LAST=re.compile(r'\s*(?:(?:the\s+)?(?:final\s+)?answer\s*(?:is\s*)?[:=]?\s*)?[\(\[\{]?\s*([A-J])\s*[\)\]\}]?[.!。]?\s*',re.I)
def letter(text):
    if not text.strip():return ''
    s=text.strip().splitlines()[-1].translate(str.maketrans('','','*_'+chr(96)))
    m=LAST.fullmatch(s)
    return m[1].upper() if m and m[1].upper() in 'ABCDEFGHIJ' else ''

def medoids(texts,valid,v):
    from scipy.sparse import csr_matrix
    pos=np.flatnonzero(valid)
    t=len(v)
    if len(pos)==0:return np.ones(t)/t,np.ones(t)/t
    if len(pos)==1:return np.eye(t)[pos[0]],np.eye(t)[pos[0]]
    indices=[];values=[];indptr=[0];vocab={}
    for i in pos:
        tokens=Counter(re.findall(r'\w+|[^\w\s]',texts[i]))
        assert tokens
        for k,x in tokens.items():
            indices.append(vocab.setdefault(k,len(vocab)));values.append(float(x))
        indptr.append(len(values))
    f=csr_matrix((values,indices,indptr),shape=(len(pos),len(vocab)))
    m=(f@f.T).toarray()
    scale=np.sqrt(m.diagonal())
    m=m/scale[:,None]/scale[None]
    np.fill_diagonal(m,0.)
    u=m.sum(1)/(len(pos)-1)
    a=v[pos]
    q=(1.-np.eye(len(a)))@a
    z=np.divide(m@a,q,out=u.copy(),where=q>0)
    def vote(s):
        mask=s>=s.max()-1.e-12
        ans=np.zeros(t);ans[pos[mask]]=1./mask.sum()
        return ans
    return vote(u),vote(z)

def letters(ids,v):
    answers=sorted(set(ids)-{''})
    if not answers:return np.ones(len(v))/len(v),np.ones(len(v))/len(v)
    mask=np.array([[k==s for s in ids] for k in answers],float)
    def winner(w):
        count=mask@w
        if count.max()<=0:count=mask.sum(1)
        best=count>=count.max()-1.e-12
        return (mask/mask.sum(1,keepdims=True))[best].mean(0)
    return winner(np.ones_like(v)),winner(v)

def inputs(a,b):
    task=b.task
    bank=check_manifest()
    assert bank['suites'][task]['systems']==b.systems
    idx,g,fmt=ids(bank,task)
    future=[i for i,t in enumerate(g) if part(t)=='assess']
    assert [hid(task+'/'+str(idx[i])) for i in future]==b.ids.tolist()
    arrays=load(task,b.systems)
    mean=a.w@a.y
    result=[]
    for i in future:
        cols=[d[idx[i]] for d in arrays]
        fails,zeros=flags(cols)
        valid=~np.array(fails)
        if task=='livecodebench':
            text=[d.get('prediction') or '' for d in cols]
            exists=valid&np.array([bool(t.strip()) for t in text])
            good=exists
            un,weighted=medoids(text,exists,mean)
        else:
            text=[solution(d,task) for d in cols]
            exists=valid&np.array([bool(t) for t in text])
            codes=[letter(t) if ok else '' for t,ok in zip(text,exists)]
            good=np.array([bool(x) for x in codes])
            un,weighted=letters(codes,mean)
        result.append([fails,zeros,exists,good,un,weighted])
    fail,zero,body,good,ordinary,weighted=map(np.array,zip(*result))
    assert np.allclose(ordinary.sum(1),1.) and np.allclose(weighted.sum(1),1.)
    lengths=[];refs=[]
    for tag in TAGS:
        rec=json.loads((DIR/f'rbench_enc_{tag}.json').read_text())[task]
        path=HOME/tag/(task+'.npz')
        assert sha(path)==rec['file']
        with np.load(path) as f:
            lengths.append(f['raw'][future])
            refs.append(f['ref'][future])
    return fail,zero,body,good,ordinary,weighted,np.stack(lengths),np.stack(refs)

def disputed(y,c,w,flag):
    dc=c*w[:,None]
    fixed=np.sum(dc[~flag]*y[~flag])
    u=dc[flag]
    return [float((fixed+np.minimum(u,0).sum())*100),float((fixed+np.maximum(u,0).sum())*100)]
def best_class(y,members):
    out=[]
    for grade,ids in zip(y,members):
        _,j=np.unique(ids,return_inverse=True)
        value=np.bincount(j,weights=grade)/np.bincount(j)
        out.append(value.max())
    return np.array(out)
def evaluate(a,b,lock,base):
    assert a.desc()==lock['history'] and dict(b.desc(),labels=None)==lock['future']
    s=primary(a.scores,a.y,b.scores,a.w,lock['choices'],extra=False)[0]
    Z=np.stack([s[k] for k in R],2)
    v=b.w;Y=b.y
    view=base.view(b,v)
    fail,zero,body,good,uniform,weighted,lengths,refs=inputs(a,b)
    raw=top(Z)
    out={'Primary':four(view,Y,raw)};meta={}
    for name,mask in [('Body',body),('Format',good)]:
        z=serve(Z,mask)
        out[name]=four(view,Y,z)
        random=serve(np.zeros_like(Z[:,:,:1]),mask)[:,:,0]
        out[name]['Uniform']=reduce(view,(random*Y).sum(1,keepdims=True)*100,['grade'])['grade']
        meta[name]=dict(slots=int(mask.sum()),rows=int(mask.any(1).sum()),retained_all=int(mask.all(1).sum()),
            removed=(1.-np.einsum('ntj,nt,n->j',raw,mask,v)).tolist())
    keep={'NoAPI':~fail.any(1),'PositiveUsage':~(fail|zero).any(1),'Fits':(lengths<=8192).all((0,2)),
          'Tulu2048':(lengths[TAGS.index('tulu')]<=2048).all(1),'AllValid':good.all(1)}
    for k,ok in keep.items():
        meta[k]=dict(n=int(ok.sum()),groups=int(len(set(b.groups[ok]))))
        if meta[k]['groups']<2:continue
        d=b.subset(ok)
        out[k]=four(base.view(d,d.w),Y[ok],raw[ok])
    agreements=np.stack([uniform,weighted],axis=2)
    pay=np.einsum('ntj,nt->nj',agreements,Y)
    scores=np.einsum('ntj,nt->nj',raw,Y)
    labels=['Equal','Weighted','Equal-H','Weighted-H','Equal-P','Weighted-P']
    out['Agreement']=reduce(view,np.column_stack([pay,pay-scores[:,[0]],pay-scores[:,[1]]])*100,labels)
    ceiling=np.column_stack([Y.max(1)]+[best_class(Y,m) for m in refs])
    assert np.min(ceiling[:,:1]-ceiling)>=-1.e-10
    raw_scores=np.einsum('ntj,nt->nj',top(b.scores),Y)
    assert np.min(ceiling[:,1:]-raw_scores)>=-1.e-10
    out['InputCeiling']=reduce(view,ceiling*100,['Any']+TAGS)
    meta['disputed']={}
    for key,bad in [('API',fail),('Usage',fail|zero),('Body',~body),('Format',~good),
                    ('Clip',(lengths>8192).any(0))]:
        report={}
        for k,(i,j) in {'H-P':(0,1),'O-P':(2,1),'O-H':(2,0),'F-P':(3,1)}.items():
            report[k]=disputed(Y,raw[:,:,i]-raw[:,:,j],v,bad)
            assert report[k][0]-1.e-8<=out['Primary'][k][0]<=report[k][1]+1.e-8
        meta['disputed'][key]=report
    for k in ('Body','Format'):
        for nm in list(out['Primary']):
            x,u=out[k][nm];q,y=out['Primary'][nm]
            out[k][nm+' vs Primary']=(x-q,u-y)
    return out,meta
def synthetic():
    assert [letter(k) for k in ['Answer: (A)','b.','**The final answer is C**','D or F','', 'K']]==['A','B','C','','','']
    x,z=letters(['A','B','A','B','C'],np.array([0.,0.,0.,0.,1.]))
    assert np.array_equal(x,[.25,.25,.25,.25,0.]) and z[-1]==1
    a,b=medoids(['ab','c','c',''],np.array([1,1,1,0],bool),np.ones(4))
    assert np.array_equal(a,[0.,.5,.5,0.]) and np.array_equal(a,b)
    assert best_class(np.array([[1.,0.,0.,1.]]),np.array([[2,2,1,1]]))[0]==.5
    print('PASS synthetic format')
def main():
    proof()
    base=Shared()
    z=json.loads(LOCK['rbench'].read_text())['panels']
    cases={};meta={}
    for key,(a,b) in read('rbench',True).items():
        cases[key],meta[key]=evaluate(a,b,z[key],base)
        print('done',key,flush=True)
    info=dict(job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),proof=sha(TARGET),plan=sha(DETAILS),
        panels={k:combine(cases,{k:1.}) for k in cases},metadata=meta,
        combined=combine(cases,{k:.5 for k in cases}))
    save(Path(os.environ['RANK_PRIVATE'])/'identity_format.json',info)
    print('PASS',len(cases))
if __name__=='__main__':
    if sys.argv[1:]==['test']:synthetic()
    else:main()
