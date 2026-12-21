"""357. Public recipient. Inputs are accepted workflows, indices and public pre-feedback features."""
from structmodel import ROOT,OUT,public,variants,read,write,sha
from structlaw import propose
from lessonspace import pairs
from scipy.sparse import csr_matrix
import sys,os,numpy as np,math,time
MASS=144.
def paths(m,a):
    [p]=(ROOT/'runs').glob(f'lists357_{m}_{a}_*/payload/lists.npz')
    return p.parent,OUT/f'pupil357_{m}_{a}'
def openbook(m,a,b):
    source,dst=paths(m,a)
    approved=read(source/'approved.json')
    z=pairs(b,approved)
    record={}
    with np.load(source/'lists.npz',allow_pickle=False)as doc:
        for name,x in doc.items():
            n,key=name.split('_',1)
            assert int(n)in (1536,6144)
            assert x.dtype==np.int16 and 0<=np.min(x)<=np.max(x)<z.n
            assert len(x)==int(n)//(3 if key in ('B_sw','B_sr','B_sm')else 1)
            record[name]=x.astype(np.int64)
    return z,record
def amounts(j,num):return np.bincount(j,minlength=num)*(MASS/len(j))
def split(record,z):
    out={}
    for n in ('1536','6144'):
        for k in ['P_common','B_common','B_wr','B_w','B_r','B_m','uniform','request','sampled','apart','short']:
            labels=[k]*3 if k not in ('apart','short')else [('B_'if k=='apart'else'B_s')+t for t in 'wrm']
            key=n+'_'+k
            out[key]=[n+'_'+v for v in labels]
    assert {v for values in out.values()for v in values}==set(record)
    return out
def batch(b,z,record):
    k=b.u.limit[b.n];h=b.u.limit[b.total]
    s=variants()['full'][1]
    assert s==(1.,4.,1.,.5,1.)
    F=np.column_stack([amounts(x,z.n)for x in record.values()])
    balance=np.zeros((k,F.shape[1]))
    np.add.at(balance,z.p,F);np.add.at(balance,z.q,-F)
    W=np.zeros((b.H.shape[1],F.shape[1]))
    for j in range(0,k,3072):
        v=slice(j,min(j+3072,k))
        W+=b.H[v].astype(float).T@balance[v]
    W/=b.cfg['w']
    pred=np.zeros((h-k,F.shape[1]))
    for j in range(k,h,3072):
        v=slice(j,min(j+3072,h))
        pred[j-k:v.stop-k]=b.H[v].astype(float)@W
    a=np.zeros((b.dim,F.shape[1]));np.add.at(a,b.ID[:k],balance)
    priority=a[b.ID[k:]]
    for j,r in enumerate(('nodes','edges')):
        sel=b.role[:k]==j+1;h2=int(sel.sum())
        v=(4/b.cfg[r])*(b.T[r][:h2].astype(float).T@balance[sel])
        priority[b.role[k:]==j+1]+=b.T[r][h2:]@v
    gram=b.T['gram'][b.n:]
    credit=np.zeros_like(pred)
    for j in range(len(record)):
        choices=csr_matrix((balance[:,j],(b.row[:k],b.ID[:k])),shape=(b.n,b.dim))
        choices.eliminate_zeros()
        c=(choices.T@gram.T).T
        credit[:,j]=c[b.row[k:]-b.n,b.ID[k:]]
    return {key:(pred[:,j],priority[:,j],credit[:,j])for j,key in enumerate(record)}
def run(m,a):
    start=time.monotonic()
    b=public(m,a)
    src,dst=paths(m,a)
    z,items=openbook(m,a,b)
    chosen=split(items,z)
    predictions=batch(b,z,items)
    k=b.u.limit[b.n]
    cells={};scores={}
    for key,recipe in chosen.items():
        state=b.initial.copy()
        state[k:]+=sum(predictions[act][j]for j,act in enumerate(recipe))
        out=propose(b.u,state,b.primary,b.n,b.total)
        codes=np.concatenate([items[q]for q in dict.fromkeys(recipe)])
        sha1=write(dst/(key+'.json'),out)
        cells[key]=dict(plan=sha1,columns=recipe,size=len(codes),bits=len(codes)*math.ceil(math.log2(z.n)),
             comparisons=len(np.unique(codes)),requests=len(np.unique(z.i[codes])))
        scores[key]=state[k:].copy()
    p=dst/'scores.npz'
    np.savez(p,**scores)
    print('recipient',m,a,z.n,len(cells),write(dst/'complete.json',dict(base=b.cert,approved=sha(src/'approved.json'),
        message=sha(src/'lists.npz'),code=sha(ROOT/'src'/'pupil.py'),cells=cells,scores=sha(p))),round(time.monotonic()-start,1))
if __name__=='__main__':run(*sys.argv[1:])
