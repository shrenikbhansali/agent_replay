"""Exact balanced, one-page and one-read assignments, no preliminary search."""
from api_held import get,agent
from api_data import read,OUT,fn
from api_report import paired,save
from api_factor import sensitivity
import numpy as np,sys
from itertools import product
def cells(a):
    q=np.asarray(a,dtype=float)
    assert q.shape[-3:]==(2,4,3)
    out=np.empty(q.shape[:-3]+(2,2,3))
    for h,r in product(range(2),repeat=2):
        i=(h==0)+2*(r==0)
        j=(h==1)+2*(r==1)
        v=q[...,0,i,:];w=q[...,1,j,:]
        out[...,h,r,0]=v[...,0]*w[...,0]
        out[...,h,r,1:]=v[...,1:]+w[...,1:]
    return out
def triple(a,b):
    x,y=cells(a),cells(b)
    p=(x[...,0,1,:]+x[...,1,0,:]+y[...,0,0,:]+y[...,1,1,:])/4
    q=(x[...,0,0,:]+x[...,1,1,:]+y[...,0,1,:]+y[...,1,0,:])/4
    s=0.25*(x[...,0,1,:]+x[...,1,0,:]+y[...,0,1,:]+y[...,1,0,:])
    c=0.25*(x[...,0,0,:]+x[...,1,1,:]+y[...,0,0,:]+y[...,1,1,:])
    even=(x[...,0,0,0]+x[...,1,1,0])/2
    odd=(x[...,0,1,0]+x[...,1,0,0])/2
    yeven=(y[...,0,0,0]+y[...,1,1,0])/2
    yodd=(y[...,0,1,0]+y[...,1,0,0])/2
    assert np.allclose(p+q,s+c)
    assert np.allclose(p[...,0]-q[...,0],(yeven-yodd-even+odd)/2)
    return dict(plus=p[...,0],minus=q[...,0],diff=p[...,0]-q[...,0],neutral=(p[...,0]+q[...,0])/2,
                split=s[...,0],stack=c[...,0],plus_vs_split=p[...,0]-s[...,0],
                before_stack=even,before_split=odd,after_stack=yeven,after_split=yodd,
                before_effect=even-odd,after_effect=yeven-yodd,
                input_plus=p[...,1],input_gap=p[...,1]-q[...,1],output_plus=p[...,2],output_gap=p[...,2]-q[...,2])
def audit():
    cube=np.array(list(product([0,1],repeat=3)))
    parity=cube.sum(1)%2==1
    constraints=[]
    for i in range(3):
        a=np.delete(cube,i,axis=1)
        for x in product([0,1],repeat=2):
            ix=(a==x).all(1)
            assert ix.sum()==2 and parity[ix].sum()==1
            constraints.append(ix)
    assert np.linalg.matrix_rank(constraints)==7
    table=np.zeros((256,2,4,3));table[:,:,:,0]=np.array(list(product([0,1],repeat=8))).reshape(256,2,4)
    table[:,:,:,1]=np.array([[1,2,4,5],[9,16,17,24]])
    x=triple(table,table[::-1])
    assert np.max(np.abs(x['input_gap']))<1e-9
    p=np.stack([cells(table),cells(table[::-1])],axis=1)
    for key,z in [('plus',parity),('minus',~parity)]:
        assert np.allclose(x[key],p[...,0].reshape(len(p),8)[:,z].mean(1))
    print('checked rank 7, both parity laws and all 256 binary response tables')
def run():
    audit()
    output=[];raw=[]
    for m in (1,7):
        for t in range(4):
            v={pol:get(agent(str(m)+'-'+pol),t,'dev')['observations']for pol in ['visible','pair','blind','mix','target']}
            ids=list(v['visible'])
            assert all(list(x)==ids for x in v.values())
            z={k:np.array([r['calls']for r in x.values()])for k,x in v.items()}
            group=np.array([r['group']for r in v['visible'].values()])
            held=np.array([r['held']for r in v['visible'].values()])
            rep=np.array([r['reused']for r in v['visible'].values()])
            for p,b in [('pair','visible'),('pair','mix'),('mix','visible'),('blind','visible'),('target','pair')]:
                d=triple(z[b],z[p])
                assert not np.max(np.abs(d['input_gap']))
                for i,u in enumerate(ids):
                    raw.append(dict(size=m,t=t,w1=p,w0=b,uid=u,pair=group[i],held=held[i],reuse=rep[i],**{k:q[i]for k,q in d.items()}))
                if p=='pair'and b=='visible':
                    print(m,t,*[round(d[k].mean(),4)for k in ['before_effect','after_effect','diff','plus','minus','split']],flush=True)
                for name,mask in dict(all=held>=0,seen=held==0,held=held>0,novel=rep==0).items():
                    x=np.stack(list(d.values()),axis=1)[mask]
                    a=x.mean(0);l,h=paired(x,group[mask]);s,r=sensitivity(x,group[mask])
                    for i,k in enumerate(d):
                        output.append(dict(size=m,t=t,w1=p,w0=b,subset=name,metric=k,mean=a[i],lo=l[i],hi=h[i],slo=s[i],shi=r[i]))
    save(OUT/'parity274_dev_raw.csv',raw)
    save(OUT/'parity274_dev_summary.csv',output)
if __name__=='__main__':run()
