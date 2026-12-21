"""Exact best average decision under three constant output-logit offsets."""
import numpy as np
import itertools,argparse,csv
from cl_offset_oracle import optimum
from cl_alias_report import read,HIST,SEEDS,score,TABLE,expected
from cl_delta_report import save,DEST
from cl_reopen_report import read as basic
from cl_contract_report import read as contract

def sweep(w,y,a,b,c,offset):
    # Freeze offset[a] relative to b, maximize over the remaining offset c.
    p=w[:,None,:,a]+offset[:,:,None]
    mask=p>w[:,None,:,b]
    winner=np.where(mask,a,b)
    threshold=np.maximum(p,w[:,None,:,b])-w[:,None,:,c]
    good=(winner==y[:,None,:]).astype(int)
    change=(y[:,None,:]==c).astype(int)-good
    base=good.sum(-1)
    order=np.argsort(threshold,axis=-1)
    ts=np.take_along_axis(threshold,order,axis=2)
    val=base[:,:,None]+np.take_along_axis(change,order,axis=2).cumsum(-1)
    val[:,:,:-1][ts[:,:,:-1]==ts[:,:,1:]]=-1
    allcounts=np.concatenate((base[:,:,None],val),axis=-1)
    tx=np.concatenate([ts[:,:,:1]-1,ts+1],axis=-1)
    i,j=np.unravel_index(allcounts.reshape(len(w),-1).argmax(-1),allcounts.shape[1:])
    row=np.arange(len(w))
    biases=np.zeros((len(w),3),dtype='int64')
    biases[:,a]=offset[row,i]
    biases[:,c]=tx[row,i,j]
    return allcounts[row,i,j],biases

def solve(x,y):
    # The input scores are FP32 values. Give a strict target a 2/8-unit slack
    # and sweep the remaining class by another, distinct 1/8 of a unit.
    assert np.isfinite(x).all()and np.array_equal(x.astype('float32'),x)
    nonzero=x[x!=0]
    e=int(np.frexp(nonzero)[1].min())if len(nonzero)else 0
    scale=2.**(27-e)
    u=x.astype(float)*scale
    assert np.max(np.abs(u))<2**58
    w=u.astype('int64')
    assert np.all(w==u)and (w%8==0).all()
    assert np.all((y==2).sum(1)==(y==2).sum(1)[0])and (y==2).any()
    results=[]
    for b in (0,1):
        diff=(w[:,:,b]-w[:,:,2])[y==2].reshape(len(w),-1)
        levels=np.concatenate((diff+2,(w[:,:,b]-w[:,:,2]).min(1,keepdims=True)-2),axis=1)
        results.append(sweep(w,y,2,b,1-b,levels))
    ix=np.arange(len(w))
    counts,offsets=map(np.stack,zip(*results))
    choice=counts.argmax(0)
    good=counts[choice,ix];v=offsets[choice,ix]
    fitted=w+v[:,None,:]
    assert np.all((fitted==fitted.max(-1,keepdims=True)).sum(-1)==1)
    assert np.array_equal((fitted.argmax(-1)==y).sum(1),good)
    assert np.array_equal(good==y.shape[1],optimum(x,y)[0]>0)
    return good,v/scale

def verify():
    from scipy.optimize import milp,LinearConstraint,Bounds
    rng=np.random.default_rng(193)
    y=np.broadcast_to(np.arange(9)%3,(64,9)).copy()
    w=rng.integers(-10,11,size=(len(y),9,3)).astype('float32')
    w[0]=0;w[1]=np.eye(3)[y[1]]+np.array([100,0,2])
    w[2:10]=w[2:10].round(-1)
    out,v=solve(w,y)
    assert out[0]==3 and out[1]==9
    # A separate integer formulation with bounded offsets. The original scores
    # here are integers, so a strictly feasible subset admits slack of at least 1/3.
    for z,labels,num in zip(w,y,out):
        a=[];b=[]
        for j,t in enumerate(labels):
            for k in set(range(3))-{t}:
                row=np.zeros(12)
                row[k]=1;row[t]=-1;row[3+j]=-1000
                a.append(row);b.append(z[j,t]-z[j,k]-.125)
        sol=milp(np.r_[np.zeros(3),np.ones(9)],
            integrality=np.r_[np.zeros(3),np.ones(9)],
            bounds=Bounds(np.r_[np.full(3,-300),np.zeros(9)],np.r_[np.full(3,300),np.ones(9)]),
            constraints=LinearConstraint(a,-np.inf,b))
        assert sol.success and np.isclose(9-sol.fun,num),(sol.fun,num)
    print('verified 64 independent mixed-integer optima',flush=True)

def run(m):
    nested=list(csv.DictReader(open(DEST/('nested_'+m)/'requests.csv')))
    lookup={(int(x['seed']),int(x['h']),int(x['idx'])):x for x in nested if int(x['orders'])==24}
    rows=[]
    for s in SEEDS:
        agents=[]
        for h in HIST:
            init=read(m,s,h,'warm')[0]['B_active']
            parent=read(m,s,h,'other')[0]
            x=parent['B_active']
            col,y=expected(s,h,'B','other')
            target=TABLE.T[col]
            direct=x.argmax(2)
            strict=((init.argmax(2)==target).all(1)&(direct==y[:,None]).all(1))
            agents.append((h,parent,x,col,target,direct,strict))
        common=np.stack([r[-1]for r in agents]).all(0)
        for h,parent,x,col,goal,direct,_ in agents:
            fits=score(x)
            a=x.astype(float)
            stats=dict(direct=direct,center=(a-a.mean(1,keepdims=True)).argmax(2),
                       inv3=TABLE.T[fits['inv3'].argmax(1)],fit81=TABLE.T[fits['fit81'].argmax(1)])
            if m!='smol17':
                for k,f in [('nondefault',basic),('anchor',contract)]:
                    stats[k]=f(m,s,h,k,parent)[0][256]['B_active'].argmax(-1)
            c,v=solve(x,goal)
            counts={k:(t==goal).sum(1)for k,t in stats.items()}
            counts['oracle']=c
            counts['same_entry']=np.array([81 if int(lookup[s,h,j]['same_entry'])else 27 for j in range(len(x))])
            counts['stored']=np.full(len(x),81)
            assert np.all(c>=counts['direct'])and np.all(c>=counts['center'])
            for j in range(len(x)):
                rows.append(dict(model=m,seed=s,h=h,idx=j,strict=int(common[j]),
                    **{'off'+str(i):q for i,q in enumerate(v[j])},**{k:int(b[j])for k,b in counts.items()}))
        print('verified',m,s,common.sum(),flush=True)
    dest=DEST/('single_'+m)
    save(dest/'requests.csv',rows)
    table=[]
    for seed,name in itertools.product([*SEEDS,'all'],['all','strict']):
        current=[r for r in rows if (seed=='all'or seed==r['seed'])and (name=='all'or r['strict'])]
        if not current:continue
        for k in counts:
            c=np.array([r[k]for r in current])
            table.append(dict(model=m,seed=seed,subset=name,method=k,n=len(c),single=c.mean()/81,
                median=float(np.median(c)),near=(c>=80).mean(),exact=(c==81).mean(),errors=81-c.mean()))
            if seed=='all':print(m,name,k,*[round(table[-1][q]*100,2)for q in ['single','near','exact']],flush=True)
    save(dest/'summary.csv',table)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('models',nargs='*')
    args=p.parse_args()
    verify()
    for m in args.models:run(m)
