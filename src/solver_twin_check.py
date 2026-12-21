"""Pilot only. Exact finite comparisons under a variety of reference strengths."""
import numpy as np,sys
from solver_report import collect,ROLES,csvout,OUT,hashid,path,read,win_price,logtag
from lesson_twin import match,verify,levels,live_from_hits
from lesson_flow import topology,flat,expected,order_flow,sample

def run(m,v,split='pilot'):
    keys,grid,jobs=collect(split,m,v)
    keys=sorted(keys,key=lambda k:hashid('opp/'+k))
    truth=read(path(split,'keys'))
    win=np.array([[grid[k,u]['pred']==truth[k]for u in ROLES]for k in keys])
    cost=np.array([[len(grid[k,u]['ids'])for u in ROLES]for k in keys])
    n=len(ROLES)
    mask,bit,member,d,s,a,t=topology(n)
    tool=np.array([int(u in ('calc','ledger'))for u in ROLES])
    out=[];errs=[]
    for fold in range(2):
        fit=np.arange(len(keys))%2!=fold
        train=win[fit];test=win[~fit]
        trainwin=win_price(train,tool)
        testwin=win_price(test,tool)
        price=live_from_hits(test).astype(float).T@cost[~fit]/len(test)
        p=train.mean(0)
        U=flat(n)
        L=levels(test)
        base=L@U[s,a]
        for mode in ['random','best','tool','fixed','mean','curve','samefirst','open']:
            if mode in ('random','best','tool'):
                if mode=='random':A=U
                else:A=order_flow([np.argsort(-(p+int(mode=='tool')*tool),kind='stable')])
                B=A
            else:A,B=match(trainwin,train,mode)
            err=verify(A,B)
            errs.append(err)
            curve=L@A[s,a]
            cur=levels(train)@A[s,a]
            ref=levels(train)@U[s,a]
            if mode=='curve':assert max(cur-ref)<1e-7
            if mode=='mean':assert cur.sum()<=ref.sum()+1e-7
            out.append(dict(m=m,version=v,fold=fold,mode=mode,n=len(test),solved=test.any(1).mean(),first=1-curve[1],cost=curve.sum(),
                       delay=max(curve-base),ahead=max(base-curve),up=expected(A,testwin),down=expected(B,testwin),
                       gap=expected(A-B,testwin),forecast=expected(A-B,trainwin),
                       tokens_up=expected(A,price),tokens_down=expected(B,price),err=err))
    print(m,v,'worst match error',max(errs))
    for r in out[:len(out)//2]:
        cells=[x for x in out if x['mode']==r['mode']]
        print(m,v,r['mode'],*(round(float(np.mean([x[k]for x in cells])),4)for k in ['first','cost','delay','up','down','gap','tokens_up','tokens_down']))
    csvout(OUT/f'{logtag(split,m,v)}_twin.csv',out)
if __name__=='__main__':
    for model in ('olmo1','olmo7','olmo13'):run(model,sys.argv[1])

