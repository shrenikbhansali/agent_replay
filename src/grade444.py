"""Verify predictions and score the net change after pending labels are permitted."""
from net444 import ROOT,DIR,PRIMARY,sha,read,write,csvfile,LOCK,FOLDER,SIZES,SEEDS,pins,predict,info,np
from grade432 import lookup,references,checks
import csv
def run():
    z=read(LOCK)
    assert z['inputs']==pins()and z['csv']==sha(FOLDER/'predictions.csv')
    records=sum([predict(s,k)for s in SIZES for k in SEEDS],[])
    assert z['rows']==records
    t,x=lookup('7',6)
    scored=[]
    for s in SIZES:
        for k in SEEDS:
            g,J,votes,acts=info(s,k)
            y=references(g,t,x)
            arr=np.array([y[u]for u in list(g.J)],int);I=np.arange(g.n)
            assert (arr.sum(1)<=1).all()and np.array_equal(g.y[~g.T],arr[I[~g.T],g.idx[~g.T]])
            common=sum(sum(y[u])for u in g.b.U if len(y[u])==1)
            gain=(arr[:,1]-arr[:,0])
            pilot=int(gain[g.idx==1].sum())
            base=int(arr[:,0].sum())+common
            path=np.r_[0,np.cumsum(gain[J]*g.T[J])]
            opt=int(path.max());gap=int(np.maximum(gain[g.T],0).sum())
            for a in records:
                if s!=a['s'] or k!=a['seed']:continue
                j=acts[a['policy']];b=int(path[j])
                res=pilot+b
                action=np.where(g.T,0,g.idx)
                action[J[:j][g.T[J[:j]]]]=1
                assert int(arr[I,action].sum())+common-base==res
                err=a['pilot']-pilot+np.r_[0,np.cumsum(votes)]-path
                assert err[j]==a['total']-res
                scored.append(dict(**a,pilot_true=pilot,pending_true=b,total_true=res,base=base,service=base+res,
                    oracle=opt,oracle_net=opt+pilot,unconstrained=gap,unconstrained_net=gap+pilot,
                    max_error=int(err.max()),covered=int(err[j]<=a['charge']),all_covered=int(err.max()<=a['charge'])))
                if a['policy']=='line':print('result',s,k,pilot,b,res,opt,gap,int(err.max()),a['charge'])
    csvfile(FOLDER/'realized.csv',scored)
    print('done',write(FOLDER/'complete.json',dict(files=checks('7',6),prediction=sha(LOCK),
         code=sha(ROOT/'src'/'grade444.py'),outcome=sha(FOLDER/'realized.csv'))))
if __name__=='__main__':run()
