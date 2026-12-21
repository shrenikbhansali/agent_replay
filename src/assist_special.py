"""Leave-one-out influence diagnostics on all six full text censuses."""
from news_law import table
from assist_features import get_features
from assist_law import basis,io,N,np

def main():
    b=3
    x=get_features(b)
    f=basis(x);d=f.shape[1]
    h=(f*f).sum(1)/N
    significant=np.flatnonzero(x[:,5])
    assert len(significant)==6
    print('outside',np.max(h[x[:,5]==0]))
    full=[]
    for sid in range(6):
        xy=table(sid,b);y=xy[0];z=(y&~xy[1:]).T
        fit=np.linalg.lstsq(x,z,rcond=None)[0]
        estimates=x@fit
        err=(estimates-z)/(1-h[:,None])
        mag=np.abs(err).max(1)
        seen=np.unique(np.r_[significant,np.flatnonzero(y)])
        print('sid',sid,'sumsq',np.sum(err**2,axis=0),'within',np.sum(err[seen]**2,axis=0))
        for i in seen[np.argsort(-h[seen])]:
            keep=np.arange(N)!=i
            pred=x[i]@np.linalg.lstsq(x[keep],z[keep],rcond=None)[0]
            np.testing.assert_allclose(pred-z[i],err[i],atol=1e-9)
            full.append(dict(sid=sid,row=i,m=int(y.sum()),key=int(x[i,1]),hit=int(y[i]),
                   t1=int(z[i,0]),t2=int(z[i,1]),score=x[i,4],leverage=h[i],
                   error1=err[i,0],error2=err[i,1],e1=estimates[i,0]-z[i,0],e2=estimates[i,1]-z[i,1]))
            if sid==4 or h[i]>.9:print(i,h[i],y[i],z[i],err[i])
    io.write('assist/influence.csv',full)
if __name__=='__main__':main()
