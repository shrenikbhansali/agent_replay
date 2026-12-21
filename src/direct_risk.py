"""Studies in note 54. All replays act on the same randomized logs as 51-53."""
from stats_io import *
import direct as di
import rare_risk as rr
import square_risk as sr
import square as sq
import functools
import time


@functools.lru_cache(None)
def mixture(pc,method):return di.Direct(pc/100,method=='two_minimax')


def stream():
    for name in ['transfer/combined_p','transfer/combined_w','square/combined']:
        for row in csv_rows(RES/(name+'.csv')):
            if row['percent']=='2' and row['method']=='sq_reg' and row['task']=='regression':
                yield row


def simulate(row):
    n=int(row['n'])
    count=np.array([int(row[k]) for k in ('n00','n01','n10','n11')])
    assert count.sum()==n and int(row['reps'])==65536
    seed=int(row['seed'])
    reps=int(row['reps'])
    truth=count[1]/n
    key={k:row[k] for k in ('dataset','case','n','n00','n01','n10','n11','seed','reps')}
    tabs=rr.split_tables(count,reps,np.random.default_rng(seed))
    full=tabs.sum(1)
    halves=[sr.Half(tabs[:,j],tabs[:,1-j]) for j in range(2)]
    assert all(not h.edge.any() for h in halves)
    log=sr.logs(full)
    m=log.sum(-1)
    direct=log[:,[0,3]]
    eligible=m[:,[0,3]]
    condvar=direct.prod(-1)/np.maximum(1,eligible*(eligible-1))
    selected=di.single(*di.margin(m),1.,'rare')
    _,single,coef,total=rr.orientation_eval(full,selected)
    for pc in (2,5,10,25):
        B=n*pc//100
        bills=[(B+1)//2,B//2]
        # Restore the frozen design to estimate paired Monte Carlo differences.
        res=[h.candidate(b,sr.loadlib(pc,'reg')) for h,b in zip(halves,bills)]
        base=sum(h.n/n*z[0][:,0] for h,z in zip(halves,res))**2+sum((h.n/n)**2*z[1][:,0] for h,z in zip(halves,res))
        if pc==2:assert abs(np.sqrt(base.mean())-float(row['rmse']))<2e-12
        def add(name,err,var,paid):
            mse=err*err+var
            diff=mse-base
            assert paid.min()>=0 and paid.max()<=B and np.isfinite(mse).all()
            s=lambda v:np.std(v,ddof=1)/np.sqrt(len(v))
            return dict(**key,percent=pc,method=name,B=B,rmse=np.sqrt(mse.mean()),mse_se=s(mse),first_rms=np.sqrt(np.mean(err*err)),
                second_rms=np.sqrt(var.mean()),mean_error=err.mean(),mean_error_se=s(err),mean_spent=paid.mean(),
                min_spent=paid.min(),max_spent=paid.max(),vs_sq_reg=diff.mean(),paired_se=s(diff))
        yield add('direct_reuse_biased',single[:,0]-truth,coef[:,0]*(1/B-1/total.clip(1)).clip(0.),np.minimum(B,total))
        for how in ('equal','prop','neyman'):
            alloc=di.conditional_plan(m,B,how)
            assert ((eligible>=alloc)&((alloc>0)|(eligible==0))).all()
            var=((eligible/n)**2*condvar*(1/alloc.clip(1)-1/eligible.clip(1))).sum(1)
            yield add('cond_'+how,np.zeros(reps),var,alloc.sum(1))
        for method in ('direct_rare','single_prod','single_minimax','two_prod','two_minimax'):
            mu=np.zeros(reps);var=np.zeros(reps);paid=np.zeros(reps)
            for h,b in zip(halves,bills):
                if method.startswith('two_'):
                    size,w=mixture(pc,method).set(h.c,b)
                    quota=sq.redistribute(size,h.m,b)
                    assert np.all((w<1e-12)|(h.m[:,0]==0)|(quota[:,0]>0))
                    assert np.all((w>1-1e-12)|(h.m[:,3]==0)|(quota[:,3]>0))
                    p=h.t[:,:,1]/h.side
                    val=w*p[:,0]+(1-w)*p[:,1]
                    co=(h.prop**2*h.var*(1/quota.clip(1)-1/h.m.clip(1)))
                    v=w**2*co[:,0]+(1-w)**2*co[:,3]
                    spend=quota.sum(1)
                else:
                    sel=di.single(*di.margin(h.c),pc/100,method.split('_')[1])
                    N,y,c,M=rr.orientation_eval(h.t,sel)
                    val=y[:,0]
                    v=c[:,0]*(1/b-1/M.clip(1)).clip(0.)
                    spend=np.minimum(b,M)
                mu+=(h.n/n)*val
                var+=(h.n/n)**2*v
                paid+=spend
            yield add(method,mu-truth,var,paid)


def main(i,k):
    data=list(stream())
    rows=[]
    tic=time.monotonic()
    for j,u in enumerate(data):
        if j%k!=i:continue
        print('start',j,u['dataset'],u['case'])
        r=list(simulate(u));rows+=r
        print('pp 2%',[(h['method'],round(h['rmse']*100,3)) for h in r if h['percent']==2],'elapsed',round(time.monotonic()-tic,2))
    write(f'direct/part{i}.csv',rows)


if __name__=='__main__':main(*map(int,sys.argv[1:]))
