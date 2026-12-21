"""Complete comparisons. Equally weighted cells, no metric ranking by precision."""
from stats_io import *
import pandas as pd


def main():
    pairs=pd.read_csv(RES/'qa_pairs.csv')
    primary=pairs[(pairs.change=='sft-to-dpo')&(pairs.order=='native')]
    assert len(pairs)==144 and len(primary)==16
    print('primary hit',primary.hit.sum(),len(primary))
    compute=pd.read_csv(RES/'qa_compute.csv')
    assert np.all(compute.omitted==0) and np.all(compute.replay_max==0.)
    print('compute',compute.groupby('size')[['tokens','padded','score_s','total_s','ties','changed_on_identical']].sum())
    def get(stem):
        fs=sorted((RES/'qa').glob(stem+'_*.csv'))
        assert len(fs)==6
        data=pd.concat(map(pd.read_csv,fs),ignore_index=True)
        data.to_csv(RES/('qa_'+stem+'.csv'),index=False)
        return data
    a=get('binary')
    assert np.all(a.mean_spent<=a.B+1e-7) and np.all(a.max_spent<=a.B)
    assert not a.duplicated(['size','split','order','change','method','task','B']).any()
    print('records',len(a))
    keys=['task','method','order','change']
    rows=[]
    for frac in [.02,.1]:
        x=a[a.B==np.floor(a.n*frac)].copy()
        for z in [x,x[x.r<=.2],x[(x.r>.2)&(x.r<=.35)],x[x.r>.35]]:
            if len(z)==0:continue
            band='all' if len(z)==len(x) else ('r<=.20' if z.r.max()<=.2 else ('.20<r<=.35' if z.r.max()<=.35 else 'r>.35'))
            for val,g in z.groupby(keys,sort=True):
                assert np.all(g.rmse>=0.)
                rows.append(dict(zip(keys,val),B_frac=frac,band=band,cells=len(g),
                  rms=np.sqrt(np.mean(g.rmse**2)),
                  # Count seed reuse across cells as unknown MC covariance, add SEs conservatively.
                  mc_se_sum=g.mse_se.mean()/max(2*np.sqrt(np.mean(g.rmse**2)),1e-15),
                  spent=(g.mean_spent/g.B).mean(),first=np.sqrt(np.mean(g.first_rms**2))))
    z=pd.DataFrame(rows)
    z.to_csv(RES/'qa_rare_bands.csv',index=False)
    focus=(z.task=='regression')&(z.order=='native')&(z.change=='sft-to-dpo')
    summary=z[focus&(z.B_frac==.02)]
    print('primary RMS in pp at .02')
    print((summary.pivot(index='method',columns='band',values='rms')*100).round(4).to_string())
    f=a[(a.order=='native')&(a.change=='sft-to-dpo')&(a.task=='regression')&(a.B==np.floor(.02*a.n))]
    print((f.pivot(index=['size','split','r'],columns='method',values='rmse')[['cross_rare','srs','cycle','ambiguity_individual']]*100).round(3).to_string())
    k=get('constants');u=get('ordinal');m=get('local')
    ident=['order','change','split','q','n']
    assert len(k)==len(m)==72
    assert not k.duplicated(ident).any() and not m.duplicated(ident).any()
    assert np.all(u.expected_unique<=u.B+1e-7)
    print('all ordinal records',len(u))
    v=m[(m.order=='native')&(m.change=='sft-to-dpo')&(m.q==3)]
    print(v[['split','C','Q','C_local','Q_local','G','global_cost','local_cost']].round(5).to_string(index=False))
    assert np.all(k[k.q==2].exact_equal==1)
    for q in (2,3):
        block=u[(u.order=='native')&(u.change=='sft-to-dpo')&(u.q==q)&(u.B==np.floor(.02*u.n))]
        print(q,'2% rms max marginal')
        print((np.sqrt(block.assign(worst=block.worst**2).groupby('method').worst.mean())*100).round(4).to_string())


if __name__=='__main__':main()
