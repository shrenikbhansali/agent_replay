"""Aggregate variances equally over the specified training seeds, keeping coordinate errors."""
from stats_io import *
import pandas as pd
import numpy as np


def tables():
    rows=[pd.read_csv(s) for s in sorted((RES/'ordinal').glob('*_*.csv')) if '_quick' not in s.name]
    assert len(rows)==16
    data=pd.concat(rows,ignore_index=True)
    bounds=pd.read_csv(RES/'ordinal_constants.csv')
    ident=['dataset','model','seed','split','change','q','n']
    assert not bounds.duplicated(ident).any() and not data.duplicated(ident+['B','method']).any()
    df=data.merge(bounds,on=ident,how='left',validate='many_to_one')
    assert df['C_lo'].notna().all() and df[ident].drop_duplicates().shape[0]==88
    assert df.expected_unique.le(df.B+1e-8).all()
    assert df.rmse_up.ge(0).all() and df.rmse_down.ge(0).all()
    assert np.allclose(df.worst,np.maximum(df.rmse_up,df.rmse_down))
    assert df.multiplier_low.ge(1).all() and (df.multiplier_low>1).eq(df.exact_equal==0).all()
    assert df.loc[df.q==2,'exact_equal'].eq(1).all()
    keys=[k for k in ident if k!='seed']+['B','method']
    a=df.copy()
    for c in ['rmse_up','rmse_down','worst','mc_se_up','mc_se_down']:a[c]=a[c]**2
    means=a.groupby(keys).agg({'seed':'count','pilots':'mean','expected_unique':'mean','rmse_up':'mean','rmse_down':'mean',
       'worst':'mean','mc_se_up':'mean','mc_se_down':'mean','multiplier_low':'mean','C_lo':'mean','Q_lo':'mean',
       'missed_up':'mean','missed_down':'mean','minus':'mean','plus':'mean','tie':'mean'}).reset_index()
    assert np.all(np.where(means.model=='olmo1',3,1)==means.seed)
    for c in ['rmse_up','rmse_down','worst','mc_se_up','mc_se_down']:means[c]=np.sqrt(means[c])
    means['max_after']=np.maximum(means.rmse_up,means.rmse_down)
    means.rename(columns={'seed':'nfits','worst':'rms_over_fit_max'},inplace=True)
    means.to_csv(RES/'ordinal_means.csv',index=False)
    df.to_csv(RES/'ordinal_all.csv',index=False)
    print('total',len(df),'means',len(means))
    df=means[(means.dataset=='wmt')&means.change.str.contains('MBR')&(means.model=='olmo1')&(means.q==3)].copy()
    for p in [.02,.05,.10,.25]:
        d=df[df.B==np.floor(df.n*p)]
        v=d.pivot(index='method',columns='split',values='rms_over_fit_max')
        print('fraction',p)
        print((100*v).round(3).to_string())
    return means


if __name__=='__main__':tables()
