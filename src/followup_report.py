"""Comparisons for the followups 40, 44 and 49. Units are cases, score fractions, and squared-risk ratios."""
from stats_io import *
import pandas as pd


def order():
    a=pd.read_csv(RES/'order.csv')
    z=a[a['mode'].isin(['crossed','confounded'])]
    assert len(z)==180
    r=z[z['style']=='reverse'].merge(z.loc[z['style']=='normal',['dataset','model','mode','seed','S']].rename(columns={'S':'S0'}),on=['dataset','model','mode','seed'],validate='1:1')
    r['minimum']=r[['review','F']].min(axis=1)
    keys=['model','dataset','seed']
    metrics=['S0','S','F','R','review','minimum','both','false_change','missed_change']
    d=r.pivot(index=keys,values=metrics,columns='mode')
    old=d.xs('confounded',axis=1,level=1)
    new=d.xs('crossed',axis=1,level=1)
    diff=new-old
    valid=(old[['S0','S']].min(axis=1)>=.9)&(new[['S0','S']].min(axis=1)>=.9)&(diff[['S0','S']].abs().max(axis=1)<=.03)
    summary=pd.concat([old.add_prefix('conf_'),new.add_prefix('cross_'),diff.add_prefix('delta_')],axis=1)
    summary['stable']=valid
    summary['flip40']=valid&(diff.F>=.40)
    summary['either10']=valid&(diff[['F','R']].max(axis=1)>=.1)
    summary.to_csv(RES/'order_contrasts.csv')
    print('order replication 23 and 47 only')
    block=summary.reset_index()
    p=block[block.seed!=11].groupby(['dataset','model'])
    m=p[['conf_F','cross_F','conf_R','cross_R','conf_review','cross_review','delta_minimum']].mean()
    print(pd.concat([(100*m).round(2),p[['stable','flip40','either10']].sum()],axis=1).to_string())
    print('all seeds (%)')
    print((100*summary.groupby(['dataset','model']).mean()[['conf_F','cross_F','conf_R','cross_R','conf_review','cross_review','delta_minimum']]).round(2).to_string())


def folder(name):
    return pd.concat(map(pd.read_csv,sorted((RES/name).glob('*.csv'))),ignore_index=True)


def sensitivity():
    z=folder('sensitivity')
    z.to_csv(RES/'sensitivity.csv',index=False)
    assert np.max(z.rb_rmse-z.aipw_rmse)<1e-8
    assert np.max(z.maximum-z.B)<=0 and np.max(z.max_bias)<1e-7
    key=['dataset','split','change','task','model','seed','rho','cap']
    names=['srs_rmse','aipw_rmse','graph_rmse','rb_rmse']
    x=z.drop_duplicates(key).set_index(key)[names].join(z.pivot(index=key,columns='method',values='rmse'))
    assert not x.isna().any().any()
    data=np.sqrt((x*x).groupby(['dataset','model','cap','rho']).mean()).reset_index()
    data.to_csv(RES/'sensitivity_summary.csv',index=False)
    print('sensitivity',len(z),'rows',len(x),'conditions','max gap',z.relgap.max(),'max bias',z.max_bias.max())
    tab=data[(data.rho==0)&(data.model=='olmo1')&(data.cap==.02)]
    print('product / naive 1B pp')
    print((tab.set_index('dataset')[x.columns]*100).round(3).to_string())
    print('WMT .02 1B pp across six reference choices')
    print((100*data[(data.cap==.02)&(data.model=='olmo1')&(data.dataset=='wmt')].set_index('rho')[x.columns]).round(3).to_string())
    print('prevalence over references inverse_opt >= best AIPW variant',np.sum(x.inverse_opt>=x[['aipw_by_mean','aipw_by_sd']].min(axis=1)))


def fractions():
    f=folder('fractions')
    b=folder('prior-to-verified/fractions')
    cols=['dataset','model','seed','split','change','q','n']
    a=pd.read_csv(RES/'qa_local.csv')
    a=a[(a.order=='native')&(a.change=='sft-to-dpo')]
    t=pd.concat([a,folder('local_v2')],ignore_index=True)
    assert len(t)==100 and len(f)==len(b)==400
    assert f.G_cuts.notna().all()
    for c in ['Q_sq','C_sq','G_sq']:
        print(c,'max abs change from prior pass',np.max(abs(f.set_index(cols+['alpha'])[c]-b.set_index(cols+['alpha'])[c])))
    z=f.merge(t[cols+['Q','C','G','Q_local','C_local','global_cost','local_cost']],on=cols,validate='m:1')
    assert len(z)==400
    z['lo']=z.Q_lower/z.C_upper
    z['hi']=z.Q_upper/z.C_lower
    z['interval']=z.hi-z.lo
    z.to_csv(RES/'fractions_verified.csv',index=False)
    print('gap range',z[['ratio','ratio_min','lo','hi','interval']].agg(['min','max']).round(6).to_string())
    print('largest',z.nlargest(5,'hi')[cols+['alpha','lo','hi','ratio']].round(5).to_string(index=False))
    print('nllb')
    y=z[(z.dataset=='wmt')&(z.change=='NLLB_Greedy-to-NLLB_MBR_BLEU')]
    print(y.groupby(['split','q','alpha'])[['local_cost','global_cost','lo','hi','ratio']].max().round(6).to_string())
    print('2 percent sup |ratio/sparse - 1|',np.max(abs(y.loc[y.alpha==.02,'ratio']/y.loc[y.alpha==.02,'local_cost']-1)))
    print('QA')
    print(z[z.dataset=='qa'].groupby(['q','alpha'])[['lo','hi','ratio']].max().round(5).to_string())
    print('possible order issues/inconsistent enclosures',sum(z.G_lower>z.C_upper+1e-5),sum(z.Q_upper<z.C_lower-1e-5),sum(z.lo>z.hi+1e-6))


if __name__=='__main__':
    order()
    fractions()
    sensitivity()
