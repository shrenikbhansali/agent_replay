"""Compare note 51, preserving finite targets. MC errors do not measure test set uncertainty."""
from stats_io import *
import pandas as pd
from square import NOMINAL,OBJ

KEY=['dataset','split','size','change','order']
ID=KEY+['n','n00','n01','n10','n11','seed']
def prepare(tag='qa'):
    if tag=='qa':
        base=pd.read_csv(RES/'qa_binary.csv')
        base=base[(base.order=='native')&(base.change=='sft-to-dpo')].copy()
        tab=pd.concat([pd.read_csv(RES/'square'/f'qa_{i}.csv') for i in (1,7)],ignore_index=True)
    else:
        base=pd.read_csv(RES/f'rare_{tag}.csv')
        tab=pd.read_csv(RES/'square'/f'{tag}.csv')
        for z in [base,tab]:z['size']=0;z['order']='original'
    assert np.all(tab.B==tab.n*tab.percent//100)
    keys=tab[ID].drop_duplicates()
    assert keys.equals(keys.drop_duplicates(KEY))
    old=[]
    for pc in (2,10):
        b=base[base.B==base.n*pc//100].copy()
        b['percent']=pc
        z=b[ID].drop_duplicates()
        assert len(keys)==len(z)==len(keys.merge(z,on=ID))
        old.append(b)
    cols=set(tab)&set(base)
    assert set(tab)-cols=={'percent'}
    allrows=pd.concat([tab]+[b[tab.columns] for b in old],ignore_index=True)
    assert not allrows.duplicated(KEY+['percent','task','method']).any()
    assert np.all(allrows.max_spent<=allrows.B)
    assert np.all(allrows.mean_spent<=allrows.B+1e-7)
    assert np.all(allrows.rmse>=0) and not allrows.isna().any().any()
    allrows=allrows.merge(base[ID+['r','G','C_local']].drop_duplicates(),on=ID,validate='m:1')
    allrows['share']=allrows.mean_spent/allrows.B
    allrows['joint']=~allrows.method.str.endswith('_individual')
    allrows['biased']=allrows.method.isin(['cycle_shrink','reuse_biased'])
    allrows['case']=allrows['size'].astype(str)+'-'+allrows.split+'-'+allrows.change
    return allrows


def reduce(tab,keys):
    rows=[]
    for val,g in tab.groupby(keys):
        assert g.case.nunique()==len(g)
        rms=np.sqrt(np.mean(g.rmse**2))
        rows.append(dict(zip(keys,val),cells=len(g),rms=rms,
          mc_delta_se_sum=g.mse_se.mean()/max(2*rms,1e-14),
          shared=g.joint.all(),biased=g.biased.any(),spent=g.share.mean(),
          first=np.sqrt(np.mean(g.first_rms**2)),second=np.sqrt(np.mean(g.second_rms**2)),
          max_bias=abs(g.mean_error).max(),max_bias_se=g.mean_error_se.max()))
    return pd.DataFrame(rows)


def compare(rows):
    keys=['dataset','percent','method','task']
    z=reduce(rows,keys)
    s=rows[(rows.joint)].sort_values('rmse').drop_duplicates(KEY+['method','percent'],keep='last').copy()
    s['task']='worst'
    # SE column here pertains to observed maximizer, without selection adjustment.
    out=pd.concat([z,reduce(s,keys)],ignore_index=True)
    out.to_csv(RES/'square/pooled.csv',index=False)
    main=out[(out.dataset=='qa')&out.percent.isin([2,10])]
    print('QA, RMS over equal-vote fixed task-size cases, pp')
    print((100*main.pivot(index='method',columns=['percent','task'],values='rms')).round(4).to_string())
    print('QA, max MC SE sum by task across methods in pp')
    print((main.groupby(['percent','task']).mc_delta_se_sum.max()*100).round(5).to_string())
    f=main[main.task=='regression'].pivot(index='method',columns='percent',values='rms')
    print('gain retained, 2%',(f.loc['srs',2]-f.loc['sq_reg',2])/(f.loc['srs',2]-f.loc['cross_rare',2]))
    print('human regression subsets')
    print((100*out[(out.dataset!='qa')&(out.task=='regression')&out.percent.isin([2,10])].pivot(
       index='method',columns=['dataset','percent'],values='rms')).round(4).to_string())
    focus=rows[(rows.task=='regression')&(rows.dataset=='qa')&rows.percent.isin([2,10])]
    sub=focus.pivot(index=['size','split','r','percent'],columns='method',values='rmse')
    print((sub[['sq_reg','sq_all','srs','cycle','cycle_shrink','cross_rare','neyman_individual','inverse','aipw','rb_aipw','ambiguity_individual']]*100).round(3).to_string())
    print('wins for sq_reg over...')
    print(sub.gt(sub.sq_reg,axis='index').groupby('percent').sum().T.to_string())
    stat=rows.loc[(rows.mean_error_se>1e-10)&~rows.biased].copy()
    stat['z']=stat.mean_error/stat.mean_error_se
    print('mean error / MC se',stat.groupby('method').z.agg(['min','max','mean','count']).round(4).to_string())
    print('number of zero se nonzero errors',len(rows.loc[(rows.mean_error_se<=1e-10)&~rows.biased&(abs(rows.mean_error)>1e-7)]))
    print('nrow',len(rows))


if __name__=='__main__':
    v=pd.concat([prepare(x) for x in ('qa','wmt','rubric','judgment')],ignore_index=True)
    v.to_csv(RES/'square/combined.csv',index=False)
    compare(v)
