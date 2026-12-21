"""Precommitted equal-cell summaries, literal cost and simulation variance checks for 52/53."""
from stats_io import *
import pandas as pd
from square_report import reduce

REG='regression'
ID=['dataset','family','split','panel']
DES=['percent','task','method']


def get(kind,tag,count):
    files=sorted((RES/'transfer').glob(kind+'_'+tag+'*.csv'))
    assert len(files)==count
    return pd.concat(map(pd.read_csv,files),ignore_index=True)


def section(tag):
    expected={'p':6,'w':3}[tag]
    a=get('risks',tag,expected);v=get('clip',tag,expected)
    assert not a.duplicated(ID+DES).any()
    assert np.all(a.mean_spent<=a.B+1e-8) and np.all(a.max_spent<=a.B)
    assert np.all(a.B==a.percent*a.n//100)
    assert np.all(a.rmse>=0) and a.rmse.notna().all()
    a['share']=a.mean_spent/a.B
    a['joint']=~a.method.str.endswith('_individual')
    a['biased']=a.method.isin(['reuse_biased','cycle_shrink'])
    a['case']=a.family+'/'+a.split+'/'+a.panel.astype(str)
    a.to_csv(RES/f'transfer/combined_{tag}.csv',index=False)
    basis=a[a.joint].sort_values('rmse').drop_duplicates(ID+['percent','method'],keep='last').copy()
    basis['task']='worst'
    x=pd.concat([a,basis],ignore_index=True)
    keys=['dataset','percent','method','task']
    groups=[]
    for family,z in [('all',x),*x.groupby('family')]:
        s=reduce(z,keys)
        s['family']=family
        groups.append(s)
    for tag2,z in x.groupby('panel'):
        s=reduce(z,keys)
        s['family']='panel'+str(tag2)
        groups.append(s)
    out=pd.concat(groups,ignore_index=True)
    out.to_csv(RES/f'transfer/pooled_{tag}.csv',index=False)
    focus=out[(out.family=='all')&out.percent.isin([2,10])&out.task.isin([REG,'worst'])]
    print('primary',tag,'equally weighted pp',x.case.nunique(),'cases')
    print((100*focus.pivot(index='method',columns=['percent','task'],values='rms')).round(4).to_string())
    part=a[(a.percent==2)&(a.task==REG)].pivot(index=['family','panel','split','r'],columns='method',values='rmse')
    print((100*part[['sq_reg','sq_all','srs','cycle','fixed_0','fixed_3','ambiguity_individual','neyman_individual','cross_rare']]).round(3).to_string())
    print('2% wins for sq_reg versus each baseline',part.gt(part.sq_reg,axis=0).sum().to_dict())
    reg=focus[(focus.percent==2)&(focus.task==REG)].set_index('method')
    print('2% RMSE ratios', (reg.loc['sq_reg','rms']/reg.rms).round(4).to_dict())
    print('conservative MC SE sum for sq_reg in pp',100*reg.loc['sq_reg','mc_delta_se_sum'])
    print('actual draw vs integrated',v.sq_z.min(),v.sq_z.max())
    c=v.merge(a[ID+DES+['rmse']],on=ID+DES,validate='1:1',suffixes=['','_prior'])
    assert np.allclose(c.rmse,c.rmse_prior)
    c['err2']=c.clipped_rms**2
    c['sample2']=c.sample_rms**2
    c['abs_bias']=abs(c.mean_clipped)
    print('clipping')
    print(c[(c.task==REG)].groupby(['method','percent']).agg(
          mean_unclip=('sample2',lambda z:100*np.sqrt(z.mean())),mean_clipped=('err2',lambda z:100*np.sqrt(z.mean())),
          max_outside=('outside','max'),max_abs_bias=('abs_bias','max')).round(6).to_string())
    if tag=='p':
        real=pd.read_csv(RES/'pros_realized.csv')
        p=a[(a.percent==2)&(a.method=='sq_reg')]
        data=real.merge(p,on=['family','split','n','B','task','n00','n01','n10','n11'],validate='1:1')
        assert len(data)==24*4
        data['deviation']=data.error/data.rmse
        data.to_csv(RES/'pros_comparison.csv',index=False)
        print('single physical draw per cell')
        print(data.groupby('task').agg(actual_rms=('sq_error',lambda z:100*np.sqrt(z.mean())),
                  expected=('rmse',lambda z:100*np.sqrt(np.mean(z**2))),max_se=('deviation',lambda z:abs(z).max())).round(4).to_string())
        work=pd.read_csv(RES/'pros_compute.csv')
        print(work.groupby('stage')[['n','tokens','control_tokens','padded','load_s','score_s','total_s','ties','extra_pad_flips']].sum().round(4).to_string())
        print(work.groupby('stage')[['replay_max','extra_pad_max']].max())
        assert work.n.sum()==2*3*20179 and work[work.stage=='review'].n.sum()==401*3


if __name__=='__main__':section(sys.argv[1])
