"""Pool note 54 with 51-53 and report paired Monte Carlo errors."""
from stats_io import *
import pandas as pd
from square_report import reduce
from direct import solve
from direct_risk import stream

ID=['dataset','case','percent']
KEY=ID+['method']
BASE=KEY+['n','seed','rmse','mse_se','mean_error','mean_error_se','B','mean_spent','first_rms','second_rms','min_spent','max_spent','reps']


def main():
    old=pd.concat([pd.read_csv(RES/(tag+'.csv')) for tag in ('transfer/combined_p','transfer/combined_w','square/combined')])
    old=old[old.task=='regression'][BASE].copy()
    fresh=pd.concat([pd.read_csv(RES/f'direct/part{i}.csv') for i in range(8)])
    assert len(fresh)==len(list(stream()))*9*4
    base=old[old.method=='sq_reg'][ID+['rmse','B','n','seed']]
    f=fresh.merge(base,on=ID+['B','n','seed'],validate='m:1',suffixes=('','_old'))
    assert len(f)==len(fresh) and abs(f.rmse**2-f.rmse_old**2-f.vs_sq_reg).max()<1e-14
    assert np.all(f.max_spent<=f.B) and np.all(f.mean_spent<=f.B+1e-7)
    data=pd.concat([old,fresh[BASE+['vs_sq_reg','paired_se']]],ignore_index=True)
    data['share']=data.mean_spent/data.B
    data['joint']=False
    data['biased']=data.method.str.contains('biased')|data.method.str.contains('shrink')
    assert not data.duplicated(KEY).any()
    pivot=data.pivot(index=ID,columns='method',values='rmse')
    win=(pivot.gt(pivot.sq_reg,axis='index')&pivot.notna()).groupby(['dataset','percent']).sum().stack().reset_index(name='sq_wins')
    z=reduce(data,['dataset','percent','method']).merge(win,on=['dataset','percent','method'],validate='1:1')
    g=fresh.copy()
    g['clear_win']=g.vs_sq_reg>3*g.paired_se+1e-18
    g['clear_loss']=g.vs_sq_reg<-(3*g.paired_se+1e-18)
    p=g.groupby(['dataset','percent','method']).agg(max_se=('paired_se','max'),se_sum=('paired_se','mean'),
        sq_win3=('clear_win','sum'),sq_loss3=('clear_loss','sum')).reset_index()
    summary=z.merge(p,on=['dataset','percent','method'],how='left',validate='1:1')
    for pc in (2,10):
        print('regression',pc)
        print((100*summary[summary.percent==pc].pivot(index='method',columns='dataset',values='rms')).round(4).to_string())
        print(summary[(summary.percent==pc)&(summary.dataset=='transfer')][['method','rms','sq_wins','sq_win3','sq_loss3','se_sum','max_bias','spent']].round(7).to_string(index=False))
    g=fresh[~fresh.method.str.contains('biased')&(fresh.mean_error_se>1e-10)]
    print('max mean error z',max(abs(g.mean_error/g.mean_error_se)))
    print('max deterministic bias',max(abs(fresh.loc[(fresh.mean_error_se<1e-10),'mean_error'])))
    data.to_csv(RES/'direct/combined.csv',index=False)
    summary.to_csv(RES/'direct/pooled.csv',index=False)
    grid=[]
    for pc in (2,5,10,25):
        with np.load(RES/f'square/reg_{pc}.npz') as z:full=z['post']
        with np.load(RES/f'direct/reg_{pc}.npz') as z:
            exceed=z['Q']-full
            j=np.unravel_index(exceed.argmax(),exceed.shape)
            print('grid',pc,'max advantage full',float(exceed[j]),j,'min',exceed.min(),'share>1e-3',np.mean(exceed>1e-3),'full',full.max())
            assert exceed.min()>-3e-4
            grid.append(dict(pct=pc,min=exceed.min(),max=exceed.max(),max_x=(j[0]+1)/100,max_y=(j[1]+1)/100,share=np.mean(exceed>1e-3),
                share_prod=np.mean(z['product_Q']-full>1e-3),max_gap=np.max(z['Q']-z['v'])))
    write('direct/grid.csv',grid)


if __name__=='__main__':main()
