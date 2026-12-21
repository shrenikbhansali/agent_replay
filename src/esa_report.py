"""Cross-study evaluation, using separate panels, fit seeds and error conventions."""
from stats_io import *
import pandas as pd
from wmt25_data import NAMES
P=NAMES[0]+'-to-'+NAMES[1]
def get(which,n):
    paths=sorted((RES/'esa').glob(which+'_*.csv'))
    assert len(paths)==n,(which,paths)
    tab=pd.concat(map(pd.read_csv,paths),ignore_index=True)
    tab.to_csv(RES/f'esa_{which}.csv',index=False)
    return tab


def run():
    a=get('constants',4)
    m=get('more_constants',4)
    z=get('proportional',4)
    f=get('finite',4)
    r=get('reference',6)
    b=get('more_reference',6)
    assert len(a)==len(m)==48 and len(z)==64
    assert not m.duplicated(['model','seed','q','change','panel']).any()
    assert np.all(f.expected_unique<f.B+1e-7) and np.all(r.maximum<=r.B)
    print('global local ratio',m.groupby('q')[['global_cost','local_cost']].agg(['min','max']).round(6).to_string())
    print('proportional',z.groupby(['alpha','q'])[['ratio','ratio_min']].agg(['min','max']).round(6).to_string())
    print('max gaps',np.max(z.Q_upper-z.Q_lower),np.max(z.G_upper-z.G_lower),np.max(z.C_upper-z.C_lower))
    print('grade direction',a[(a.q==3)&(a.panel==0)&(a.change==P)][['model','seed','minus','plus','tie','pred_dir_acc','missed_up','missed_down']].round(4).to_string(index=False))
    keys=['model','change','panel','B','q','method']
    g=f.assign(mse=f.worst**2,up=f.rmse_up**2,down=f.rmse_down**2).groupby(keys).agg(
        mse=('mse','mean'),mu=('up','mean'),md=('down','mean'),mc_up=('mc_se_up','max'),mc_down=('mc_se_down','max'),
        expected=('expected_unique','mean'),nfits=('seed','size')).reset_index()
    g['rms']=np.sqrt(g.mse)
    g['worst_after']=np.sqrt(np.maximum(g.mu,g.md))
    g.to_csv(RES/'esa_ordinal_means.csv',index=False)
    first=g[(g.q==3)&(g.change==P)&(g.B==56)]
    print('primary ternary pp')
    print((first.pivot(index='method',columns=['panel','model'],values='rms')*100).round(4).to_string())
    high=r[(r.cap==.02)].copy()
    sub=high[(high.panel==0)&(high.change==P)]
    print('binary grade experiment on the same pair, pp')
    print((100*np.sqrt(sub.assign(mse=sub.rmse**2).pivot_table(index='model',columns='method',values='mse'))).round(4).to_string())
    print('WMT22 trained performance and severity probabilities')
    base=b.copy()
    base['year']=b.split.str[:2]
    print(base.groupby(['year','model'])[['x_acc','y_acc','pred_dir_acc','pred_error']].mean().round(5).to_string())
    table=high.assign(year=high.split.str[:2],mse=high.rmse**2).pivot_table(index=['year','model'],values='mse',columns='method')
    print((100*np.sqrt(table)).round(3).to_string())


if __name__=='__main__':run()
