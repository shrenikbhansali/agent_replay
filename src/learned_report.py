"""Tables for predeclared 121 and retrospective LS controls for 117."""
import sys,math
import numpy as np
import stats_io as io

def summarise(folder,panels,controls):
    loc=io.RES/folder
    back=folder=='assist'
    if back:
        arms=[]
        tasks=['prefix-3','prefix-5','prefix-9','full']
    else:
        arms=io.csv_rows(loc/'arms.csv')
        tasks=['prefix-3','full']
    allrows=[]
    for r in panels:
        if r['method']=='fit':
            assert float(r['mse'])<=1.086*float(r['best'])+6*float(r['se'])+1e-10
        if back or r['method']=='top':
            r.update(paid='',paid_error='')
        else:
            a,=[a for a in arms if a['sid']==r['sid']and a['band']==r['band']and a['method']=='fit'
                   and a['variant']==('adjusted'if r['method']=='fit'else 'raw')]
            r.update(paid=a[r['metric']],paid_error=a['err'+r['metric'][-1]])
    allrows=panels+controls
    for r in allrows:
        if r['method'] in ('best','projection'):
            r.update(paid='',paid_error='')
        if float(r['best'])>0:r['oracle_ratio']=float(r['mse'])/float(r['best'])
        if float(r['ref'])>0:r['quota_ratio']=float(r['mse'])/float(r['ref'])
        if r['paid']!='':
            assert abs(float(r['paid'])-int(r['value'])-float(r['paid_error']))<1.e-6
    assert len(allrows)==9*len(tasks)*6*2
    io.write(folder+'/comparisons.csv',allrows)
    rows=[]
    for key,g in io.group(allrows,['task','metric','method']).items():
        assert len(g)==len(set(v['sid']for v in g))==6
        def vals(k):return np.array([float(r[k])for r in g])
        mu=lambda k:np.mean(vals(k))
        se=lambda k:np.linalg.norm(vals(k))/len(g)
        t,metric,which=key
        pri={'best':mu('best'),'ref':mu('ref')}
        row=dict(task=t,metric=metric,method=which,n=6,value=int(sum(vals('value'))),hits=int(sum(vals('m'))),
                 mse=mu('mse'),se=se('se'),best=pri['best'],ref=pri['ref'],root=np.sqrt(mu('mse')),
                 rank_loss=sum(int(r.get('deficient',0))for r in g))
        if g[0]['paid_error']!='':
            row.update(realized_rmse=np.sqrt(mu_sq(vals('paid_error'))),realized_mae=np.abs(vals('paid_error')).mean(),
                realized_max=np.max(np.abs(vals('paid_error'))))
        if 'paired'in g[0]:row.update(paired=mu('paired'),s_paired=se('s_paired'))
        for name,value in pri.items():
            row['r_'+name]=mu('mse')/value if value else ''
            row['s_'+name]=se('se')/value if value else ''
        rows.append(row)
    io.write(folder+'/comparison_summary.csv',rows)
    aggregate=[];rec={}
    for (t,method),g in io.group(rows,['task','method']).items():
        assert len(g)==2
        mx=lambda k:max(v[k]for v in g)
        val=mx('mse')
        r=dict(task=t,method=method,root=math.sqrt(val),mse=val,se=mx('se'),ref=mx('ref'),
                best=mx('best'),low=max(u['mse']-2.25*u['se']for u in g),
                high=max(u['mse']+2.25*u['se']for u in g))
        for k in ('realized_rmse','realized_mae','realized_max','paired','s_paired'):
            if k in g[0]:r[k]=mx(k)
        for p in ('ref','best'):
            for key,label in [('r','mse'),('low','low'),('high','high')]:
                r[key+'_'+p]=r[label]/mx(p)if mx(p)>0 else ''
        aggregate.append(r)
        rec[t,method]=r
    ordered=sorted(aggregate,key=lambda r:(tasks.index(r['task']),r['mse']))
    io.write(folder+'/comparison_pooled.csv',ordered)
    for r in ordered:
        print(r['task'],r['method'],*[f'{r[k]:.6g}'if r.get(k,'')!=''else '-'for k in
             ('root','r_ref','r_best','low_best','high_best','realized_rmse','s_paired')])
    if back:return
    c=rec['prefix-3','fit'];other=rec['prefix-3','top']
    small=[r for r in controls if r['method']=='quota'and r['task']=='full'and r.get('single_lower','')!='']
    primary=bool(c['best'] and c['ref']and c['high_ref']<1 and c['high_best']<=1.03)
    print('primary',primary,c['high_ref'],c['high_best'])
    print('secondary top',other['mse']<c['mse'],other['high']<c['low'],other['mse'],c['mse'])
    print('secondary leverage',any(float(v['single_lower'])>2 for v in small),
          [(r['sid'],r['metric'],r['single_lower'])for r in small])
    for t in tasks:
        one=[r for r in rows if r['method']=='quota' and r['task']==t]
        print('counts',t,one[0]['hits'],*(r['value']for r in one))
    for which in ['fit','quota']:
        sel=[x for x in arms if x['method']==which and x['variant']=='adjusted']
        print('batches',which,*[x['batches']for x in sel],'balance',max(float(v['balance'])for v in sel),
            'recheck',max(float(v['recheck'])for v in sel))

def mu_sq(v):return np.mean(v*v)
def main(folder):
    assert folder in ('assist','learned')
    controls=[v for s in range(6)for v in io.csv_rows(io.RES/folder/f'controls_{s}.csv')]
    if folder=='assist':
        panels=io.csv_rows(io.RES/'assist/fit_panel.csv')
    else:panels=[v for s in range(6)for v in io.csv_rows(io.RES/folder/f'panel_{s}.csv')]
    summarise(folder,panels,controls)

if __name__=='__main__':main(sys.argv[1])
