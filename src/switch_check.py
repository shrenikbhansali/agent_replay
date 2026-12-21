"""Prospectively chosen comparisons in note 85. Replays use complete tables."""
import numpy as np
import math,sys
import stats_io as io
from round_replay import NAMES
from switch_moments import rows


def grid(w):
    trial=io.csv_rows(io.RES/f'rounds/synthetic_{w}.csv')
    prior=[v for v in trial if int(v['b'])==4]
    records=[]
    for (N,M),block in io.group(prior,['n','m']).items():
        n,m=int(N),int(M)
        ts=[int(r['t']) for r in block]
        original={int(r['t']):r for r in block}
        for r in rows(n,w,m,ts):
            v=original[r['t']]
            r.update(original=float(v['ratio']),original_se=float(v['ratio_se']))
            records.append(r)
    io.write(f'rounds/switch_synth_{w}.csv',records)
    print('synth',w,len(records))
    for kind in ['simple','switch']:
        for n in sorted(set(int(v['n']) for v in records)):
            item=max([v for v in records if v['method']==kind and int(v['n'])==n],key=lambda v:v['worst'])
            print(kind,*[item[k] for k in ('n','W','m','argmax','worst','worst_se','sparse')])


def design(group):
    wili=group=='wili'
    archive=io.csv_rows(io.RES/('wili/risk.csv' if wili else f'rounds/replay_{group}.csv'))
    prior=[r for r in archive if r['method']=='four']
    records=[]
    keys=['task','tariff'] if wili else ['panel','W']
    for (panel,tariff),block in io.group(prior,keys).items():
        info=block[0]
        n,m,w=[int(info[key]) for key in ('n','m','W')]
        ts=[int(r['t']) for r in sorted(block,key=lambda v:int(v['side']))]
        ident=NAMES.index(group) if not wili else 99
        if group=='eager' and int(panel)<2:ident=NAMES.index('mig')
        if n<16*w:
            # The proposal's tiny-table fallback estimates from the uniform
            # prefix. X is skipped on known zeros with no change to the loss.
            for method in ['switch','simple']:
                for i,t in enumerate(ts,1):
                    s=n//(1+w);p=t/n
                    v=p*(1-p)*(n-s)/(s*(n-1))
                    out=dict(n=n,m=m,W=w,side=i,t=t,method=method,sparse=0.,reps=0,mse=v,se=0.,pp=100*math.sqrt(v),
                             cost=s*(1+w*m/n),y=s,verified=s*m/n)
                    records.append(dict(group=group,tariff=tariff,panel=panel,dataset=info['dataset'],**out))
            continue
        seed=[85172,ident,int(panel),w]
        result=rows(n,w,m,ts,131072 if wili else 65536,seed)
        for r in result:
            records.append(dict(group=group,tariff=tariff,panel=panel,dataset=info['dataset'],**r))
    io.write(f'rounds/switch_{group}.csv',records)
    print(group,len(records))


def merge(wili):
    synthetic=[];leaders=[]
    for w in [1,2,20]:
        synthetic+=io.csv_rows(io.RES/f'rounds/switch_synth_{w}.csv')
    for k,g in io.group(synthetic,['W','n','method']).items():
        r=max(g,key=lambda v:float(v['worst']))
        best=max(g,key=lambda v:float(v['ratio']))
        prev=max(g,key=lambda v:float(v['original']))
        leaders.append(dict(**{v:r[v] for v in ['n','W','method','m','argmax','worst','worst_se']},
                  grid=best['ratio'],grid_m=best['m'],grid_t=best['t'],grid_se=best['ratio_se'],
                  original=prev['original'],prior_m=prev['m'],prior_t=prev['t'],prior_se=prev['original_se']))
    io.write('rounds/switch_grid.csv',leaders)
    for label,condition in [('all',lambda v:True),('large',lambda v:int(v['W'])<=2 and int(v['n'])>=200000)]:
        block=[v for v in leaders if condition(v) and v['method']=='switch']
        print('prediction',label,max(float(v['grid']) for v in block),max(float(v['worst']) for v in block))
    groups=NAMES+(['wili'] if wili else [])
    actual=[r for group in groups for r in io.csv_rows(io.RES/f'rounds/switch_{group}.csv')]
    actual+=[dict(v,group='mig_mc') for v in actual if v['group']=='mig' and int(v['panel'])<2]
    summaries=[]
    for (group,w,tariff,kind,side),g in io.group(actual,['group','W','tariff','method','side']).items():
        den=len(g)**(2 if group in ('7','13') else 1)
        mse=sum(float(v['mse']) for v in g)/den
        sig=math.sqrt(sum(float(v['se'])**2 for v in g))/den
        summaries.append(dict(group=group,W=w,tariff=tariff,method=kind,side=side,tables=len(g),
            mse=mse,se=sig,pp=100*math.sqrt(mse),mcse_pp=50*sig/math.sqrt(mse) if mse else 0.,
            sparse=np.mean([float(v['sparse']) for v in g]),cost=np.mean([float(v['cost']) for v in g])))
    comp=io.csv_rows(io.RES/'rounds/max.csv')
    if wili:comp+=[dict(v,group='wili') for v in io.csv_rows(io.RES/'wili/summary.csv')]
    worst=[]
    for (group,w,tariff,kind),g in io.group(summaries,['group','W','tariff','method']).items():
        r=max(g,key=lambda v:v['pp']).copy()
        controls={v['method']:float(v['pp']) for v in comp if v['group']==group and v['W']==w and v.get('tariff',w)==tariff}
        for tag in 'uniform quota reserve four rolling_fit oracle_screen'.split():
            r['to_'+tag]=r['pp']/controls[tag] if controls[tag] else None
            r[tag]=controls[tag]
        worst.append(r)
        if kind=='switch':
            print(group,w,tariff,*[round(r[k],7) for k in ('pp','mcse_pp','to_quota','to_four','sparse')])
    suffix='' if wili else '_partial'
    io.write('rounds/switch_marginal'+suffix+'.csv',summaries)
    io.write('rounds/switch_max'+suffix+'.csv',worst)


if __name__=='__main__':
    if sys.argv[1] in ('merge','partial'):merge(sys.argv[1]=='merge')
    elif sys.argv[1]=='grid':grid(int(sys.argv[2]))
    else:
        for tag in sys.argv[1:]:design(tag)
