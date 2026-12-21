"""Combine logged instances and design simulations; no model work."""
from assist_law import OUT,MODES,io,np,math,RULES,ARMS
from news import REPORT,TASKS

def main():
    panel=[r for sid in range(6)for r in io.csv_rows(OUT/f'law_{sid}.csv')]
    assert len(panel)==6*4*2*2*len(MODES)
    io.write('assist/law.csv',panel)
    ref={(r['sid'],r['band'],r['method'],r['metric']):float(r['mse'])for r in io.csv_rows(REPORT/'risks.csv')}
    exact=[];rawz=[]
    for r in panel:
        key=tuple(r[k]for k in ['sid','band','method','metric'])
        value=ref[key]
        r['exact']=value
        r['adjusted']=value+float(r['delta'])
        assert np.isclose(float(r['ref']),ref[key[:2]+('quota',key[-1])],rtol=1e-8,atol=1e-10)
        if r['calibration']=='raw':
            assert float(r['delta'])==0
            exact.append(r)
            if value and float(r['se']):rawz.append((abs(float(r['mse'])-value)/float(r['se']),key))
    print('largest raw z-scores',sorted(rawz,reverse=True)[:5])
    print('truncation',sum(int(v['missing']) for v in exact)//2, min(float(v['mineig'])for v in exact))
    print('paid minimum rank',min(int(v['rank'])for v in exact))
    print('logged fitting & direct verification',sum(float(v['fit_time'])for v in exact)/2,sum(float(v['recheck_seconds'])for v in exact)/2)
    rows=[]
    for b,task in enumerate(TASKS):
        print(task)
        for arm in ARMS:
            for metric in ['t1','t2']:
                for what in MODES:
                    sel=[r for r in panel if r['task']==task and r['metric']==metric
                          and r['method']==RULES[arm]and r['calibration']==what]
                    assert len(sel)==len(set(r['sid']for r in sel))==6
                    def vals(field):return np.array([float(r[field])for r in sel])
                    def mean(k):return np.mean(vals(k))
                    def sd(k):return np.linalg.norm(vals(k))/6
                    row=dict(task=task,method=RULES[arm],metric=metric,calibration=what,
                            css=mean('css'),rss=mean('rss'),
                            r2=(1-mean('rss')/mean('css')) if mean('css') else '',
                            ref=mean('ref'),best=mean('best'),fixed=mean('ls_oracle'),baseline=mean('exact'),
                            mc=mean('mse'),s_mc=sd('se'),paired=mean('adjusted'),s_paired=sd('dse'),
                            extra=mean('delta_noextra'),s_extra=sd('se_noextra'),
                            oracle_difference=mean('delta_oracle'),s_oracle_difference=sd('se_oracle'),
                            bias=mean('bias'),s_bias=sd('bse'),maxerr=math.sqrt(max(vals('maximum'))),
                            paid=math.sqrt(np.mean(vals('paid_error')**2)))
                    for k,se in [('paired','s_paired'),('mc','s_mc')]:
                        row[k+'_ratio']=row[k]/row['best']if row['best']else ''
                        row[k+'_se']=row[se]/row['best']if row['best']else ''
                    if what=='wls' and arm==2:
                        print(metric,'R2',row['r2'],'best',row['best'],'MC',row['mc_ratio'],row['mc_se'],
                              'cv',row['paired_ratio'],row['paired_se'],'extra',row['extra'],row['s_extra'])
                    rows.append(row)
    io.write('assist/summary.csv',rows)
    # Ratios of the larger of two equal-weight pooled MSEs. Endpoint sides are
    # correlated. Carry each marginal reported SE through the max, conservatively.
    agg=[]
    for key,ab in io.group(rows,['task','method','calibration']).items():
        assert len(ab)==2
        def mx(k):return max(v[k]for v in ab)
        s=dict(zip(['task','method','calibration'],key))
        s.update({i:mx(i)for i in ('baseline','ref','best','fixed','mc','paired','paid','s_mc','s_paired')})
        for k in ('mc','paired'):
            s[k+'_ratio']=mx(k)/s['best']if s['best']else ''
            for sign,k2 in [(-1,'low'),(1,'high')]:
                s[k+'_'+k2]=max(v[k]+sign*2.25*v['s_'+k]for v in ab)/s['best']if s['best']else ''
        agg.append(s)
        if key==('prefix-3','stopped','wls'):print('primary',s)
    io.write('assist/pooled.csv',agg)

if __name__=='__main__':main()
