"""Check conditional variance code against integer certificates, independent
earlier integration, and rational small-count examples. Summarize 119.
"""
from pathlib import Path
import math
import numpy as np
import stats_io as io
from news import TASKS,REPORT,N
OUT=io.RES/'assist'

def check():
    checks=[]
    panels=io.csv_rows(REPORT/'risks.csv')
    small=io.csv_rows(OUT/'small_nonhits.csv')
    for b in (48848,48849,48850,50000):
        g=np.genfromtxt(OUT/'integrals'/f'{b}_0_1200.csv',delimiter=',',names=True)
        assert np.array_equal(g['m'],np.arange(len(g)))
        assert np.max(abs(g['mass']-1))<1.e-9 and np.max(abs(g['bias']))<1.e-7
        assert g[0]['L']==g[0]['Q']==g[0]['H']==0
        assert (g['unextended']>=g['L']-1.e-9).all()
        row=dict(b=b,mass=np.max(abs(g['mass']-1)),bias=np.max(abs(g['bias'])))
        if b<50000:
            norms=[]
            for r in io.csv_rows(OUT/'inner119'/f'b{b}_1.csv')[:1200]:
                z,m,P,Q,o,c,D,R,d,L,t=map(int,r.values())
                assert z==b and 1<=m<=1200
                l=b-m
                lo=d/(2*D);hi=(Q+c)/(2*D)
                hp=(m*(P+c)-d)/(2*D*(m-1))if m>=2 else 0.
                hm=min((L+t)/(2*D),b**3/(l*(l-1)*(l-2*m)))
                qty=g[m]['Q']*b/(2*m**2);ht=g[m]['H']*b/(2*m*m);lt=g[m]['L']*b/(2*m*l)
                errs=lo-qty,qty-hi,ht-hp,lt-hm
                assert max(errs)<1.e-9,(z,m,errs)
                norms.append(errs)
            assert len(norms)==1200
            row.update(dict(zip(('below','above','hit','nonhit'),np.max(norms,axis=0))))
        else:
            errors=[];dif=[]
            for r in panels:
                if r['method']!='stopped':continue
                m=int(r['m']);t=int(r['value'])
                errors.append([abs(float(r[k])-g[m][k])for k in ['Q','H','verified']])
                if m:
                    x=t/m
                    second=(int(r['t1'])+int(r['t2'])-2*int(r['both']))/m if r['metric']=='diff' else x
                    dif.append(abs(x*x*g[m]['Q']+(second-x*x)*g[m]['H']-float(r['mse'])))
            for r in small:
                m=int(r['m'])
                if m<=1200:
                    dif.extend([abs(g[m]['L']-float(r['after'])),abs(g[m]['unextended']-float(r['before']))])
            row.update(dict(zip(('Q','H','verified'),np.max(errors,axis=0))))
            row.update(example=max(dif))
            assert max(row['Q'],row['H'],row['verified'],row['example'])<1.e-7,row
        print('check',row,flush=True)
        checks.append(row)
    io.write('assist/integral_check.csv',checks)

def group(tag,rows,all_methods):
    summary=[]
    methods=sorted(set(r['method']for r in rows))
    assert sorted(methods)==sorted(all_methods)
    for key,subset in io.group(rows,tag+['metric']).items():
        for method in methods:
            ss=[r for r in subset if r['method']==method]
            assert len(ss)==len(set(r['sid']for r in ss))>0
            avg=lambda name:float(np.mean([float(r[name])for r in ss]))
            mse=avg('mse')
            se=float(np.linalg.norm([float(r['se'])for r in ss])/len(ss))
            item=dict(zip(tag+['metric'],key))
            item.update(method=method,count=len(ss),mse=mse,se=se,root=math.sqrt(mse))
            for name in ['ref','best','pilot']:
                base=avg(name)
                item[name]=base
                item['r_'+name]=mse/base if base else ''
                item['s_'+name]=se/base if base else ''
            summary.append(item)
    return summary

def pooled(tag,summary):
    allrows=[]
    for key,p in io.group(summary,tag+['method']).items():
        assert set(r['metric']for r in p)=={'t1','t2'} and len(p)==2
        row=dict(zip(tag+['method'],key))
        mx=lambda a:max(float(r[a])for r in p)
        row.update(mse=mx('mse'),se=mx('se'),root=math.sqrt(mx('mse')))
        for name in ['ref','best','pilot']:
            base=mx(name)
            row[name]=base
            row['r_'+name]=row['mse']/base if base else ''
            for sign,label in [(-1,'low'),(1,'high')]:
                row[label+'_'+name]=max(r['mse']+sign*2.25*r['se']for r in p)/base if base else ''
        allrows.append(row)
        print(*key,*(f'{row[k]:.7g}' if row[k]!='' else 'na'for k in
        ('root','r_ref','r_best','low_best','high_best','r_pilot')))
    return allrows

def report():
    langs=[v for v in io.csv_rows(OUT/'law.csv')if v['method']=='stopped'and v['calibration']=='raw']
    prior=[v for v in io.csv_rows(REPORT/'risks.csv')if v['method']=='stopped'and v['metric']in ('t1','t2')]
    key=lambda v:(v['sid'],v['band'],v['metric'])
    ref={key(v):v for v in langs};old={key(v):v for v in prior}
    assert len(ref)==len(old)==48
    panel=[r for sid in range(6)for r in io.csv_rows(OUT/f'panel_{sid}.csv')]
    assert len(panel)==48*3
    for v in panel:
        a=ref[key(v)]
        assert v['value']==a['value'] and v['m']==a['m']
        v.update(best=a['best'],ref=a['ref'],pilot=old[key(v)]['mse'])
        for name in ('best','ref','pilot'):
            v['r_'+name]=float(v['mse'])/float(v[name]) if float(v[name]) else ''
        if v['method']=='fit':assert float(v['mse'])<=1.086*float(v['best'])+6*float(v['se'])+1e-12
    io.write('assist/fit_panel.csv',panel)
    summary=group(['task'],panel,['top','base','fit'])
    io.write('assist/fit_summary.csv',summary)
    io.write('assist/fit_pooled.csv',pooled(['task'],summary))
    for v in panel:
        if v['band']=='3'and v['metric']=='t1':
            print(v['sid'],v['method'],*[round(float(v[k]),10)for k in ('mse','se','best','ref')])
    print('prescribed',[(v['task'],v['train_hits'],v['prescribed'],v['in_top'])for v in panel if v['sid']=='2'and v['method']=='fit'and v['metric']=='t1'])
if __name__=='__main__':check();report()
