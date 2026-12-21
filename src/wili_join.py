"""Assemble preregistered outcomes and diagnostics. See notes 82,83."""
from wili import *
import math
import stats_io as io
from wili_report import observed


def read(path):
    return io.csv_rows(io.RES/'wili'/(path+'.csv'))


def merge():
    cases,bits,prices=observed()
    records=[v for i in range(4) for v in read('moments_'+str(i))]
    for name in ['proxy','oracle']:
        for v in read(name):
            row={k:v[k] for k in ['dataset','task','tariff','w1','w2','W','cost']}
            for i in range(1,3):
                loss=float(v['T'+str(i)])
                records.append(dict(**row,method=v.get('method','oracle_mask'),mse=loss,se=0.,pp=100*math.sqrt(loss),side=str(i)))
    io.write('wili/risk.csv',records)
    risk=[];marginal=[];summary=[]
    for (level,),rows in io.group(records,['tariff']).items():
        for (panel,method),items in io.group(rows,['task','method']).items():
            assert len(items)==2
            v=max(items,key=lambda r:float(r['mse']))
            risk.append(dict(**{k:v[k] for k in ['task','dataset','tariff','W','method','side','mse','pp','se']}))
        for (method,side),items in io.group(rows,['method','side']).items():
            assert len(items)==4 and len(set(r['task'] for r in items))==4
            mse=sum(float(r['mse']) for r in items)/4
            se=math.sqrt(sum(float(r['se'])**2 for r in items))/4
            marginal.append(dict(tariff=level,W=items[0]['W'],method=method,side=side,mse=mse,se=se,
                    pp=100*math.sqrt(mse),mcse_pp=50*se/math.sqrt(mse) if mse else 0.))
        maximum={}
        for r in [item for item in marginal if item['tariff']==level]:
            tag=r['method']
            if tag not in maximum or maximum[tag]['mse']<r['mse']:maximum[tag]=r
        for v in maximum.values():
            out=v.copy()
            for tag in ['uniform','quota','reserve','oracle_screen','oracle_mask','neyman','four']:
                out['to_'+tag]=v['pp']/maximum[tag]['pp']
            summary.append(out)
        print(level,[(tag,round(maximum[tag]['pp'],5)) for tag in ('uniform','quota','reserve','two_centered','three_centered',
                     'four','fixed_fit','rolling_fit','oracle_mask','oracle_screen','strat_quota','neyman')])
    io.write('wili/risk_max.csv',risk)
    io.write('wili/marginal.csv',marginal)
    io.write('wili/summary.csv',summary)
    validation=[]
    for v in read('literal'):
        r,=[item for item in records if all(item[k]==v[k] for k in ['task','side','tariff']) and item['method']=='four']
        delta=float(v['mse'])-float(r['mse'])
        z=delta/max(math.hypot(float(v['se']),float(r['se'])),1.e-20)
        biasz=float(v['bias'])/max(float(v['bias_se']),1.e-20)
        validation.append(dict(**v,sim_z=z,bias_z=biasz,conditional_mse=r['mse'],conditional_se=r['se']))
    io.write('wili/replay.csv',validation)
    print('diagnostics',max(abs(v['sim_z']) for v in validation),max(abs(v['bias_z']) for v in validation))
    measured={v['method']:v for v in summary if v['tariff']=='measured'}
    ratios=[]
    for (t,),rows in io.group([v for v in risk if v['tariff']=='measured'],['task']).items():
        q={v['method']:float(v['pp']) for v in rows}
        ratios.append(q['four']/q['quota'])
        print(t,rows[0]['dataset'],'four/quota',ratios[-1])
    eng,=[r for r in read('accuracy') if r['task']=='0' and r['model']=='Y']
    x=float(eng['error'])
    diff=int(cases[-1]['m'])/N-x
    pred=[('primary_uniform',measured['four']['to_uniform'],'<',.90),('english',x,'<',.05),
          ('english_misses',float(eng['miss_rate']),'<',.5),('contrast',diff,'>=',.2),
          ('beats_quota',min(ratios),'<=',.95),('loses_quota',max(ratios),'>',1.)]
    out=[]
    import operator
    for name,z,op,v in pred:
        ok={'<':operator.lt,'>':operator.gt,'<=':operator.le,'>=':operator.ge}[op](z,v)
        out.append(dict(name=name,observed=z,op=op,threshold=v,pass_test=int(ok)))
        print('forecast',name,z,op,v,ok)
    io.write('wili/forecast.csv',out)
    comp=[]
    for k,g in [('paid',[1,2,3,4]),('validation',[5]),('all',[1,2,3,4,5])]:
        q=[r for r in read('compute') if int(r['wave']) in g]
        rec=dict(stage=k,workers=len(q),price=sum(int(r['price'])*int(r['n']) for r in q))
        for label in ['n','slots','tokens','padded','ties','load','seconds','control_n','control_slots','control_seconds','changes','wall']:
            rec[label]=sum(float(r[label]) for r in q)
        rec['maxdiff']=max(float(r['maxdiff']) for r in q)
        rec['critical_seconds']=sum(max([float(r['wall']) for r in q if int(r['wave'])==i] or [0]) for i in g)
        print(k,rec)
        comp.append(rec)
    io.write('wili/compute_total.csv',comp)
    assert comp[0]['price']==sum(int(r['cost']) for r in cases)
    assert comp[2]['price']==TOTAL*sum(prices[0][1])


if __name__=='__main__':merge()
