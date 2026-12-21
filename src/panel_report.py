"""Panel design comparison for studies 69 and 74. No raw model inputs."""
import sys,math
from pathlib import Path
import numpy as np
import stats_io as io
import cohort
import migration as mig
import panel_risk as risk


def verified(name):
    if name=='migration':
        root=mig.BASE;rec=io.load(root/'valid.json')
        path=io.RES/'migration/cases.csv'
        assert rec['cases']==io.digest(path) and rec['commit']==io.digest(root/'commit.json')
        meta=io.load(root/'commit.json')
        assert meta['estimates']==io.digest(root/'estimates.csv')
        cases=io.csv_rows(path);assert len(cases)==len(mig.TASKS)
        return path.parent.name,'mig',cases
    size=int(name)
    root=cohort.path(size)
    rec=io.load(root/'valid.json')
    path=io.RES/'cohort'/f'cases_{size}.csv'
    assert rec['cases']==io.digest(path) and rec['commit']==io.digest(root/'commit.json')
    meta=io.load(root/'commit.json')
    assert meta['estimates']==io.digest(root/'estimates.csv')
    cases=io.csv_rows(path);assert len(cases)==cohort.PANELS
    return path.parent.name,str(size),cases


def aggregate(rows,panel_average):
    values=[]
    for key,block in io.group(rows,['charge','strict','method']).items():
        count=len(block)
        # Study 69 targets an average, 74 separately audits four datasets.
        div=count**(2 if panel_average else 1)
        result=dict(zip(['charge','strict','method'],key))
        result.update(tables=count)
        for tag in (*risk.TAGS,'cov'):
            if tag in block[0]:
                val=sum(float(x[tag]) for x in block)/div
                result[tag]=val
                if tag!='cov':
                    result['pp_'+tag]=100*math.sqrt(max(0,val))
                    result['nV_'+tag]=sum(int(x['n'])*float(x[tag]) for x in block)/count
        result['max_T']=max(result['pp_T1'],result['pp_T2'])
        result['max_scaled_T']=math.sqrt(max(result['nV_T1'],result['nV_T2']))
        if 'U1' in result:
            result['max_U']=max(result['pp_U1'],result['pp_U2'])
            result['max_all']=max(result['max_U'],result['max_T'])
        values.append(result)
    for _,block in io.group(values,['charge','strict']).items():
        for method in ['uniform','batch','quota','reserve','oracle_nested','oracle_screen']:
            controls=[q for q in block if q['method']==method]
            assert len(controls)==1
            for r in block:
                r['ratio_'+method]=r['max_T']/controls[0]['max_T'] if controls[0]['max_T'] else None
    return values


def intervals(cases,migration):
    table=[]
    for j,r in enumerate(cases):
        values=risk.interval(r,migration=migration,units=4 if migration else 14)
        table.extend([dict(panel=j,**v) for v in values])
    return table


def physical(cases,interval,migration):
    metrics=[]
    for (tag,i),block in io.group(interval,['type','predecessor']).items():
        if migration:
            for r in block:
                metrics.append(dict(**r,lo_rate=r['low']/r['n'],hi_rate=r['high']/r['n']))
        else:
            n=sum(r['n'] for r in block)
            est=np.mean([r['est'] for r in block])
            truth=sum(r['T'] for r in block)/n
            r=dict(type=tag,predecessor=i,n=n,est=est,true=truth,error=est-truth,
                 low=sum(r['low'] for r in block),high=sum(r['high'] for r in block),
                 marginal_panels=sum(r['covered'] for r in block),m_panels=sum(r['covered_m'] for r in block))
            r.update(lo_rate=r['low']/n,hi_rate=r['high']/n,covered=int(r['low']/n<=truth<=r['high']/n))
            metrics.append(r)
    return metrics


def main(name):
    folder,tag,rows=verified(name)
    migration=name=='migration'
    allrows=[];proxy=None
    if str(name)=='7':
        x,=[r for r in io.csv_rows(io.RES/'sentiment/cases.csv') if r['family']=='olmo7' and r['dataset']=='amazon']
        proxy=float(x['Y'])
        assert abs(proxy-.03754)<1e-10
    groups=[([1,1,1],False)]
    if migration:groups+=[(mig.PRICE,False),(mig.PRICE,True)]
    for prices,strict in groups:
        for j,r in enumerate(rows):
            data=risk.controls(r,prices,proxy=proxy,strict=strict,migration=migration)
            for v in data:
                allrows.append(dict(panel=j,dataset=r.get('dataset','amazon'),n=int(r['n']),
                        m=int(r['m']),charge=sum(prices)-1,strict=int(strict),**v))
    output=aggregate(allrows,not migration)
    ci=intervals(rows,migration)
    observed=physical(rows,ci,migration)
    for filename,values in [('risk',allrows),('summary',output),('intervals',ci),('realized',observed)]:
        io.write(f'{folder}/{filename}_{tag}.csv',values)
    print('fixed-table averages',name,'actual')
    for r in observed:
        if r['type']=='study':
            print(r['predecessor'],r['est'],r['true'],r['error'],r['lo_rate'],r['hi_rate'],r['covered'])
    print('worst pooled marginal pp',[(a['method'],round(a['max_T'],6)) for a in output
            if a['strict']==0 and a['charge']==(20 if migration else 2)])
    if not migration:
        n=sum(int(r['n']) for r in rows)
        err=sum(int(r['m']) for r in rows)/n;admit=sum(int(r['k']) for r in rows)/n
        paid=sum(int(r['calls']) for r in rows)
        methods={a['method']:a for a in output}
        print('submitted share',paid/n,'Y error',err,'admitted fraction',admit)
        print('quota vs uniform & batch',*[methods['quota']['ratio_'+k] for k in ['uniform','batch']])
    else:
        for j,row in enumerate(rows):
            values={r['method']:max(r['T1'],r['T2']) for r in allrows if r['strict']==0 and r['charge']==20 and r['panel']==j}
            print(row['dataset'],'Y error',int(row['m'])/int(row['n']),'reserve/quota',math.sqrt(values['reserve']/values['quota']))


if __name__=='__main__':main(sys.argv[1])
