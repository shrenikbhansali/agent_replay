"""Publication tables for studies 69, 89, 97, 107. Distinguish physical and hypothetical."""
from fractions import Fraction as F
from collections import defaultdict
from pathlib import Path
import csv,sys
import numpy as np
import stats_io as io
import point_report
import xn
import xn_stage as stage

RES=io.RES
BASE=RES/'audit'
PAPER=io.ROOT/'paper/audit'
N=50000
def read(key):return io.csv_rows(RES/(key+'.csv'))
def save(key,rows):
    BASE.mkdir(parents=True,exist_ok=True)
    io.write('audit/'+key+'.csv',rows)

def prior():
    # Each table contributes a single physical audit to the following file.
    # Secondary timing remeasurements are accounted in their own report.
    rows=[];checks=[]
    v=point_report.data('prior')
    for source,(note,task,key,r) in enumerate(v):
        assert int(r['n'])==N
        identity=dict(study=note,dataset=task,unit=key,source=source)
        if note=='69':
            who='quota';cost=int(r['calls']);waves=int(r['waves'])
        else:
            who={'89':'original','97':'previous'}[note]
            cost=int(r['cost']);waves=int(r['rounds'])
        for i in (1,2):
            broken,correct=[int(r[k+str(i)]) for k in ('T','U')]
            m,mold=int(r['m']),int(r[f'm{i}'])
            paid=float(r[f't{i}'])*N
            gain=correct-broken
            assert gain==mold-m
            rows.append(dict(**identity,side=i,acquisition=who,waves=waves,cost=cost,m=m,old=mold,
                regressions=broken,fixes=correct,net=gain,estimate=paid,abs_pp=abs(broken-paid)/500))
            if note=='97' and i==2:
                # No relabelling of the stored "stable_break" flag. Add the
                # broader endpoint actually specified in note 97 as well.
                strict=int(abs(gain)<=250 and broken>=1000)
                qualified=int(gain>=-250 and broken>=1000)
                assert strict==int(r['stable_break'])
                nnew=4*2974
                olderr=int(r['new_m2']);newerr=int(r['new_m'])
                checks.append(dict(**identity,model=r['model'],seed=r['seed'],update=r['update'],
                     regressions=broken,fixes=correct,old_gain=gain,net_pp=gain/500,old_estimate=paid,
                     old_n=N,added_n=nnew,added_old_errors=olderr,added_new_errors=newerr,
                     added_gain=olderr-newerr,added_pp=100*(olderr-newerr)/nnew,
                     stable_break=strict,improved_or_flat_with_breaks=qualified))
    assert len(rows)==108 and len(checks)==24
    save('physical_prior',rows);save('massive_forks',checks)
    for task in ('language','scenario'):
        data=[r for r in checks if r['dataset']==task]
        print(task,'within ±0.5 and 2pp breaks',sum(r['stable_break'] for r in data),
              'gain or within ±0.5 and 2pp breaks',sum(r['improved_or_flat_with_breaks'] for r in data))
    for reg in ('69','89','97'):
        data=[r for r in rows if r['study']==reg]
        print(reg,'paid',sum(r['cost'] for r in data if r['side']==1),
             'mae pp',np.mean([r['abs_pp'] for r in data]),'max pp',max(r['abs_pp'] for r in data))
    cross=read('point/prior_law')
    source={(int(r['source']),int(r['side'])):r for r in rows}
    by=defaultdict(dict)
    for r in cross:
        idx=int(r['source']),int(r['side'])
        assert source[idx]['regressions']==int(r['t']) and source[idx]['m']==int(r['m'])
        by[idx][r['method']]=float(r['pp'])
    assert len(by)==108
    for alg,ref in [('stopped','previous'),('stopped','quota'),('mixed','quota')]:
        ratio=[(w[alg]/w[ref],k) for k,w in by.items() if w[ref]]
        degenerate=[k for k,w in by.items() if not w[ref] and w[alg]]
        print(alg,ref,'wins',sum(p<1 for p,k in ratio),'max',max(ratio),'zero loss conflicts',degenerate)
        print('hardest',source[max(ratio)[1]])
    summarize(['prior'])


def summarize(stages):
    data=[];results=[]
    for st in stages:
        for row in read('point/'+st+'_law'):
            ds=row['dataset']
            if row['study']=='107':ds='xnli_'+ds
            elif row['study']=='97':ds='massive_'+ds
            if ds in ('dbpedia','news'):ds='topic'
            if ds.startswith('amazon'):ds='reviews'
            row['group']=ds
            data.append(row)
    groups=io.group(data,['group','method'])
    for (group,alg),rs in sorted(groups.items()):
        def avg(col):return np.mean([float(r[col]) for r in rs])
        marginal=[100*np.sqrt(np.mean([float(r['mse']) for r in rs if r['side']==str(i)])) for i in (1,2)]
        results.append(dict(group=group,method=alg,tables=len(rs)//2,
                           side1=marginal[0],side2=marginal[1],worst=max(marginal),
                           contrast=100*np.sqrt(avg('diff_mse')),calls=avg('cost'),profiles=avg('verified'),
                           max_K=max(float(r['norm']) for r in rs)))
    for r in results:
        z=next(v for v in results if v['method']=='quota' and v['group']==r['group'])
        r.update(ratio=r['worst']/z['worst'],difference=r['worst']-z['worst'])
        if r['method'] in ('stopped','mixed','quota'):
            print(r['group'],r['method'],round(r['worst'],7),round(r['ratio'],5),round(r['difference'],6))
    save('by_group' if len(stages)>1 else 'by_group_prior',results)
    return results




def add(rows,k):
    return sum(int(v[k]) for v in rows)


def costs(pre=False):
    # Read committed receipts including any rejected one-row quota probes.
    a=xn.load(xn.COMMIT)
    assert a['files']==stage.files(a['files'])
    shared=stage.read('overlap')
    pay=stage.read('billing')
    allrows=pay if pre else stage.read('compute')
    checks=[]
    for phase in ('paid','validation'):
        by=[r for r in allrows if r['phase']==phase]
        if not by:continue
        sample=[phase]+[f'{phase}.{k}' for k in range(4)] if phase=='paid' else [phase]
        for label in sample:
            rs=[r for r in by if '.' not in label or r['part']==label.split('.')[1]]
            if not rs:continue
            events=io.group(rs,['run'])
            v=dict(stage=label,runs=len(events),wall=sum(float(r['wall']) for r in rs),
                   load=sum(float(r['loads']) for r in rs),inference=sum(float(r['seconds']) for r in rs))
            for k in 'n tokens slots padded ties control control_padded flips grades'.split():
                v[k]=add(rs,k)
            checks.append(v)
            print(label,len(events),'queries',v['n'],'tokens',v['tokens'],'slots',v['slots'],
                  'extra',v['control'],'grade flips',v['grades'],'ties',v['ties'])
    need=sum(x['n'] for x in a['validation'].values())
    nall=6*3*N
    repeated=add(pay,'n')+need-nall
    print('overlaps',len(shared),add(shared,'n'),'grade flips',add(shared,'grades'),
          'distinct paid',nall-need,'duplicate paid',repeated,'validation grades',need)
    assert not add(shared,'grades')
    assert len(shared)==6*6*3
    assert len(a['receipts'])==24
    assert len(stage.read('paid'))==6*4*424
    if not pre:assert need==add([r for r in allrows if r['phase']=='validation'],'n')
    save('cost_pre' if pre else 'cost_full',checks)
    physical=[]
    for (sid,part),rs in io.group(pay,['sid','part']).items():
        info=xn.identifier(int(sid));method=xn.ARMS[int(part)]
        cost=add(rs,'n')
        calls=[add([r for r in rs if r['slot']==str(i)],'n')for i in range(3)]
        assert calls[1]==calls[2] and cost<=N and sum(calls)==cost
        radices=[int(r['wave'])for r in rs]
        waves=max(radices)
        assert set(radices)==set(range(1,waves+1))
        physical.append(dict(**info,method=method,cost=cost,waves=waves,current=calls[0],profiles=calls[1],
                wall=sum(float(r['wall'])for r in rs),loads=sum(float(r['loads'])for r in rs),
                inference=sum(float(r['seconds'])for r in rs),slots=add(rs,'slots'),controls=add(rs,'control'),
                grade_flips=add(rs,'grades'),run=rs[0]['run']))
    for (name,),rs in io.group(physical,['method']).items():
        print(name,'waves',[r['waves'] for r in rs],'costs',[r['cost']for r in rs])
    save('physical_counts',physical)
    return {(r['sid'],r['method']):r for r in physical}


def fresh():
    state=xn.load(xn.FINISHED)
    assert state['commit']==xn.digest(xn.COMMIT) and state['changed']==0
    assert state['files']==stage.files(state['files'])
    inventory=costs()
    results=summarize(['prior','fresh'])
    pts=stage.read('answers');study=stage.read('cases')
    info={(int(r['sid']),r['method'],r['query']):r for r in pts}
    assert len(info)==6*4*424
    methods=['mixed','stopped','quota','groups','mixed_base','previous','uniform']
    keys=stage.names_of_counts()+['t1-t2','m']
    laws=read('point/fresh_law')
    look={(int(r['source']),r['method'],int(r['side'])):r for r in laws}
    assert len(look)==6*7*2
    get=lambda q:'primary' if q in ('t1','t2') else 'm' if q=='m' else 'contrast' if q=='t1-t2' else 'language' if q.endswith(('_t1','_t2')) else 'bins'
    signed=[];credit=[];detail=[];ids=[]
    for sid,qry in enumerate(study):
        assert sid==int(qry['sid'])
        m=int(qry['m'])
        s2=int(qry['n011'])+int(qry['n101'])
        for q in keys:
            true=int(info[sid,'stopped',q]['truth'])
            base=info[sid,'stopped',q]
            event=get(q)
            ids.append(dict(**xn.identifier(sid),query=q,target=true,category=event,
                 estimate=float(base['estimate']),lo=int(base['lo']),hi=int(base['hi']),
                 width=int(base['hi'])-int(base['lo']),covered=int(base['covered']),
                 marginal=base['marginal'],low=base['low'],high=base['high']))
            for meth in methods:
                r=look[sid,('mixed_base' if meth=='mixed' and event!='primary' else meth),1]
                def loss(record):
                    v=true/max(1,m)
                    pop=(s2 if event=='contrast' else true)/max(1,m)-v*v
                    assert pop>=-1.e-12
                    return float(record['Q'])*v*v+max(0,pop)*float(record['H'])+float(record['D2'])+2*v*float(record['cross'])
                num=loss(r)
                den=loss(look[sid,'quota',1])
                assert min(num,den)>=-1.e-10
                if event=='contrast':
                    assert np.isclose(num/N**2,float(r['diff_mse']),rtol=1.e-9,atol=1.e-15)
                if event=='primary':
                    match=look[sid,meth,int(q[-1])]
                    assert np.isclose(num/N**2,float(match['mse']),rtol=1.e-9,atol=1.e-15)
                physical=xn.ARMS[0] if meth=='mixed_base' else meth
                actual=physical in xn.ARMS
                if actual:
                    entry=info[sid,physical,q]
                    assert int(entry['truth'])==true
                    value=float(F(entry['base'] if meth=='mixed_base' else entry['point']))
                    err=value-true
                else:value=err=''
                row=dict(**xn.identifier(sid),method=meth,query=q,category=event,truth=true,
                         paid=int(meth in xn.ARMS),value=value,error=err,expected_mse=num,quota=den,
                         ratio=math_sqrt(num/den) if den>1.e-12 else '',abs_pp=abs(err)/500 if err!='' else '')
                if den<=1.e-12 and meth=='stopped':
                    assert abs(num)<1.e-8 and abs(err)<1.e-7
                detail.append(row)
                if actual and meth!='mixed_base' and event in ('primary','contrast'):
                    credit.append(dict(**row,**{k:v for k,v in inventory[sid,physical].items() if k not in row},
                       lo=entry['lo'],hi=entry['hi'],low=entry['low'],high=entry['high']))
                if event=='contrast':signed.append(row)
    assert len(ids)==6*424 and len(credit)==6*4*3
    save('xnli_targets',ids);save('xnli_realized',credit);save('xnli_risks',detail);save('xnli_signed',signed)
    intervals=[]
    for level in ('primary','language','bins','contrast','m','combined'):
        part=[r for r in ids if level=='combined' or r['category']==level]
        margins=[r for r in part if r['marginal']!='']
        vv=[r['width'] for r in part]
        zero=sum(r['target']==0 for r in part)
        row=dict(level=level,total=len(part),zeros=zero,covered=sum(r['covered'] for r in part),
                 median=float(np.median(vv)),maximum=max(vv),mean=float(np.mean(vv)),
                 marginal=len(margins),marginal_covered=add(margins,'marginal'))
        intervals.append(row);print('interval',row)
    save('xnli_coverage',intervals)
    summary=[]
    for (method,unit),part in sorted(io.group(detail,['method','category']).items()):
        rel=[r['ratio'] for r in part if r['ratio']!='']
        avg=lambda k:np.mean([r[k]for r in part])
        row=dict(method=method,level=unit,n=len(part),worst=max(rel) if rel else '',
               zero_ref=len(part)-len(rel),pp=math_sqrt(avg('expected_mse'))/500,
               ratio=math_sqrt(avg('expected_mse')/avg('quota')),
               realized_mae=avg('abs_pp') if part[0]['value']!='' else '',
               realized_rms=math_sqrt(np.mean([r['error']**2 for r in part]))/500 if part[0]['value']!='' else '')
        summary.append(row)
        if method in ('stopped','mixed') and unit in ('primary','bins','contrast'):print('menu',row)
    save('xnli_menu',summary)
    a={(r['group'],r['method']):r for r in results}
    effects=[]
    for event in ('nli','language'):
        q='xnli_'+event
        p=a[q,'mixed'];t=a[q,'stopped']
        effects.append(dict(task=event,rr3=p['ratio'],rr4=t['ratio'],extra3=p['difference'],
             extra4=t['difference'],within_2_5=int(t['ratio']<=1.025),at_least_25=int(p['ratio']>=1.25)))
    for p in effects:print('forecast',p)
    print('NLI absolute excess greater',effects[0]['extra3']>effects[1]['extra3'])
    save('xnli_forecasts',effects)


def math_sqrt(x):return float(np.sqrt(max(0,x)))



def replays():
    # All regularity checks operate on the laws and trajectories separately.
    measured=read('audit/xnli_risks')
    law={(int(r['sid']),r['method'],r['query']):r for r in measured}
    for label in ('replay','pooled','resources'):
        allrows=sum([read(f'xnli/{label}_{i}')for i in range(6)],[])
        save('xnli_'+label,allrows)
        print('permutations',label,len(allrows))
        if label=='replay':
            assert len(allrows)==len(law)
            for it in allrows:
                key=int(it['sid']),it['method'],it['query']
                row=law[key]
                assert row['truth']==it['truth']
                assert np.isclose(float(row['expected_mse']),float(it['law']),rtol=1.e-8,atol=1.e-7)
        if label=='resources':
            for it in allrows:
                assert float(it['cost_max'])<=N
                assert float(it['waves_max'])<=dict(mixed=3,stopped=4,groups=4,uniform=1,
                         previous=4,quota=N,mixed_base=3)[it['method']]
            q=[float(it['waves']) for it in allrows if it['method']=='quota']
            print('quota mean waves by table',np.round(q,3))
            continue
        def report(zset,name):
            values=[(abs(float(r['z'])),r)for r in zset if r['z']]
            high,r=max(values,key=lambda p:p[0])
            print('check',name,'n',len(values),'max',round(high,4),
                  r['sid'],r['method'],r['query' if label=='replay' else 'test'],
                  'above 4',sum(a>4 for a,b in values),'above 5',sum(a>5 for a,b in values))
        report(allrows,'all')
        if label=='replay':
            report([r for r in allrows if r['query'] in ('t1','t2')],'main')
            report([r for r in allrows if r['method']=='stopped' and r['query'] in ('t1','t2')],'main 4')
            report([r for r in allrows if r['query']=='t1-t2'],'difference')


if __name__=='__main__':
    {'prior':prior,'fresh':fresh,'replays':replays,'commit':lambda:costs(True)}[sys.argv[1]]()

