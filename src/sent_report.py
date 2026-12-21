"""Aggregate the paired, no-cache estimators under notes 64--66,71--72.

MSE is in squared proportions, displayed RMS errors in percentage points.
A shared budget means that both estimates must be made on the same run.
Never add accuracies across domains as if they were independent replications.
"""
import math
import numpy as np
from pathlib import Path
import sent_risk as sr
import stats_io as io
import sent
import quota
import dense
import reserve
import itertools
import sys

HERE=io.RES/'sentiment'
KEY=['study','family','dataset','swap','percent']
PRIMARY=('pair','difference','adaptive','plug','pathak','kremers','oracle_screen','oracle_static','reserve')
CAPS=(.05,.1,.25,.5)


def read(name):
    names=[HERE/f'quota_{name}.csv']+sorted(HERE.glob(f'replay_{name}_*.csv'))
    assert len(names)==dict(new=4,transfer=5,increment=5,wmt25=1)[name]
    data=[]
    for file in names:
        for r in io.csv_rows(file):
            row={k:r[k] for k in KEY}
            row.update({k:int(r[k]) for k in ['n','t','m','old','B','swap','percent']})
            row.update(method=r['method'],mse=float(r['mse']),se=float(r.get('mse_se',0)),
                       calls=float(r['calls']) if 'calls' in r else '',source=str(file.relative_to(io.ROOT)))
            if r.get('reps'):row['samples']=int(r['reps'])
            data.append(row)
    return data


def add_controls(rows):
    derived=[]
    for _,group in io.group(rows,KEY).items():
        common={k:v for k,v in group[0].items() if k in KEY+['n','t','m','old','B']}
        n=common['n'];t=common['t'];m=common['m'];old=common['old'];b=common['B']
        names={x['method'] for x in group}
        assert len(names)==len(group)
        def add(name,mse,calls='',**kwargs):
            assert name not in names
            names.add(name)
            derived.append(dict(**common,method=name,mse=float(mse),se=0.,calls=calls,source='src/sent_report.py',**kwargs))
        if 'pair' not in names:
            num=(n+b)//2
            add('pair',sr.srs(n,t,num)/n**2,2*num)
        if 'oracle_static' not in names:
            val,p,x,y,cx,cy=sr.best_static(n,t,m,old,b)
            add('oracle_static',val/n**2,2*p+x+y)
        if 'oracle_screen' not in names:
            y,x,w=dense.best_screen(n,m,[t],n+b)
            add('oracle_screen',w[0],screen=y,capacity=x)
        if b:continue
        for e in (*CAPS,'truth'):
            for flag in (True,False):
                tag=('adaptive' if flag else 'batch')+'_'+(str(e) if e!='truth' else 'oracle_m')
                a=e if e!='truth' else np.clip(m/n,1/n,.5)
                y,x,u=dense.sizes(n,n,1,a,flag)
                v=dense.screen(n,t,m,y,x) if flag else sr.nested(n,t,m,y,x,u)/n**2
                add(tag,v,screen=y,capacity=x)
        if 'difference' not in names:
            a=(3-math.sqrt(3))/2
            y=int(a*n);x=int((1-a)*n)
            add('difference',sr.nested(n,t,m,y,x,.75)/n**2,x+y)
        r=reserve.moments(n,m,[[t]])
        add('reserve',r['mse'][0,0],r['calls'],screen=r['screened'],capacity=r['checked'])
    return rows+derived


def pool(rows):
    """Mean over tables is outside the design expectation, before square root."""
    records=[]
    for level in ['all','family']:
        keys=['study','swap','percent','method']
        if level=='family':keys.insert(1,'family')
        for key,block in io.group(rows,keys).items():
            q=len(block)
            d=dict(zip(keys,key))
            d['family']=d.get('family','all')
            mse=sum(v['mse'] for v in block)/q
            se=np.linalg.norm([v['se'] for v in block])/q
            rmse=math.sqrt(mse)
            records.append(dict(**d,tables=q,mse=mse,mse_se=se,pp=100*rmse,mcse_pp=(50*se/rmse if rmse else 0.)))
    for key,block in io.group(records,['study','family','percent','swap']).items():
        ref={v['method']:v['pp'] for v in block}
        assert len(ref)==len(block)
        for v in block:
            v['ratio_pair']=v['pp']/ref['pair'] if ref['pair'] else ''
            v['ratio_oracle_static']=v['pp']/ref['oracle_static'] if ref['oracle_static'] else ''
            if 'difference' in ref:v['ratio_difference']=v['pp']/ref['difference'] if ref['difference'] else ''
    return records


def joint():
    out=[]
    for r in sr.cases('new'):
        n,t,u,d=[int(r[k]) for k in ['n','n01','n10','n11']]
        for pc in sr.GRID:
            M=n+n*pc//100
            pair=M//2
            # Independent quota permutations per direction. Duplicate calls charged.
            for method in ['pair','separate']:
                if method=='pair':
                    v,w=[sr.srs(n,q,pair)/n**2 for q in [t,u]]
                else:
                    v=quota.law(n,t+d,t,pair)['mse']
                    w=quota.law(n,u+d,u,M-pair)['mse']
                out.append(dict(family=r['family'],dataset=r['dataset'],percent=pc,method=method,
                                n=n,m=t+d,old=u+d,t=t,u=u,mse_t=v,mse_u=w,worst=max(v,w)))
    return out


def compare(detailed):
    empirical=[r for i in range(3) for r in io.csv_rows(HERE/f'literal_{i}.csv')]
    first={(r['family'],r['dataset'],r['percent'],r['method']):r for r in detailed
           if r['study']=='new' and r['swap']==0}
    out=[]
    for r in empirical:
        tag={'dense':'adaptive_0.1','dense_static':'batch_0.1'}.get(r['method'],r['method'])
        a=first[(r['family'],r['dataset'],int(r['percent']),tag)]
        if r['theory']:assert abs(float(r['theory'])-a['mse'])<1e-14
        scale=math.hypot(float(r['mse_se']),a['se'])
        gap=float(r['mse'])-a['mse']
        if scale==0.:assert abs(gap)<1e-26
        z=gap/scale if scale else ''
        out.append(dict(**r,compared=a['mse'],compared_se=a['se'],residual_z=z))
    assert len(out)==9*7+6*5
    print('literal comparisons',len(out),'max abs standardized deviation',max(abs(r['residual_z']) for r in out if r['residual_z']!=''))
    return out


def summarize_intervals():
    rows=[r for i in range(3) for r in io.csv_rows(HERE/f'bounds_{i}.csv')]
    out=[]
    for key,g in io.group(rows,['family','dataset']).items():
        def avg(name):return np.mean([float(r[name]) for r in g])
        assert len(g)==64
        out.append(dict(family=key[0],dataset=key[1],samples=len(g),joint_coverage=avg('covers'),width_pp=100*avg('width'),
                pair_coverage=avg('pair_covers'),pair_width_pp=100*avg('pair_width')))
    return out


def main():
    rows=[]
    for name in ('new','transfer','increment','wmt25'):
        rows.extend(add_controls(read(name)))
    pooldata=pool(rows)
    io.write('sentiment/integrated.csv',rows)
    io.write('sentiment/pooled.csv',pooldata)
    io.write('sentiment/joint.csv',joint())
    io.write('sentiment/literal.csv',compare(rows))
    io.write('sentiment/interv.csv',summarize_intervals())
    for name in ('new','transfer','increment','wmt25'):
        group=[r for r in pooldata if r['study']==name and r['family']=='all' and not r['percent'] and not r['swap']]
        print(name,[(r['method'],round(r['pp'],6)) for r in group if r['method'] in PRIMARY])
    grades=sr.cases('new')
    print('Y<.15',sum(float(x['Y'])<.15 for x in grades))
    print('physical rms pp',100*np.sqrt(np.mean([float(x['error'])**2 for x in grades])))
    A={(r['method'],r['family']):r for r in pooldata if r['study']=='new' and not r['percent'] and not r['swap']}
    for family in ['all','olmo1','olmo7','zephyr']:
        for a,b in [('adaptive','pair'),('adaptive','difference'),('pathak','adaptive'),('reserve','pathak')]:
            print(family,a,b,A[a,family]['pp']/A[b,family]['pp'])


if __name__=='__main__':main()
