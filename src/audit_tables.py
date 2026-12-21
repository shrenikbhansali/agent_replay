"""Small tables in the paper. Generate TeX rows exclusively from checked data."""
from pathlib import Path
from collections import defaultdict
import csv,sys
import numpy as np
import math
ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results'
DIR=ROOT/'paper/audit/generated'
DIR.mkdir(exist_ok=True,parents=True)

def read(path):
    with (RES/(path+'.csv')).open() as f:return list(csv.DictReader(f))

def row(*items):
    return ' & '.join(str(v) for v in items)+r'\\'

def write(name,rows):
    for v in rows:assert isinstance(v,str)
    (DIR/(name+'.tex')).write_text('% Written by src/audit_tables.py\n'+'\n'.join(rows)+'\n')

def fix(y,dec=3):
    return f'{float(y):.{dec}f}'

def print_mini(x):
    return fix(x,4).removeprefix('0')

def signed(x):
    if abs(x)<.05:return '0.0'
    return '$'+f'{x:+.1f}'+'$'

def groups():
    rs=read('audit/by_group')
    matrix={(r['group'],r['method']):r for r in rs}
    gr=['xnli_nli','xnli_language','reviews','topic','massive_scenario','massive_language']
    names=['XNLI, inference','XNLI, language','Reviews','Topic','MASSIVE, scenario','MASSIVE, language']
    short=['XNLI NLI','XNLI ID','Reviews','Topic','Scenario','Lang. ID']
    extras={r['group']:r for r in read('threeway/dense_summary')}
    alg=['uniform','groups','mixed','stopped','quota']
    methods={'uniform':'Uniform','groups':'Equal groups','mixed':'Mixed','mixed_base':'Mixed, no imputation','stopped':'Effective pilot','quota':'Quota','previous':'Fixed pilot'}
    main=[];expanded=[]
    for name,g,label in zip(names,gr,short):
        if g==gr[2]:main.append(r'\midrule')
        r=matrix[g,'quota']
        assert int(r['tables'])>0
        main.append(row(label,r['tables'],*(print_mini(matrix[g,m]['worst']) for m in alg[:3]),print_mini(extras[g]['max_pp']),*(print_mini(matrix[g,m]['worst']) for m in alg[3:])))
        if expanded:expanded.append(r'\midrule')
        for m in ['uniform','groups','mixed','mixed_base','previous','stopped','quota']:
            t=matrix[g,m]
            expanded.append(row(name if m=='uniform' else '',methods[m],*(fix(t[col],5) for col in ('side1','side2')),
                fix(t['ratio']),fix(t['contrast'],5),fix(float(t['contrast'])/float(r['contrast'])),
                fix(t['calls'],0),fix(t['profiles'],0)))
    write('primary',main)
    write('expanded',expanded)

def title(s):
    return ('ID' if s%2==0 else 'NLI')+' '+str([1,7,13][s//2])+'B'

def acquisitions():
    xx=read('xnli/cases');aa=read('audit/xnli_realized')
    stats=[];cost=[];table=[]
    arms=['mixed','stopped','quota','groups']
    unit=['Mixed','Pilot','Quota','Groups']
    for i,v in enumerate(xx):
        assert i==int(v['sid'])
        table.append(row(title(i),*(v[k] for k in ('m','m1','m2','T1','U1','T2','U2')),int(v['T1'])-int(v['T2'])))
        if i:stats.append(r'\midrule')
        for m,label in zip(arms,unit):
            sub=[r for r in aa if int(r['sid'])==i and r['method']==m]
            a,b,c=sorted(sub,key=lambda r: ['t1','t2','t1-t2'].index(r['query']))
            assert abs(float(c['error'])-float(a['error'])+float(b['error']))<1.e-6
            stats.append(row(title(i) if m=='mixed' else '',label,a['cost'],a['waves'],a['profiles'],
                        fix(a['wall'],1),signed(float(a['error'])),signed(float(b['error'])),signed(float(c['error'])),
                        fix(a['ratio']),fix(b['ratio']),fix(c['ratio'])))
            if m=='stopped':
                for j,t in enumerate([a,b]):
                    cost.append(row(title(i) if j==0 else '',j+1,t['truth'],fix(t['value'],1),
                            f"$[{t['low']},{t['high']}]$", f"$[{t['lo']},{t['hi']}]$"))
    write('tables',table);write('acquisitions',stats);write('intervals',cost)

if __name__=='__main__':
    groups()
    acquisitions()

