"""Solver-free audit of the alternate-generator table study."""
import json,sys,gzip,os
from fractions import Fraction as Q
from pathlib import Path
from math import comb,isclose
from rank2.generator_plan import sha,ROOT,TASKS
from rank2.reader import verify,decisions
from rank2.generator_lock import LOCK,TABLES

def check_table(r,base,tables,lock,expected):
    j=len(r['x'])
    t=len(r['x'][0]);assert t==32
    x=[[Q(int(a),int(r['den'])) for a in row] for row in r['x']]
    y=[[sum(w*comb(t-1-i,k) for i,w in enumerate(row))/comb(t,k+1) for k in range(t)] for row in x]
    assert len({u[0] for u in y})==1
    for row,q in zip(y,r['accuracy'],strict=True):
        assert [float(v) for v in row]==q
    names=r['models']
    assert names==tables['models'] and r['n']==tables['n']
    best=list(map(max,zip(*y)))
    results={}
    for kind,d in r['designs'].items():
        p=Path(str(base)+'_'+kind+'.json.gz')
        assert sha(p)==d['proof']
        item=json.loads(gzip.decompress(p.read_bytes()))
        cert=item['proof'];b=item['table']
        assert b['indices']==expected[kind] and Q(b['f1'])==y[0][0]
        assert b['display']==[[round(10000*u[k-1]) for k in b['indices']] for u in y]
        z=decisions(b,cert)
        if kind=='powers':assert z==lock and b==tables
        limits=verify(b,cert)
        for row,bands in zip(y,limits):
            assert all(l<=v<=h for v,(l,h) in zip(row[1:],bands,strict=True))
        def exact_loss(ids,d):
            losses=[best[i]-y[a][i] for i,a in enumerate(ids,1)]
            assert len(losses)==31 and list(map(float,losses))==d['gap']
            assert max(map(float,losses))==d['max'] and float(sum(losses)/31)==d['mean']
            assert losses.count(0)==d['hits']
        assert d['counts']==z['counts']
        assert d['picks']==[q['choice'] for q in z['chosen']]
        exact_loss(d['picks'],d['loss'])
        for m in ('linear','log'):exact_loss(z[m]['choices'],d[m]['loss'])
        exact_loss([z['two']]*31,d['two'])
        for k,h in enumerate(d['picks']):
            upper=max(limits[a][k][1] for a in range(j) if a!=h)
            gap=max(Q(0),upper-limits[h][k][0])
            assert float(gap)==d['bounds'][k] and gap>=Q(z['chosen'][k]['worst'])
        assert d['worst']==max(d['bounds'])
        assert d['counts']['1/1000']==sum(g<=.001 for g in d['bounds'])
        results[kind]=d['counts']['1/1000']
    assert len(r['interior']['leaders'])==len(lock['common'])
    for item in r['interior']['leaders']+r['interior']['pairs']:
        a=item['chosen'];b=item['other']
        gaps={i:(best if b is None else y[b])[i-1]-y[a][i-1] for i in range(3,32) if i not in tables['indices']}
        assert max(gaps.values())==gaps[item['worst_k']] and float(max(gaps.values()))==item['loss']
        assert item['miss']==(max(gaps.values())>=Q(1,100))
    return results

def check(job,curves,task):
    base=ROOT/'.bench/rank2'/job
    p=base/(task+'_certification.json')
    z=json.loads(p.read_text())
    qpath=ROOT/'.bench/rank2'/curves/(task+'_curves.json')
    c=json.loads(qpath.read_text())
    assert z['code']==sha(ROOT/'rank2/generator_test.py') and c['code']==sha(ROOT/'rank2/generator_curves.py')
    assert z['lock']==c['lock']==sha(LOCK) and z['tables']==sha(TABLES) and z['job']==job and c['job']==curves
    b=json.loads(TABLES.read_text())['panels']
    d=json.loads(LOCK.read_text())['decisions']
    audit={}
    for name,roles in z['panels'].items():
        assert set(roles)==set(b[name]['tables'])==set(c['roles'])
        report={}
        for role,r in roles.items():
            ref=c['roles'][role]
            if name!=task:ref=ref['source']
            assert ref['utility']==r['accuracy'] and ref['exact_num']==r['x']
            assert set(r['designs'])==set(z['grids'] if role in ['all','deployment'] else ['powers','exchange'])
            result=check_table(r,base/(name+'_'+role),b[name]['tables'][role],d[name][role],z['grids'])
            report[role]=result
            if role==('all' if task.startswith('h') else 'deployment'):
                print(task,name,role,result,'loss',r['designs']['powers']['loss']['max'],flush=True)
        audit[name]=report
    return dict(task=task,cert_sha=sha(p),curve_sha=sha(qpath),counts=audit)
if __name__=='__main__':
    jobs=sys.argv[1:]
    out={t:check(jobs[int(t.startswith('llama'))],jobs[2],t) for t in TASKS}
    record=dict(jobs=jobs,records=out,program=sha(Path(__file__)),job=os.environ['SLURM_JOB_ID'])
    (Path(os.environ['RANK_PRIVATE'])/'generator_audit.json').write_text(json.dumps(record,indent=2)+'\n')
