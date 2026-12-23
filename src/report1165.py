"""Agreement with three public location rules on identical initial observations."""
import sqlite3, json, sys, re, collections
from pathlib import Path
from trace499 import sha,hx,ROOT,put
import start1165 as start
import report1160 as rr

def report(job,tag):
    path=start.OUT/job/'checked.json'
    reference=json.loads(path.read_text())
    assert reference['job']==job and sha(Path(start.__file__))==reference['code']
    assert reference['memory']==sha(start.s.a.BANK)
    assert reference['helper']==sha(Path(start.s.__file__)) and reference['collector']==sha(Path(start.s.a.__file__))
    assert reference['plan']==sha(ROOT/'notes/1165_pre.md')
    starts=reference['starts']
    data=ROOT/'results/program/1160'/(tag+'.json')
    proof=json.loads(data.read_text())
    clean=rr.cleankeys()
    def which(z,field):return z['starts']['memory'][field]!=z['starts']['human'][field]
    result={}
    for j,x in proof['runs'].items():
        base=next(f for f in (rr.s.OUT/j,rr.g.OUT/j,ROOT/'results/program/1161'/x['support']/j) if (f/'checked.json').is_file())
        assert sha(base/'checked.json')==x['check']
        check=json.loads((base/'checked.json').read_text())
        assert sha(base/'trace.jsonl')==check['digests']['trace.jsonl']
        rows=rr.cp.read(base/'trace.jsonl')
        counts=collections.defaultdict(collections.Counter)
        for init,r in zip(starts,rows,strict=True):
            first=r['steps'][0];cmd=first['cmd']
            assert (init['before'],init['key'])==(first['before'],r['key'])
            travel=re.fullmatch(r'go to (\w+) \d+',cmd)
            for name,include in [('all',True),('distinct',which(init,0)),('type_differs',which(init,1)),('clean',r['key']in clean)]:
                if not include:continue
                stats=counts[name]
                stats['n']+=1;stats['win']+=int(r['win']);stats['off_menu']+=int(not first['legal'])
                for rule,(pick,loc) in init['starts'].items():
                    stats[rule]+=int(pick==hx(cmd))
                    stats[rule+'_type']+=int(bool(travel) and loc==hx(travel[1]))
        assert counts['all']['n']==120 and counts['clean']['n']==105
        assert counts['all']['win']==x['metrics']['wins']['50']
        result[j]=dict(arm=x['arm'],model=x['m'],mode=x['mode'],seed=x['seed'],support=x['support'],panels=counts)
    out=dict(code=sha(Path(__file__)),reference=sha(path),snapshot=sha(data),runs=result)
    for j,z in result.items():
        if z['model']=='o37' and z['seed']=='115401' and z['mode']=='free':
            t=z['panels']['all'];u=z['panels']['type_differs']
            print(j,z['arm'],z['support'],t['win'],t['memory'],t['memory_type'],t['hash'],t['human'],u['memory_type'],u['human_type'],u['n'])
    put(start.OUT/('agreement_'+tag+'.json'),out)
if __name__=='__main__':
    job,tag=sys.argv[1:]
    assert job.isdigit() and tag.isalnum()
    report(job,tag)
