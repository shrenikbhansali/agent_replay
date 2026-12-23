"""Compute paired simple buyers for the new shopping development subset, without model outputs."""
import os,sys,sqlite3
from pathlib import Path
from bxproof import freeze,sha,ROOT,load
import shopnext1191 as s
def pins():
    return {**s.w.proofs(),**{str(f.relative_to(ROOT)):sha(f)for f in
                             [Path(__file__),Path(s.__file__),s.o.PLAN]}}
def outcomes():
    goals=s.target()
    cards={}
    with s.w.shop()as env:
        for choice in ('LL','XL'):
            results=[]
            for i in range(0,len(goals),48):
                subset=dict(list(goals.items())[i:i+48])
                results.extend(s.w.run_batch(env,subset,choice))
            rows=[[z['exact'],z['reward'],len(z['actions']),int(z['reason']=='submitted')]for z in results]
            assert len(rows)==len(goals)
            cards[choice]=dict(outcomes=rows,checksum=s.hx(results),starts=s.hx([g['first']for g in results]))
            print(choice,len(rows),sum(v[0]for v in rows),sum(v[1]for v in rows)/len(rows),
                         sum(v[2]for v in rows),sum(v[3]for v in rows),flush=True)
    assert cards['LL']['starts']==cards['XL']['starts']
    assert env.summary['actions']==sum(row[2]for g in cards.values()for row in g['outcomes'])
    assert env.summary.get('settled',0)==sum(row[3]for g in cards.values()for row in g['outcomes'])
    return dict(sources=pins(),goals=s.hx(list(goals)),controls=cards,summary=env.summary)
def run(name,check=False):
    job=os.environ['SLURM_JOB_ID']
    results=outcomes()
    if check:
        orig=load(s.OUT/(name+'.json'))
        other=orig.pop('job')
        assert other!=job and orig==results
        results.update(original=other)
        name+='_verified'
    freeze(s.OUT/(name+'.json'),dict(job=job,**results))
if __name__=='__main__':
    assert sys.argv[1]in ('run','check')
    run(sys.argv[2],sys.argv[1]=='check')
