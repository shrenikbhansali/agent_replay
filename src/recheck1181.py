"""AppWorld verification with one vocabulary-size query per tokenizer. Preserve original generation and job IDs."""
import os,sys,sqlite3,subprocess
from pathlib import Path
import agent1181 as a
import report1181 as aggregate
from replay939 import CachedSize
from bxproof import ROOT,load,tasks,sha,freeze
def pins():
    return {p.name:sha(p)for p in (Path(__file__),Path(a.__file__),Path(aggregate.__file__),ROOT/'src/replay939.py')}
def status(old):
    assert old.isdigit()
    fields=subprocess.check_output(['sacct','-nXP','-j',old,'-o','JobID,State,ExitCode']).decode().splitlines()
    rows=[x.split('|')for x in fields if x.startswith(old+'|')]
    assert len(rows)==1 and rows[0][1]in ('TIMEOUT','FAILED','OUT_OF_MEMORY','NODE_FAIL'),rows
    return rows[0]
def run(op,job,tag):
    assert op in ('verify','repeat')
    candidates=[r for r in tasks([tag],'agent1181')if r['job']==job]
    assert len(candidates)==1
    task=candidates[0];node=a.t.OUT/job
    attempt=os.environ['SLURM_JOB_ID']
    assert attempt not in (job,task['verifier'])
    retry=op=='verify'
    if retry:
        fail=status(task['verifier'])
        assert not any((node/f).exists()for f in ('checked.json','check.json','scores.json'))
    else:
        fail=None
        assert (node/'checked.json').is_file()and not (node/'replay.json').exists()
    lock=pins()
    factory=a.l.c.get_tokenizer
    def cached(m):
        tok=factory(m);proxy=CachedSize(tok)
        assert len(proxy)==len(tok)and proxy.eos_token_id==tok.eos_token_id
        return proxy
    a.l.c.get_tokenizer=cached
    a.main(task['args'],job,'check'if retry else'replay')
    assert lock==pins()
    receipt=load(node/('check.json'if retry else'replay.json'))
    assert receipt['verifier']==attempt
    freeze(node/(op+'_cache.json'),dict(original=task,verifier=attempt,op=op,sources=lock,
        state=fail,receipt=receipt,checked=sha(node/'checked.json')))
def report(name,tags):
    log={};before=aggregate.tasks
    def with_retries(groups,worker):
        for task in tasks(groups,worker):
            node=a.t.OUT/task['job']
            if (node/'verify_cache.json').is_file():
                x=load(node/'verify_cache.json')
                assert x['sources']==pins()and x['original']==task and x['op']=='verify'
                assert x['state'][0]==task['verifier']and x['state'][1] in ('TIMEOUT','FAILED','OUT_OF_MEMORY','NODE_FAIL')
                assert x['receipt']==load(node/'check.json')and x['checked']==sha(node/'checked.json')
                log[task['job']]=x
                task=dict(task,original=task['verifier'],verifier=x['verifier'])
            yield task
    aggregate.tasks=with_retries
    try:data=aggregate.analyze(tags,repeat=name.endswith('_twice'))
    finally:aggregate.tasks=before
    data.update(retries=log,cache=pins())
    freeze(a.t.OUT/(name+'.json'),data)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='report':report(sys.argv[2],sys.argv[3:])
    else:run(*sys.argv[1:])
