"""Check intro prompt, simulator resets and delegated action replay before playing."""
import sqlite3,sys,os,time
import play626 as p
from play626 import ROOT,Path,hx,sha,load,put,lang,gen,panel,t
def run():
    tic=time.monotonic()
    keys,qs=p.roster()
    stamps={}
    for m in ('olmo1','olmo7'):
        tr=panel.FixedSize(t.tokenizer(m))
        a=p.options(m,'0','menu')
        def call(group,j):
            result={}
            for k,(msg,limit)in group.items():
                assert 'Examples of separate commands:'not in msg
                last=msg.rpartition('\nAvailable commands: ')[2]
                items=last.split('\nGive only the single next game command')[0].split(' | ')
                command='look'if 'look'in items else items[0]
                if not j:assert msg==p.train.direct(qs[k]['q'],qs[k]['obs'],qs[k]['menu'],[])
                seq=tr.encode(command,add_special_tokens=False)+[tr.eos_token_id]
                assert len(seq)<=limit==24 and gen.decoded(tr,dict(seq=seq))==command
                result[k]=(dict(seq=seq),command)
            return result
        with p.games(keys[:2],qs[:2])as env:
            rows=p.batch(env,keys[:2],'P',[],None,tr,call)
            assert all(r['first']==z['reset']and len(r['path'])==50 for r,z in zip(rows,qs))
        tr.check()
        stamps[m]=dict(code=hx(p.pin(a)),rows=hx(rows))
    print('verified',put(p.OUT/'fixture.json',dict(job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),proof=stamps,
       seconds=time.monotonic()-tic)))
if __name__=='__main__':
    os.umask(0o077);run()
