"""Technical CPU fixture only. Force a constant action after the verified first response."""
import sys,os,sqlite3,tempfile
from pathlib import Path
import recover1210 as worker
def run(args):
    assert not os.environ.get('SLURM_JOB_GPUS')
    env,m,seed,src,node=worker.origin(args)
    worker.w.configure(env,m)
    tk=worker.l.c.get_tokenizer(m)
    cmd='look'if env=='alf'else'click[< prev]'
    tokens=tk(cmd,add_special_tokens=False).input_ids+[tk.eos_token_id]
    keys=worker.eligible(env)[:5]
    agent=object()
    def fake(r,xs,cap):
        assert r is agent and len(tokens)<=cap
        return [tokens for x in xs]
    worker.l.generate=fake
    def identity(r):
        assert r is agent
        return 'fixture'
    worker.adapter_digest=identity
    with tempfile.TemporaryDirectory()as temp:
        def perform(r):
            return worker.episodes(Path(temp),env,keys,tk,r,node,src,args[-1],'fixture',True)
        before=perform(agent)
        assert before==perform(None)
        print('CPU continuation replay OK',env,before[-1],flush=True)
if __name__=='__main__':run(sys.argv[1:])
