"""Same order, batches and loss. Recompute activations for the 13B actor after the H200 OOM."""
import skill510 as s
from skill510 import ROOT,Path,os,sha,put
def run():
    create=s.read_actor
    def actor(m,d,k,l):
        r=create(m,d,k,l)
        r.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        assert r.net.is_gradient_checkpointing
        (d/'recompute.py').write_bytes(Path(__file__).read_bytes())
        print('activation checkpointing',put(d/'recompute.json',dict(code=sha(Path(__file__)),main=sha(s.__file__),
            retry='7845629',use_reentrant=False,job=os.environ['SLURM_JOB_ID'])),flush=True)
        return r
    s.read_actor=actor
    s.run('olmo13','trained')
if __name__=='__main__':
    os.umask(0o077);run()
