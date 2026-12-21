"""Check conditioned prefix, token boundary, all generated commands, actions and terminal feedback."""
from prefix530 import *
import verify527 as v
def trial(m,k,x):
    row=v_data(m,k,x)
    return dict(**row,closure=sum(q['close']for q in x['history']),search_stems=sum(q['prefix']=='search['for q in x['history']))
v_data=v.data
def run(m,j):
    v.OUT=OUT;v.name=name;v.files=files;v.batch=batch;v.data=trial
    guard=v.locked
    def read(m,j):
        d,doc,target,tr=guard(m,j)
        return d,doc,target,Input(tr)
    v.locked=read
    print('reference',sha(Path(v.__file__)),sha(Path(__file__)))
    v.audit(m,j)
    print('checks',put(OUT/m/'prefix.json',dict(script=sha(Path(__file__)),grade=sha(OUT/m/'graded.json'),
        reference=sha(Path(v.__file__)),job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

