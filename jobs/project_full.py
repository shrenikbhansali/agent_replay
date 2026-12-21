"""Create an auditable variant of the fixed trainer without changing a file used by running jobs."""
from pathlib import Path
src=Path('src')
base=(src/'cl_calls_train.py').read_text()
engine=(src/'cl_open.py').read_text()
initial=engine[engine.index('def init_lm('):engine.index('def encode(')]
assert initial.count("target='all'")==1
initial=initial.replace("target='all'","target='full'")
initial=initial.replace('    return r\n', '''    assert env['target']=='full'
    n=r.net.config
    width=n.hidden_size
    assert n.num_attention_heads==n.num_key_value_heads
    expected=n.num_hidden_layers*8*(8*width+3*(width+n.intermediate_size))
    assert env['tunable']==expected
    return r
''')
edits=[
 ('from cl_open import init_lm,Packed','from cl_open import Packed'),
 ('from lmcore import make_run','from lmcore import Reader,make_run'),
 ('def pack(r,records,batch=B):',initial+'def pack(r,records,batch=B):'),
 ('m,s,h,k=a.model,a.seed,a.history,a.stage',"m,s,h,k=a.model+'full',a.seed,a.history,a.stage"),
 ("'tokens_'+m+'.json'","'tokens_'+a.model+'.json'"),
 ('paths=[__file__,PROOF,tok,',"paths=[__file__,ROOT/'src/cl_calls_train.py',ROOT/'notes/207_projection_pre.md',PROOF,tok,"),
 ('r=init_lm(m,s,dst)','r=init_lm(a.model,s,dst)')]
for x,y in edits:
    assert base.count(x)==1
    base=base.replace(x,y)
target=src/'cl_full_train.py'
if target.exists():assert target.read_text()==base
else:target.write_text(base)
