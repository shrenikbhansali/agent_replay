"""The ALFWorld practice, display and next-stream interventions for Qwen3-8B."""
import sqlite3,os,sys,json
from pathlib import Path
import qwen_panel as q
from qwen_panel import s,g,ROOT,sha
import stream1166 as st
OUT=ROOT/'results/program/1169'
PLAN=ROOT/'notes/1169_pre.md'
def run(args,job,check):
    kind,arm,seed,source=args
    seed=str(int(seed));assert arm in ('memory','visible','base','hide','mix','show')
    assert kind in ('fit','probe','guard','stream','both')
    q.configure('mixed' if kind=='fit'and arm in ('hide','mix','show')else 'fit')
    pins=s.pins
    s.pins=lambda m,a:dict(pins(m,a),plan1169=sha(PLAN),worker1169=sha(Path(__file__)))
    if kind=='fit':
        assert source=='new'
        s.run(['qwen3',seed,arm,'none','120'],job,check)
        return
    if arm=='base':assert source=='base'
    else:
        p=s.OUT/source
        verified=json.loads((p/'checked.json').read_text())
        assert verified['args']==['qwen3',seed,arm,'none','120']
        assert verified['receipt']==sha(p/'complete.json') and verified['digests']['adapter.safetensors']==sha(p/'adapter.safetensors')
    support='none'if kind in ('guard','stream')else 'cue'
    if kind in ('stream','both'):
        keys,meta=st.design();assert meta==json.loads(st.LOCK.read_text())
        orig=s.h.panels
        s.h.panels=lambda:dict(orig(),probe=keys)
    origpin=g.pins
    g.pins=lambda m:dict(origpin(m),kind1169=kind,arm1169=arm,assignment1166=sha(st.LOCK))
    g.OUT=OUT
    g.run(['qwen3',source,'guard'if kind=='guard'else'free',support,'120'],job,check)
if __name__=='__main__':
    op=sys.argv[1];assert op in ('run','check')
    run(sys.argv[3:]if op=='check'else sys.argv[2:],sys.argv[2]if op=='check'else os.environ['SLURM_JOB_ID'],op=='check')
