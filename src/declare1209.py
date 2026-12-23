"""Register both published SQL populations and all deployments before enrollment."""
import os,sys,sqlite3
from pathlib import Path
from bxproof import ROOT,freeze,sha,load
import assess1209 as u
import report1209 as r
from assess1209 import e,REG,PLAN,OUT
def card():
    e.checkfiles()
    sources=u.sources()
    for f in [Path(__file__),Path(r.__file__),ROOT/'src/intervals1168.py']:
        sources[e.localpath(f)]=sha(f)
    assert all(p==sha(ROOT/f)for f,p in sources.items()if '/'in f)
    return dict(protocol=sha(PLAN),sources=sources,arms=u.arms(),inputs={e.localpath(k):v for k,v in e.INPUTS.items()},
                sizes=e.N,dbs=e.D,columns=r.COLUMNS,cap=u.a.CAP,margin=u.RESERVE,views=u.step.VIEWS)
if __name__=='__main__':
    e.cpu();os.umask(0o077)
    spec=card()
    assert all(u.parse(s)for s in spec['arms'])
    if sys.argv[1]=='seal':
        assert not any(f.exists()for f in (REG,e.PUBLIC,e.PRIVATE,e.INDEX,e.PROOF))
        e.test();r.test()
        freeze(REG,dict(spec,job=os.environ['SLURM_JOB_ID']))
    elif sys.argv[1]=='check':
        data=load(REG);job=data.pop('job')
        spec.update(views=list(spec['views']),columns=list(spec['columns']))
        assert data==spec
        assert job!=os.environ['SLURM_JOB_ID']
        u.check_plan()
        print('verified',sha(REG),len(spec['arms']))
    else:raise ValueError(sys.argv[1])
