"""First-clause feasibility on previous decisions, followed by verification of separate live rollouts."""
from clause532 import *
import verify526 as v
from verify519 import pool
from procedure519 import Attempt,LIMIT
import collections
def previous(m,j):
    doc=v.load(src.OUT/m/'graded.json')
    assert doc['origin']==j and doc['grader']==sha(Path(v.__file__))
    d,c,keys,tr=v.confirm(m,j)
    assert doc['source']==sha(d/'complete.json')
    stats=collections.Counter();t=v.time.monotonic()
    with pool(3,keys)as w,(d/'history.jsonl').open()as f:
        for off in range(0,len(keys),24):
            keys0=keys[off:off+24];rows=[]
            for k in keys0:
                a,b,g=json.loads(next(f));assert (a,b)==(hx(k),'direct');rows.append(g)
            games={i:Attempt(y,'direct')for i,y in w.reset(keys0).items()}
            for step in range(LIMIT):
                cmds={}
                for i,g in games.items():
                    if g.stop:continue
                    r=rows[i]['decisions'][step]['rec']
                    decoded=src.check(tr,src.msg(g),r)
                    orig=g.command(src.dec(decoded,r));alt=first(decoded)
                    for key in (['all','initial']if not step else ['all']):
                        stats[key]+=1
                        stats[key+'_orig']+=int(orig in g.state[1])
                        stats[key+'_alt']+=int(alt in g.state[1])
                        stats[key+'_changed']+=int(alt!=orig)
                    cmds[i]=orig
                if not cmds:break
                for i,y in w.step(cmds).items():games[i].update(cmds[i],y)
            assert hx([g.outcome()for g in games.values()])==hx(rows)
            print(off,len(rows),round(v.time.monotonic()-t,1),flush=True)
    tr.check()
    print(stats)
    print(put(BASE/f'conditional_{m}.json',dict(stats=dict(stats),source=sha(src.OUT/m/'graded.json'),code=sha(Path(__file__)),
       pins=pins(),job=os.environ['SLURM_JOB_ID'])))
def live(m,j):
    v.files=files;v.pins526=pins;v.name=name;v.OUT=BASE;v.dec=dec
    v.run(m,j)
    print(put(BASE/m/'clauses.json',dict(code=sha(Path(__file__)),proof=sha(BASE/m/'graded.json'),pins=pins())))
if __name__=='__main__':
    os.umask(0o077);{'prior':previous,'live':live}[sys.argv[1]](*sys.argv[2:])

