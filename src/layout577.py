"""Mirror public level and occurrence patterns on fresh development seeds only."""
import sqlite3,sys,os,time,collections,contextlib,io
import grid507 as grid
import env502
from env502 import ROOT,Path,sha,hx,put,json
DOC=ROOT/'notes/577_pre.md'
OUT=ROOT/'results/program/577'
ENROLL=OUT/'bundle.json'
BUNDLES=tuple(range(8))
def load(p):return json.loads(p.read_text())
def pins():
    paths=[DOC,Path(__file__),env502.BASE/'inventory.json',env502.OUT/'baby.json',ROOT/'src/reserve502.py',
           ROOT/'notes/566_literature.md',*[env502.BASE/'agentboard_babyai'/(s+'.jsonl')for s in ('dependent','conventional')]]
    return {**grid.commitments(),**{str(p.resolve().relative_to(ROOT)):sha(p)for p in paths}}
def levels():
    public={}
    for s in ('dependent','conventional'):
        inv=load(env502.BASE/'inventory.json');name='agentboard_babyai/'+s+'.jsonl'
        path=env502.BASE/name;assert sha(path)==inv[name]['sha256']
        with path.open()as f:
            for line in f:
                x=json.loads(line)
                tag=x['additional_info']['subtask'];key=int(x['occurrence_index'])
                assert 0<=key<4
                public.setdefault(s,[]).append((tag,key))
    assert len(public['dependent'])==56 and len(public['conventional'])==40
    return public
def schedule(public,guard,u):
    assert u in BUNDLES
    shift=31000+u*4
    stream={k:[(t,shift+i)for t,i in v]for k,v in public.items()}
    frame=[(t,i)for t in sorted(guard['seeds'])for i in range(shift,shift+4)]
    for t,i in frame:grid.check(guard,'baby',t,i)
    x=set(stream['dependent']);y=set(stream['conventional'])
    assert len(x)==56 and len(y)==40 and len(x&y)==20 and len(x|y)==76
    stream.update(source=stream['dependent'][:28],target=stream['dependent'][28:],
                  other=[k for k in frame if k not in x|y],all=frame)
    for part,count in dict(dependent=14,conventional=10,source=7,target=7,other=9,all=28).items():
        seq=stream[part]
        assert len(seq)==len(set(seq))==count*4 and set(seq)<=set(frame)
        assert set(collections.Counter(t for t,i in seq).values())=={4}
    assert not {t for t,i in stream['source']}&{t for t,i in stream['target']}
    return stream
def reading(cls,t,i):
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        w=cls(game_name=t,seed=i,need_render=False)
    try:
        assert w.max_episode_steps==50 and not w.done and w.obs_to_reward is None
        goal=w.env.unwrapped.mission
        assert goal and w.init_obs==w._get_obs()
        return dict(case=hx([t,i]),goal=hx(goal),wrapper=hx(w.goal),obs=hx(w.init_obs),idx=i,level=t)
    finally:w.env.close()
def make():
    public=levels();seen={};sheets={};frames={};meta={}
    tic=time.monotonic()
    with grid.world()as (guard,cls):
        for u in BUNDLES:
            f=schedule(public,guard,u);frames[str(u)]=f
            for t,i in f['all']:
                x=reading(cls,t,i)
                assert x==reading(cls,t,i)
                k=x['case'];assert k not in seen
                seen[k]=x
            def goals(part):return [seen[hx(k)]['goal']for k in f[part]]
            src=set(goals('source'));tgt=goals('target')
            sheets[str(u)]={k:dict(n=len(a),missions=len(set(goals(k))),rewritten=sum(
                seen[hx(v)]['goal']!=seen[hx(v)]['wrapper']for v in a))for k,a in f.items()}
            meta[str(u)]=dict(target_text_familiar=sum(v in src for v in tgt),
                shared_hard_with_conventional=len(set(f['target'])&set(f['conventional'])))
            print('verified',u,len(seen),round(time.monotonic()-tic,1),flush=True)
    assert len(seen)==896
    print('done',put(ENROLL,dict(job=os.environ['SLURM_JOB_ID'],layout=frames,entries=seen,tables=sheets,meta=meta,
                  pins=pins(),seconds=time.monotonic()-tic)))
def checked():
    doc=load(ENROLL);assert doc['pins']==pins()
    return doc
def stream(doc,u,k):
    assert type(u)is int and u in BUNDLES
    return [tuple(v)for v in doc['layout'][str(u)][k]]
if __name__=='__main__':
    os.umask(0o077);make()
