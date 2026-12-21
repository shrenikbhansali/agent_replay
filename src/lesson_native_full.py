"""Run actual primitive commands on repeated resets of the same original game for each arm."""
from lesson_native import Play,execute,games,ghash,ProcessPoolExecutor
from skill_search import DST,sha,load,Task,rank
import os,numpy as np,time,json,sys,random,traceback
from pathlib import Path
HERE=DST/'native'

def pilot(args):
    specs,i,name,data=args
    out={}
    try:
        assert ghash(name)==specs['uid'] and i==specs['index']
        seed0=int(ghash(name+'stage227')[:8],16)
        random.seed(seed0)
        game=Play()
        initial=game.load(data)
        assert ghash(initial)==specs['text'],(initial[-100:],i)
        s=specs['seed']
        for j,k in enumerate(POLICIES):
            if j:
                random.seed(seed0)
                x=game.world.reset()
                game.initial=x['feedback']
                game.done=bool(x['won'])
                game.log=[]
                if initial!=game.initial:
                    # Reset the whole tool when a library reset varies the wording.
                    random.seed(seed0)
                    game=Play()
                    assert initial==game.load(data)
            z=TABLES[str(s)+'_'+k]
            y=execute(game,initial,z,s,50)
            out[k]=dict(**y,log=game.log)
        return dict(**specs,initial=initial,status=out)
    except Exception:
        return dict(**specs,error=traceback.format_exc(),log=getattr(locals().get('game'),'log',None),status=out)
def run(m,part,count):
    global TABLES,POLICIES
    start=time.monotonic()
    obj=load(HERE/f'cohort_{m}.json')
    score=HERE/f'model_{m}.npz'
    assert sha(score)==obj['score']
    TABLES=dict(np.load(score))
    POLICIES=obj['policy']
    bids=obj['cohort'][part::count]
    roster={r['index']:r for r in bids}
    assert len(roster)==len(bids)
    dst=HERE/f"full_{m}_{part}of{count}_{os.environ['SLURM_JOB_ID']}.jsonl"
    n=errors=0
    def inputs():
        for i,(p,d)in enumerate(games()):
            if i in roster:yield roster[i],i,p,d
    with dst.open('x')as f,ProcessPoolExecutor(max_workers=int(os.environ['SLURM_CPUS_PER_TASK']))as ex:
        for r in ex.map(pilot,inputs()):
            print(json.dumps(r,separators=(',',':')),file=f,flush=True)
            if 'error'in r:
                if errors<2:print(r['error'][-550:])
                errors+=1
            n+=1
            if n%4==0:print('progress',part,n,errors,round(time.monotonic()-start,1))
    assert n==len(roster)
    meta=dict(n=n,errors=errors,score=obj['score'],data=sha(dst),time=time.monotonic()-start)
    dst.with_suffix('.json').write_text(json.dumps(meta,indent=1)+'\n')
    print('done',part,meta)
    assert not errors
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
