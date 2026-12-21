"""Load pinned local AgentBoard environment and simulator packages. No agents or scores."""
from trace499 import ROOT,sha,hx,norm,json,os,Path,put
import sys,random,sqlite3,ast,tempfile,zipfile,warnings,re,collections,io,contextlib
BASE=ROOT/'external/cl-data/agentcl499'
HOME=ROOT/'external/cl-code/hkust-nlp--AgentBoard/agentboard'
CODE=HOME/'environment/babyai_env.py'
WHEELS=ROOT/'env/agent502.wheels'
OUT=ROOT/'results/program/502'
SIMPL='selfWateringFlowerPots,openContainers,openDoors,noElectricalAction'
def pins():
    return {str(p.relative_to(ROOT)):sha(p)for p in (Path(__file__),CODE,HOME/'tasks/scienceworld.py',WHEELS,
        BASE/'inventory.json',BASE/'release.json',ROOT/'notes/502_pre.md')}
def install(where):
    for entry in WHEELS.read_text().splitlines():
        dig,name=entry.split()
        f=ROOT/name
        assert sha(f)==dig and f.suffix=='.whl' and f.parent in (ROOT/'.bench/baby502',ROOT/'.bench/agentwheels')
        if f.name.startswith(('numpy-','typing_extensions-')):continue
        with zipfile.ZipFile(f)as z:
            assert all(not Path(k).is_absolute()and '..'not in Path(k).parts for k in z.namelist())
            z.extractall(where)
    sys.path.insert(0,where)
    os.environ.update(SDL_VIDEODRIVER='dummy',PYGAME_HIDE_SUPPORT_PROMPT='1',MPLBACKEND='agg',
        JAVA_TOOL_OPTIONS='-Xmx3g -XX:ActiveProcessorCount=2 -Djava.awt.headless=true')
def baby():
    import numpy as np, gymnasium, minigrid, pygame
    assert minigrid.__version__=='2.3.0' and gymnasium.__version__=='0.29.1'
    assert sha(CODE)=='9c6ed31d492772ff902d8bddcb4096199fb8a17d866b5d1841f173b1ebbf6b33'
    # Instantiate the original environment class without AgentBoard's global
    # registry, rendering, unrelated legacy dependencies, prompts or agents.
    doc=ast.parse(CODE.read_text());keep=[]
    for x in doc.body:
        if isinstance(x,ast.ClassDef)and x.name=='BabyAI':
            x.decorator_list=[];keep.append(x)
        if isinstance(x,ast.Assign):keep.append(x)
    slots=dict(BaseEnvironment=object,os=os,re=re,np=np,defaultdict=collections.defaultdict,gymnasium=gymnasium)
    exec(compile(ast.Module(body=keep,type_ignores=[]),str(CODE),'exec'),slots)
    return slots['BabyAI'],slots['all_levels']
def source(group,key):
    row=group+'/'+key+'.jsonl'
    inv=json.loads((BASE/'inventory.json').read_text())
    assert row in inv and sha(BASE/row)==inv[row]['sha256']
    raw=(BASE/row).read_text().splitlines();out=[]
    for x in raw:
        r=json.loads(x)
        # Project only public task inputs and source metadata.
        if group=='agentboard_babyai':
            out.append({k:r[k]for k in ('goal','additional_info','id','occurrence_index')})
        else:out.append({k:r[k]for k in ('goal','additional_info','id')})
    assert len(set(r['id']for r in out))==len(out)==inv[row]['rows']
    return out
def audit_grid():
    game,levels=baby()
    seen=set();goals=set();sub={};samples={};summary={};selected={}
    for kind,total in (('dependent',56),('conventional',40)):
        d=source('agentboard_babyai',kind);assert len(d)==total
        hist=collections.Counter(r['additional_info']['subtask']for r in d)
        matched=collections.Counter()
        mapping=[]
        for r in d:
            a=r['additional_info'];t=a['subtask']
            if t not in samples:
                obs=[]
                for seed in range(1234,1238):
                    g=game(game_name=t,seed=seed,need_render=False)
                    obs.append([seed,g.goal,g.init_obs,g.env.unwrapped.mission])
                    g.env.close()
                samples[t]=obs
            exact=[];weak=[];asks=[]
            for seed,goal,init,native in samples[t]:
                ask=norm(goal)==norm(r['goal'])
                if ask:asks.append(seed)
                if ask and norm(init)==norm(a['init_obs']):weak.append(seed)
                if goal==r['goal'] and init==a['init_obs']:exact.append(seed)
            plausible=[x for x in weak]
            matched['exact']+=bool(exact);matched['normalized']+=bool(weak)
            matched['unique']+=len(plausible)==1
            matched['question_only']+=len(asks)==1
            matched['word_match']+=len(asks)>0
            matched['id_seed']+=1234+int(r['id'])%4 in plausible
            matched['occurrence']+=(1234+r['occurrence_index'])in plausible
            matched['raw_obs']+=sum(norm(init)==norm(a['init_obs'])for _,_,init,_ in samples[t])>0
            mapping.append([r['id'],t,plausible])
        ids={r['id']for r in d}
        meta=dict(n=len(d),distinct_goals=len(set(r['goal']for r in d)),shared_ids=len(ids&seen),families=len(hist),
                    counts=sorted(hist.values()),matched=dict(matched),id_mapping=hx(mapping),shared_families=len(set(hist)&set(sub)))
        print(kind,meta,flush=True)
        seen.update(ids);sub.update(hist)
        summary[kind]=meta
        selected[kind]=mapping
    return dict(files=pins(),summary=summary,levels=hx(levels),mapping=selected)
def sci():
    from scienceworld import ScienceWorldEnv
    from importlib.metadata import version
    assert version('scienceworld')=='1.2.3'
    return ScienceWorldEnv(envStepLimit=30)
def audit_world():
    def pair(x):return x['additional_info']['env_name'],int(x['additional_info']['var'])
    x=source('agentboard_scienceworld','conventional');y=source('agentboard_scienceworld','block')
    assert len(x)==len(y)==90
    a,b=map(lambda d:collections.Counter(map(pair,d)),(x,y))
    info=dict(n=len(x),cases=len(a),tasks=len(set(t for t,v in a)),goals=len(set(q['goal']for q in x)),
        same_order=list(map(pair,x))==list(map(pair,y)),same_ids=sorted((r['id'],pair(r))for r in x)==sorted((r['id'],pair(r))for r in y),
        same_worlds=a==b,common_positions=sum(pair(i)==pair(j)for i,j in zip(x,y)))
    print('summary',info,flush=True)
    e=sci();counts=collections.Counter();families={};errors=[];partition={}
    try:
        for j,r in enumerate(x):
            t,v=pair(r)
            try:
                e.load(t,v,simplificationStr=SIMPL)
                if t not in families:
                    families[t]={k:getattr(e,'get_variations_'+k)()for k in ('train','dev','test')}
                tags=[k for k,vals in families[t].items()if v in vals]
                assert len(tags)==1
                obs,_=e.reset();assert isinstance(obs,str)and obs.strip()
                counts[tags[0]]+=1
                partition[t+':'+str(v)]=tags[0]
            except Exception as ex:
                errors.append([j,t,v,type(ex).__name__,str(ex)[:110]])
            if (j+1)%15==0:print('resets',j+1,len(errors),dict(counts),flush=True)
    finally:e.close()
    print('failures',errors[:2])
    return dict(files=pins(),summary=info,folds=dict(counts),pairs=partition,errors=errors,variations=families)
def run(mode,tag):
    assert mode in ('grid','world') and tag.isalnum()
    warnings.filterwarnings('ignore',category=DeprecationWarning)
    with tempfile.TemporaryDirectory()as f:
        install(f);random.seed(120)
        if mode=='grid':
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                out=audit_grid()
        else:out=audit_world()
        print(put(OUT/(tag+'.json'),out))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
