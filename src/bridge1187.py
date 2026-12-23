"""An uncached ALFWorld driver and independent verification in the released Gym environment."""
import sqlite3,os,sys,random,json,contextlib,tempfile,multiprocessing as mp,subprocess,traceback,zipfile,resource
from pathlib import Path
import rooms509 as orig
import rooms518 as parallel
from trace499 import ROOT,hx,sha,put
from bxproof import load,read
import student1154 as s
PLAN=ROOT/'notes/1187_pre.md'
OUT=ROOT/'results/program/1187'
CFG=orig.REF/'configs/eval_config.yaml'
PARENTS={'7902089':'memory','7902091':'visible'}
def pins():
    return {str(f.relative_to(ROOT)):sha(f)for f in [Path(__file__),Path(orig.__file__),Path(parallel.__file__),
        Path(s.__file__),PLAN,CFG,orig.GAME,orig.TASK,orig.WRAP,orig.PACK,ROOT/'src/menu516.py']}
def parts(k):
    root,split,task,trial,file=k.split('/')
    assert root=='json_2.1.1' and split in ('train','valid_seen','valid_unseen') and file=='game.tw-pddl'
    assert all(x and x not in ('.','..')for x in (task,trial))
    assert 'Sliced'not in task and 'movable'not in task
    return task.split('-')[0],int(task.split('-')[-1])
def data(z,k):
    parts(k)
    raw=json.loads(z.read(k));assert raw['solvable']
    return {x:raw[x]for x in ('pddl_domain','pddl_problem','grammar')}
def worker(folder,pipe,permit):
    try:
        assert os.environ['PYTHONHASHSEED']=='0'
        sys.path.insert(0,folder);os.environ['ALFWORLD_DATA']=folder+'/data'
        random.seed(518);games={};engines={}
        with parallel.memo()as stats,zipfile.ZipFile(orig.GAME)as z:
            while True:
                op,entries=pipe.recv()
                if op=='end':
                    pipe.send((True,dict(rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,menu=dict(stats))))
                    return
                out={}
                if op=='reset':games.clear()
                for i,v in entries:
                    if op=='reset':
                        assert v in permit
                        if i not in engines:engines[i]=orig.engine()
                        game=orig.Game(engines[i],data(z,v));games[i]=game
                    else:
                        assert op=='step'and isinstance(v,str)
                        game=games[i];game.step(v)
                    out[i]=(*game.state,game.done)
                pipe.send((True,out))
    except BaseException:
        try:pipe.send((False,traceback.format_exc()))
        finally:raise
    finally:pipe.close()
class Uncached(parallel.Cluster):
    def __init__(self,n,folder,keys):
        assert 1<=n<=int(os.environ['SLURM_CPUS_PER_TASK'])
        self.n=n;self.procs=[];self.socks=[];self.allowed=set(keys);self.stats=[]
        ctx=mp.get_context('spawn');os.environ['PYTHONHASHSEED']='0'
        for j in range(n):
            a,b=ctx.Pipe()
            p=ctx.Process(target=worker,args=(folder,b,self.allowed))
            p.start();b.close();self.socks.append(a);self.procs.append(p)
@contextlib.contextmanager
def pool(keys):
    assert keys and len(set(keys))==len(keys)
    with tempfile.TemporaryDirectory()as folder:
        subprocess.run(['tar','xf',str(orig.PACK),'-C',folder],check=True)
        env=Uncached(3,folder,keys)
        try:yield env
        finally:env.close()
def verify_direct(env,keys,rows):
    assert len(rows)==len(keys)
    st=env.reset(keys)
    for i,(k,z)in enumerate(zip(keys,rows,strict=True)):
        assert (hx(k),*parts(k))==(z['key'],z['family'],z['room'])
        assert hx(st[i])==z['steps'][0]['before']
    for t in range(50):
        calls={i:z['steps'][t]['cmd']for i,z in enumerate(rows)if not st[i][-1]}
        if not calls:break
        nxt=env.step(calls)
        for i,cmd in calls.items():
            x=rows[i]['steps'][t]
            assert hx(st[i])==x['before']and (cmd in st[i][1])==x['legal']
            assert hx(nxt[i])==x['after']
            st[i]=nxt[i]
    for i,z in enumerate(rows):
        assert bool(st[i][-1])==z['win']and (z['win']or len(z['steps'])==50)
def gym(root,src,dst):
    import yaml
    from alfworld.agents.environment import alfred_tw_env as native
    from importlib.metadata import version
    assert sha(native.__file__)==sha(orig.WRAP)
    payload=load(src);keys=payload['keys'];rows=payload['rows']
    assert len(set(keys))==len(keys)==len(rows)>0
    split,=set(k.split('/')[1]for k in keys)
    config=yaml.safe_load(CFG.read_text());ds=config['dataset']
    assert config['general']['training_method']=='dagger'and config['dagger']['training']['max_nb_steps_per_episode']==50
    mode='eval_out_of_distribution'if split=='valid_unseen'else'eval_in_distribution'
    if split=='train':
        assert set(keys)<=set(s.h.panels()['probe'])
        ds['eval_id_data_path']=str(root/'json_2.1.1/train')
    files={}
    with zipfile.ZipFile(orig.GAME)as games,zipfile.ZipFile(orig.TASK)as tasks:
        for k,row in zip(keys,rows,strict=True):
            assert (hx(k),*parts(k))==(row['key'],row['family'],row['room'])
            game=root/k
            assert game.is_relative_to(root)
            game.parent.mkdir(exist_ok=True,parents=True)
            game.write_bytes(games.read(k))
            task=game.with_name('traj_data.json')
            task.write_bytes(tasks.read(k.replace('game.tw-pddl','traj_data.json')))
            files[str(game)]=row
    client=native.AlfredTWEnv(config,train_eval=mode)
    assert len(client.game_files)==len(files) and set(client.game_files)==set(files)
    b=4 if len(keys)%4==0 else 2 if len(keys)%2==0 else 1
    env=client.init_env(batch_size=b)
    seen=set();actions=errors=wins=caps=0
    try:
        for j in range(0,len(keys),b):
            obs,info=env.reset()
            names=info['extra.gamefile']
            assert len(set(names))==b and not seen.intersection(names)
            seen.update(names);batch=[files[x]for x in names]
            def check(i,stamp,ended):
                state=(obs[i],list(info['admissible_commands'][i]),bool(info['won'][i]))
                assert state[-1]==ended and hx(state)==stamp
            for i,row in enumerate(batch):check(i,row['steps'][0]['before'],False)
            for t in range(max(len(y['steps'])for y in batch)):
                commands=[y['steps'][t]['cmd']if t<len(y['steps'])else 'look'for y in batch]
                obs,score,end,info=env.step(commands)
                for i,row in enumerate(batch):
                    if t>=len(row['steps']):continue
                    x=row['steps'][t];last=t+1==len(row['steps']);win=bool(last and row['win'])
                    check(i,x['after'],win)
                    assert bool(end[i])==last and float(score[i])==float(win)
                    actions+=1;errors+=int(not x['legal']);wins+=int(win);caps+=int(last and not win)
            if len(seen)%20==0:print('native replay',len(seen),flush=True)
    finally:env.close()
    metrics=s.metrics(rows)
    assert seen==set(files)and wins==metrics['wins']['50']and actions==metrics['actions']and errors==metrics['illegal']
    assert wins+caps==len(keys)
    out=dict(tasks=len(keys),keys=hx(list(map(hx,keys))),actions=actions,errors=errors,wins=wins,caps=caps,
             textworld=version('textworld'),alfworld=version('alfworld'),batch=b,split=split)
    put(dst,out)
def verify_gym(keys,rows):
    with tempfile.TemporaryDirectory()as folder:
        subprocess.run(['tar','xf',str(orig.PACK),'-C',folder],check=True)
        src=Path(folder)/'recorded.json';dst=Path(folder)/'score.json'
        data_root=Path(folder)/'staged';data_root.mkdir()
        put(src,dict(keys=keys,rows=rows))
        env=dict(os.environ,PYTHONPATH=folder+':'+os.environ['PYTHONPATH'],
                 ALFWORLD_DATA=str(data_root),PYTHONHASHSEED='0',CUDA_VISIBLE_DEVICES='')
        subprocess.run([sys.executable,__file__,'gym',str(data_root),str(src),str(dst)],env=env,check=True)
        return load(dst)
def rehearsal(parent):
    assert parent in PARENTS
    node=s.OUT/parent;rec=load(node/'checked.json')
    assert sha(node/'trace.jsonl')==rec['digests']['trace.jsonl']
    assert rec['receipt']==sha(node/'complete.json')
    assert rec['args']==['o37','115401',PARENTS[parent],'none','120']
    keys=s.h.panels()['probe'][:14];rows=read(node/'trace.jsonl')[:14]
    assert len(keys)==len(rows)==14 and all('/train/'in k for k in keys)
    with pool(keys)as env:verify_direct(env,keys,rows)
    result=verify_gym(keys,rows)
    job=os.environ['SLURM_JOB_ID']
    put(OUT/job/'checked.json',dict(job=job,parent=parent,source=sha(node/'checked.json'),pins=pins(),**result))
    print(result,flush=True)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='gym':gym(*map(Path,sys.argv[2:]))
    else:rehearsal(sys.argv[1])
