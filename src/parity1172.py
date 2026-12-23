"""Replay both fixed ALFWorld policies on the authors' Gym client, using only train assets."""
import sqlite3,os,sys,subprocess,json,zipfile,tempfile
from pathlib import Path
import rooms509 as orig
import student1154 as s
from trace499 import ROOT,hx,sha,put
from bxproof import read,load
OUT=ROOT/'results/program/1172'
PLAN=ROOT/'notes/1172_pre.md'
CFG=orig.REF/'configs/eval_config.yaml'
PARENTS={'7902089':'memory','7902091':'visible'}
def pins():
    return {str(v.relative_to(ROOT)):sha(v)for v in [
        Path(__file__),PLAN,orig.GAME,orig.PACK,orig.WRAP,CFG,s.h.FILE,s.h.PROOF,*[s.OUT/p/'checked.json'for p in PARENTS]]}
def replay(tag,root,n):
    import yaml
    from alfworld.agents.environment import alfred_tw_env as native
    from importlib.metadata import version
    assert sha(native.__file__)==sha(orig.WRAP)
    cfg=yaml.safe_load(CFG.read_text())
    assert cfg['general']['training_method']=='dagger'
    assert cfg['dagger']['training']['max_nb_steps_per_episode']==50
    parent=s.OUT/tag;q=load(parent/'checked.json')
    assert q['args']==['o37','115401',PARENTS[tag],'none','120'] and q['job']==tag
    assert q['receipt']==sha(parent/'complete.json')and q['digests']['trace.jsonl']==sha(parent/'trace.jsonl')
    rows=read(parent/'trace.jsonl')
    keys=s.h.panels()['probe']
    assert list(map(hx,keys))==[x['key']for x in rows]and len(keys)==120
    rows=rows[:n];keys=keys[:n]
    files={}
    with zipfile.ZipFile(orig.GAME)as z:
        for k,row in zip(keys,rows,strict=True):
            orig.parts(k)
            game=root/k
            assert game.is_relative_to(root)and '/train/'in k and '..'not in k
            game.parent.mkdir(parents=True,exist_ok=True)
            game.write_bytes(z.read(k));files[str(game)]=row
    class Allowlist(native.AlfredTWEnv):
        def collect_game_files(self,verbose=False):self.game_files=list(files)
    env=Allowlist(cfg,train_eval='eval_in_distribution').init_env(batch_size=4)
    seen=set();moves=invalid=won=capped=0
    def validate(obs,info,i,ref,ended):
        public=(obs[i],list(info['admissible_commands'][i]),bool(info['won'][i]))
        assert public[-1]==ended
        assert hx(public)==ref,(i,len(obs[i]),len(public[1]),hx(public),ref)
    try:
        for off in range(0,n,4):
            obs,info=env.reset()
            names=info['extra.gamefile']
            assert len(set(names))==4 and not seen.intersection(names)
            seen.update(names)
            group=[files[k]for k in names]
            for i,r in enumerate(group):validate(obs,info,i,r['steps'][0]['before'],False)
            for j in range(max(len(r['steps'])for r in group)):
                calls=[r['steps'][j]['cmd']if j<len(r['steps'])else 'look'for r in group]
                obs,score,end,info=env.step(calls)
                for i,r in enumerate(group):
                    if j>=len(r['steps']):continue
                    final=j+1==len(r['steps']);win=bool(final and r['win'])
                    x=r['steps'][j]
                    validate(obs,info,i,x['after'],win)
                    assert bool(end[i])==final and float(score[i])==float(win),(end[i],final,score[i],win,j)
                    moves+=1;invalid+=int(not x['legal']);won+=int(win);capped+=int(final and not win)
            print(tag,len(seen),moves,won,invalid,flush=True)
    finally:env.close()
    assert seen==set(files)
    metrics=s.metrics(rows)
    assert moves==metrics['actions']and won==metrics['wins']['50']and capped+won==n and invalid==metrics['illegal']
    job=os.environ['SLURM_JOB_ID']
    rec=dict(job=job,parent=tag,n=n,states=moves+n,actions=moves,invalid=invalid,won=won,timeout=capped,
             pins=pins(),textworld=version('textworld'),alfworld=version('alfworld'))
    put(OUT/job/'checked.json',rec)
def main():
    if sys.argv[1]=='worker':
        _,_,tag,root,n=sys.argv
        replay(tag,Path(root),int(n))
        return
    tag=sys.argv[1];n=int(sys.argv[2])
    assert tag in PARENTS and 0<n<=120 and n%4==0
    with tempfile.TemporaryDirectory()as folder:
        subprocess.run(['tar','xf',str(orig.PACK),'-C',folder],check=True)
        env=dict(os.environ,PYTHONPATH=folder+':'+os.environ['PYTHONPATH'],PYTHONHASHSEED='0',
                 ALFWORLD_DATA=folder+'/data')
        subprocess.run([sys.executable,__file__,'worker',tag,folder,str(n)],env=env,check=True)
if __name__=='__main__':main()
