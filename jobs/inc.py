"""Submit fixed studies, binding the worker to its input manifest."""
import sys
import shlex
import subprocess
sys.path.insert(0,'src')
import inc as c

def submit(stage,tag,ids):
    assert len(set(ids))==len(ids)<=8 and stage in c.PHASES
    prefix='inc_'+stage+'_'+tag
    miss='014-16,014-9,011-23,010-25,010-10,015-9'.split(',')
    exclude=','.join('atl1-1-03-'+u+'-0' for u in miss)
    sig={i:c.digest(c.link(i,stage)) for i in ids}
    with open('logs/'+prefix+'_ids.txt','x') as rec,open('logs/'+prefix+'_commands.txt','x') as cmds:
        for sid in ids:
            task,model,seed=c.CASES[sid]
            gpu='h200' if model=='olmo7' else 'h100'
            limit='00:20:00' if stage=='review' else ('00:50:00' if model=='olmo7' else '00:32:00')
            cmd=['sbatch','--parsable','--gres=gpu:'+gpu+':1','--exclude='+exclude,
                '--job-name=ed-inc-'+stage+'-'+str(sid),'--time='+limit,'jobs/run.sh','src/inc_model.py',str(sid),stage,sig[sid]]
            uid=subprocess.check_output(cmd,text=True).strip()
            assert uid.isdecimal()
            print(uid,file=rec,flush=True);print(uid,shlex.join(cmd),file=cmds,flush=True)
            print(uid,stage,sid,task,model,seed,gpu,flush=True)

if __name__=='__main__':submit(sys.argv[1],sys.argv[2],list(map(int,sys.argv[3:])))
