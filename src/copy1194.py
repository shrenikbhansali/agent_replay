"""How often did a student reproduce an unverified draft on Spider? Local text comparison only."""
import sqlite3,sys,os
from pathlib import Path
from collections import Counter
import report1194 as r
from report1194 import a,b,u,ROOT,OUT,load,sha,hx,freeze
from bxproof import confirm,tasks
def facts(drafts,student,own,truth,metrics,answer):
    counts=Counter();out=[]
    for draft,hyp,orig,ref,flag,alone in zip(drafts,student,own,truth,metrics,answer,strict=True):
        same=draft!='[no complete query]'and draft==hyp
        ownsame=draft!='[no complete query]'and draft==orig
        right=bool(ref);match=bool(flag);blind=bool(alone)
        if same:assert right==match
        counts['n']+=1;counts['correct']+=int(match);counts['copy']+=int(same)
        counts['baseline_same']+=int(ownsame)
        counts['draft_absent']+=int(draft=='[no complete query]')
        if not right:
            counts['draft_incorrect']+=1;counts['wrong_copy']+=int(same)
            counts['rescued']+=int(match)
            counts['alone_right_draft_wrong']+=int(blind)
            counts['copy_over_right']+=int(same and blind)
        else:
            counts['right_copy']+=int(same);counts['spoiled']+=int(not match)
        out.append([int(x)for x in (right,blind,match,same,ownsame)])
    assert counts['correct']==counts['rescued']+counts['n']-counts['draft_incorrect']-counts['spoiled']
    return dict(counts=counts,indicators=out)
def run(name,tags):
    goals,base,records,empty=r.bases();keys=[g['id']for g in goals]
    data=b.resources()
    assert [x['id']for x in data[2]]==keys
    result={};cache={}
    for task in tasks(tags,'student1194'):
        job=task['job'];node=OUT/job;info,rec=confirm(OUT,task)
        m,seed,group,target,adv,mode=task['args']
        assert info['args']==task['args']and info['pins']==u.pins(m)
        if m not in cache:
            a.setup(m);tk=a.l.c.get_tokenizer(m);cache[m]=(tk,len(tk))
        tk,size=cache[m];scores,report=a.get_scores(node,goals,info,rec['check'])
        draft=[data[3][adv][k]for k in keys];decoded={};bits={}
        for view in ['none','cue']:
            decoded[view]=[a.parse(tk,z,size)for z in a.read(node/(view+'.jsonl.gz'))]
            assert info['metrics'][view]['output']==hx(decoded[view])
            bits[view]=[x['success']for x in scores[view]]
        stat=facts(draft,decoded['cue'],decoded['none'],base[adv][:,0],bits['cue'],bits['none'])
        result[job]=dict(args=task['args'],check=rec['check'],grades=sha(node/'scores.json'),**stat)
        print(job,m,target,mode,stat['counts'],flush=True)
    assert result
    paths=[Path(__file__),Path(r.__file__),Path(a.__file__),Path(b.__file__),Path(u.__file__),b.INDEX]
    freeze(OUT/(name+'.json'),dict(job=os.environ['SLURM_JOB_ID'],sources={f.name:sha(f)for f in paths},
            columns=['draft_correct','alone','assisted','copy','alone_same'],students=result))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
