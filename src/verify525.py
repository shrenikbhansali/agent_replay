"""Independently repeat every shopping trajectory and derive paired, terminal results after the lock."""
import sqlite3,csv
from read525 import *
from home519 import choices,ALPHA
def origin(m,v,j):
    if m=='fixed':
        assert v=='scripts'
        return OUT/'fixed'
    return ROOT/'runs'/(name(m,v)+'_'+j)
def validate(m,v,j,target):
    d=origin(m,v,j);doc=load(d/'complete.json')
    assert doc['pins']==proofs()and doc['order']==hx(list(target))and doc['job']==j
    assert sha(d/'paths.jsonl')==doc['path']
    assert doc['modes']==(list(SCRIPTS)if m=='fixed'else MODES[v])
    assert doc['server']['n']==len(doc['modes'])*len(target)
    if m=='fixed':return d,doc,None
    from transformers import AutoTokenizer
    assert m==doc['model']and v==doc['which']
    assert load(d/'args.json')==dict(m=m,v=v,k=10525)
    files=[ROOT/'src/lmcore.py',*scripts()]
    assert len({f.name for f in files})==len(files)
    assert load(d/'hashes.json')=={f.name:sha(f)for f in files}
    assert all(sha(d/'code'/f.name)==sha(f)for f in files)
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/f'env/{m}.json')and env['rank']==8 and env['seed']==10525
    assert env['target']=='full'and env['choices']==choices(m)and env['ids']==ALPHA['ids'][m]
    tr=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),trust_remote_code=False,local_files_only=True)
    return d,doc,tr
def rebuild(raw,tr,collect=None):
    def receive(need,games):
        result={}
        for i,ev in need.items():
            idx=len(games[i].events)
            old=raw[i]['events'][idx]
            p,text=prompt525(ev,tr)
            ans=answer(ev,p,old.get('rec'))
            if collect is not None:collect(i,ev,p,text,ans)
            result[i]=ans
        return result
    return receive
def measure(uid,mode,result):
    act=result['actions'];dec=result['events'];score=result['reward'];op=result['stats']
    assert len(act)<=CAP and 0<=score<=1 and result['exact']==int(score==1)
    done=result['reason']=='submitted'
    assert (done and act[-1][0]=='click[buy now]'and act[-1][-1]and act[-1][-2]==score)or(not done and score==0)
    assert all(r==0 and not d for _,_,r,d in act[:len(act)-int(done)])
    assert sum(v['task']=='open'for v in dec)<=1
    opens=[x for x in dec if x['task']=='open'];reads=[x['rec']for x in dec if 'rec'in x]
    return dict(case=hx(uid),mode=mode,end=result['reason'],head=hx([v['state']for v in opens]),
        choice=opens[0]['which']if opens else -1,
        reward=score,exact=int(score==1),near=int(score>=.9),settled=int(done),steps=len(act),queries=sum(a[0].startswith('search[')for a in act),
        clicks=sum(a[0].startswith('click[')for a in act),options=sum(x['task']=='option'for x in dec),
        calls=len(reads),tokens=sum(x['tokens']for x in reads),padded=sum(x['padded']for x in reads),
        clipped=sum(x.get('clip',0)for x in dec),fallback=sum('fallback'in x for x in dec),
        **{k:op.get(k,0)for k in ('listings','empty_titles','previews','visible','groups','unbound','ambiguous',
                              'unreachable','skipped_at_cap','same_text')})
def write(path,table):
    with path.open('x')as f:
        out=csv.DictWriter(f,fieldnames=list(table[0]));out.writeheader();out.writerows(table)
    return sha(path)
def panels(rows,modes):
    fields=list(rows[0])[list(rows[0]).index('reward'):]
    return [dict(mode=mode,n=len(b),full=sum(x['exact']for x in b),**{f:statistics.mean(x[f]for x in b)for f in fields})
            for mode in modes if (b:=[x for x in rows if x['mode']==mode])]
def validate_rows(d,doc,tr,target,collector=None):
    keys=list(target);allrows=[]
    t=time.monotonic()
    with shop()as w,(d/'paths.jsonl').open()as f:
        for off in range(0,len(keys),48):
            block={k:target[k]for k in keys[off:off+48]}
            for mode in doc['modes']:
                raw=[]
                for k in block:
                    uid,m,data=json.loads(next(f));assert (k,mode)==(uid,m);raw.append(data)
                r=None if collector is None else collector(block,mode,raw)
                fresh=run_batch(w,block,mode,rebuild(raw,tr,r))
                assert hx(raw)==hx(fresh),(off,mode)
                allrows.extend(measure(k,mode,x)for k,x in zip(block,fresh))
            print('verified',off,len(allrows),round(time.monotonic()-t,1),flush=True)
        assert not f.read().strip()
    assert w.summary==doc['server']
    if tr:
        z=len(tr.encode(render(tr,'Choose a command.'),add_special_tokens=False))
        assert doc['counts']['eval']==z+sum(r['tokens']for r in allrows)
        assert doc['counts']['eval_padded']==((z+7)//8)*8+sum(r['padded']for r in allrows)
        assert doc['counts']['steps']==doc['counts']['train']==0
    return allrows
def grade(m,v,j):
    t=time.monotonic();target=goals()
    d,doc,tr=validate(m,v,j,target)
    allrows=validate_rows(d,doc,tr,target)
    table=panels(allrows,doc['modes'])
    dest=OUT/m/v;dest.mkdir(parents=True,exist_ok=False)
    out={k:write(dest/k,s)for k,s in [('summary.csv',table),('episodes.csv',allrows)]}
    print(put(dest/'graded.json',dict(model=m,part=v,origin=j,seconds=time.monotonic()-t,grader=sha(Path(__file__)),
             receipt=sha(d/'complete.json'),files=out,n=len(allrows),job=os.environ['SLURM_JOB_ID'])))
    for x in table:print('total',x)
if __name__=='__main__':
    os.umask(0o077);grade(*sys.argv[1:])

