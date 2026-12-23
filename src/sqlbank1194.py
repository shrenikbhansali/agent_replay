"""Make Spider training cases, separated from the hidden evaluation scores."""
import sqlite3,sys,os,collections
from pathlib import Path
from trace499 import ROOT,hx,put
from bxproof import load,freeze,sha,confirm,tasks
import draft1193 as a
OUT=ROOT/'results/program/1194'
PLAN=ROOT/'notes/1194_pre.md'
INDEX=OUT/'index.json'
BANK=OUT/'lessons.json'
ADVICE=OUT/'advice.json'
TAG='bx069'
MODELS=('o37','qwen3')
def pins():
    return {str(f.relative_to(ROOT)):sha(f)for f in
            [Path(__file__),PLAN,Path(a.__file__),a.d.AUDIT,a.d.OUT/'checked.json',
             ROOT/'jobs'/(TAG+'.json'),ROOT/'src/bxproof.py',ROOT/'src/cx937.py']}
def sources():
    z=list(tasks([TAG],'draft1193'))
    assert len(z)==2 and tuple(x['args'][0]for x in z)==MODELS
    return z
def proposals():
    goals=a.d.inputs()['goals']
    reports={};texts={};passed={};metadata={}
    for t in sources():
        m=t['args'][0]
        info,rec=confirm(a.OUT,t);node=a.OUT/t['job']
        assert info['pins']==a.pins(m)and info['args']==[m,'119301']
        vals,metrics=a.get_scores(node,goals,info,rec['check'])
        tk=a.l.c.get_tokenizer(m);size=len(tk)
        outputs=a.read(node/'draft.jsonl.gz')
        raw=[a.parse(tk,y,size)for y in outputs]
        assert hx(raw)==info['metrics']['draft']['output']
        assert len(raw)==len(goals)
        texts[m]={g['id']:x or '[no complete query]'for g,x in zip(goals,raw,strict=True)}
        passed[m]={g['id']for g,x in zip(goals,vals['draft'],strict=True)if g['pool']=='fit'and x['success']}
        metadata[m]=dict(rec,receipt=sha(node/'scores.json'))
        reports[m]=metrics['scores']['draft']['fit']
    return goals,texts,passed,metadata,reports
def ranked(items,keys):
    db=collections.defaultdict(list)
    for x in items:
        if x['id']in keys:db[x['db']].append(x['id'])
    out=[]
    for name,ids in db.items():
        for k,i in enumerate(sorted(ids,key=lambda i:hx([1193,'sample',i]))):
            out.append((k,hx([1193,'db',name]),i))
    result=[i for k,f,i in sorted(out)]
    assert len(result)==len(keys)==len(set(result))
    return result
def make():
    base=load(a.d.AUDIT);other=load(a.d.OUT/'checked.json')
    assert base.pop('job')!=other.pop('job')and base==other
    goals,texts,valid,meta,reports=proposals()
    fit=[x for x in goals if x['pool']=='fit']
    db={x['id']:x['db']for x in fit};all_keys=set(db)
    ref=a.d.secret()['gold']
    bank={};counts={}
    def subset(name,keys,what,count=None):
        order=ranked(fit,keys)
        n=min(768,len(order))if count is None else count
        n-=n%8
        assert n>0
        use=order[:n]
        rows=[]
        for i in use:
            targets=dict(ref=ref[i]['query'])
            for m in what:
                assert i in valid[m]
                targets[m]=texts[m][i]
            rows.append(dict(id=i,target=targets))
        bank[name]=rows
        comparisons={}
        for j,lhs in enumerate(['ref',*what]):
            for rhs in ['ref',*what][j+1:]:
                comparisons[lhs+'_'+rhs]=sum(z['target'][lhs]==z['target'][rhs]for z in rows)
        counts[name]=dict(support=len(order),n=n,db=len(set(db[i]for i in use)),empty=sum(ref[i]['empty']for i in use),
                       identical=comparisons,fingerprint=hx(use))
        return n
    for m in MODELS:
        n=subset(m,valid[m],[m])
        subset(m+'_all',all_keys,[],n)
    subset('both',set.intersection(*(valid[m]for m in MODELS)),list(MODELS))
    print('fit',reports,'lessons',counts,flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    for p,z in [(ADVICE,texts),(BANK,bank)]:
        if p.exists():assert load(p)==z
        else:put(p,z)
    summary=dict(sources=pins(),metadata=meta,fit=reports,stats=counts,files={p.name:sha(p)for p in (ADVICE,BANK)})
    if INDEX.exists():
        prev=load(INDEX)
        assert prev.pop('job')!=os.environ['SLURM_JOB_ID']and prev==summary
        freeze(OUT/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],**summary))
    else:freeze(INDEX,dict(job=os.environ['SLURM_JOB_ID'],**summary))
def resources():
    data=a.d.inputs();rec=load(INDEX)
    assert pins()==rec['sources']and all(sha(p)==rec['files'][p.name]for p in (ADVICE,BANK))
    lessons=load(BANK);advice=load(ADVICE)
    pool={x['id']:x for x in data['goals']if x['pool']=='fit'}
    test=[x for x in data['goals']if x['pool']=='probe']
    assert len(pool)==1990 and len(test)==1063 and not set(pool)&{x['id']for x in test}
    assert all(row['id']in pool for group in lessons.values()for row in group)
    return data['catalog'],pool,test,advice,lessons
if __name__=='__main__':
    os.umask(0o077);make()
