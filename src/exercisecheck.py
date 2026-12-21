"""369. Reconstruct current and previous training exercises using only a collector's original verdicts."""
import agent_signals
from exercise import ROOT,D,DATA,OUT,SEED,name,args,files,inputs,sha,read,write,complete
from contextbank import create
from renew import observed,execute,partition,verified_archive
from draftcheck import parse
from refreshcheck import trusted
import json,sys,collections,itertools
VERS=('base','adapt')
WAYS='DM'
BOTH=[v+g for v in VERS for g in WAYS]
def manifest(s):return OUT/f'archive_{s}.json'
def paths(s):return files(s)+[DATA]+[ROOT/'src'/(f+'.py')for f in ('exercisecheck','draftcheck','schoolscore','draftexec','sql_guard','contextbank')]
def frozen(s):
    z=read(manifest(s))
    assert z['files']=={q.name:sha(q)for q in paths(s)}
    return z
def verify_model(tok,s,d,seed=SEED):
    env=read(d/'environment.json')
    assert env['seed']==seed and env['rank']==8 and env['target']=='full'
    assert env['model']==read(ROOT/'env'/f'olmo{s}.json')and tok.eos_token_id>=0
def records(tok,p,requests,cost,batch=64,toks=32768,limit=160):
    from sql_write import pack,batches as chunks
    z=pack(requests,tok,4096-limit)
    case=[json.loads(q)for q in p.open()]
    assert len(case)==len(requests)==cost['n']
    assert [q['uid']for q in case]==[u for u,x in z]and len({u for u,x in z})==len(z)
    assert cost['input']==sum(len(x)for u,x in z)
    assert cost['output']==sum(len(q['ids'])for q in case)
    assert cost['exhausted']==sum(not q['eos']for q in case)
    i=0;uncut=0
    for grp in chunks(z,batch,toks,limit):
        m=len(grp);n=max(len(y['ids'])for y in case[i:i+m])
        uncut+=m*(len(grp[-1][1])+n);i+=m
    assert i==len(z)and cost['uncut']==uncut
    reg={}
    for q,(u,x)in zip(case,z):
        assert q['inp']==len(x)
        ids=q['ids'];end=q['eos']
        assert 1<=len(ids)<=limit and ids.count(tok.eos_token_id)==int(end)
        if end:assert ids[-1]==tok.eos_token_id
        else:assert len(ids)==limit
        text=tok.decode(ids[:-1]if end else ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        assert text==q['response']
        sql,how=parse(text,end)
        reg[u]=dict(sql=sql,how=how,eos=end,inp=len(x),out=len(ids))
    return reg
def verify(tok,s,v,g):
    [p]=(ROOT/'runs').glob(name(s,v,g)+'_*/complete.json')
    d=p.parent;out=read(p);k=sha(p)
    assert out['source']==sha(DATA) and not out['cudnn']and out['output']==sha(d/'outputs.jsonl')
    assert read(d/'args.json')==vars(args(s,v,g))and d.name.endswith('_'+out['job'])
    hashes=read(d/'hashes.json')
    assert hashes=={q.name:sha(q)for q in files(s)}
    assert all(sha(d/'code'/x)==h for x,h in hashes.items())
    verify_model(tok,s,d)
    if v=='adapt':
        base,r=complete(s,v,'fit')
        assert out['adapter']==r['adapter']and out['model']==sha(base/'complete.json')
    return records(tok,d/'outputs.jsonl',inputs(g),out['cost']),dict(run=d.name,key=k,wall=out['elapsed'],peak=out['memory'],cost=out['cost'])
def alias(eq,i):
    assert eq[0][-1]>=0
    if eq[0][i]<0:return 'invalid'
    if eq[0][i]==eq[0][-1]:return 'approved'
    if eq[1][i]==eq[1][-1]:return 'ambiguous'
    return 'wrong'
def audit(s):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/('olmo'+s)),local_files_only=True,trust_remote_code=False)
    v,x,o=verified_archive('7',4)
    a=read(DATA);assert a==create()
    ids=[u for u,q,target in a['examples']]
    assert len(ids)==len(set(ids))==2271
    r=observed(s)
    other=[u for u,y in zip(r['probe'],r['y'])if y]
    assert len(other)==745 and not(set(ids)&set(r['probe']+r['dev']))
    drafts={};costs={}
    for variant,g in itertools.product(VERS,WAYS):
        k=variant+g
        drafts[k],costs[k]=verify(tok,s,variant,g)
    q={k:{u:z['sql']for u,z in h.items()}for k,h in drafts.items()}
    q['old']={u:z for u,question,z in a['examples']}
    runs,count=execute(dict(v,dev=ids),q)
    book={};summary={}
    for u in ids:
        meta,fp=zip(*(runs[u][k]for k in q))
        assert meta[-1][0]=='ok'
        book[u]=dict(meta=meta,eq=partition(fp))
    for split,items,obs,keys in [('archive',ids,book,BOTH),('later',other,r['obs'],r['keys'])]:
        totals={}
        for k in BOTH:
            j=keys.index(k)
            totals[k]=collections.Counter(alias(obs[u]['eq'],j)for u in items)
        for g in WAYS:
            j=keys.index('base'+g);h=keys.index('adapt'+g)
            totals[g+'_change']=collections.Counter(alias(obs[u]['eq'],j)+'_'+alias(obs[u]['eq'],h)for u in items)
        summary[split]=totals
        for k,n in totals.items():
            if k in BOTH:print('status',s,split,k,*[n[f]for f in ['approved','wrong','invalid','ambiguous']],flush=True)
    OUT.mkdir(exist_ok=True);p=manifest(s)
    assert not p.exists()
    print('frozen',s,write(p,dict(files={q.name:sha(q)for q in paths(s)},records=drafts,obs=book,runs=costs,
         calls=count,keys=BOTH,summary=summary)))
if __name__=='__main__':audit(sys.argv[1])
