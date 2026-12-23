"""Teach source-specific response rules while preserving correctness under both tags."""
import os,sys,sqlite3
from pathlib import Path
import step1208 as u
from step1208 import ROOT,p,b,a,w,sha,hx,load,freeze,l,put,adapter_digest,CORPORA
OUT=ROOT/'results/program/1212'
PLAN=ROOT/'notes/1212_pre.md'
ARMS=('A','B','balanced','blank')
LETTERS=('A','B')
ADVISERS=u.VIEWS[1:]
VIEWS=('none',)+tuple(tag+'_'+m for m in ADVISERS for tag in LETTERS)
def parse(args):
    m,k,policy=args
    assert m in u.MODELS and k in ('1','2','3')and policy in ARMS
    return m,119300+int(k),policy
def pins(m):
    return {**u.pins(m),**{str(f.relative_to(ROOT)):sha(f)for f in [Path(__file__),PLAN]}}
def prompt(cat,goal,advice,letter):
    msg=a.prompt(cat,goal,advice)
    if letter is None:return msg
    assert letter in LETTERS and advice is not None
    src='\n\nA draft from another solver, which may be wrong\n'
    text=msg[1]['content']
    assert text.count(src)==1
    msg[1]['content']=text.replace(src,'\n\nA draft from solver '+letter+', which may be wrong\n')
    return msg
def dataset(tk,data,seed,policy):
    ids,selector,rank,_=w.condition(data,seed)
    catalog,pool,_,advice,_=data
    assert len(ids)==768 and len(rank)==595
    entries=[];conditions=[];by_label=[0,0]
    for key in ids:
        proposals=[advice[w.MODELS[selector[key]^i]][key]for i in range(2)]
        assert all(x and x!='[no complete query]'for x in proposals)
        assert (proposals[0]!=proposals[1])==(key in rank)
        factual=LETTERS.index(policy)if policy in LETTERS else rank.get(key,0)%2
        conditions.append(factual)
        for tag,letter in enumerate(LETTERS):
            for i,draft in enumerate(proposals):
                text=prompt(catalog,pool[key],draft,None if policy=='blank'else letter)
                target=proposals[i^(tag!=factual)]
                by_label[tag]+=int(target==draft)
                entries.append((letter+str(i)+'/'+key,text,target,1.))
    assert sum(by_label)==4*173+2*595==1882
    if policy in LETTERS:
        assert by_label[LETTERS.index(policy)]==1536
    else:assert sorted(by_label)==[940,942]
    rows=l.tokenize(tk,[entries[i:i+8]for i in range(0,len(entries),8)])
    stats=l.summarize(rows)
    assert stats['n']==stats['mass']==3072 and stats['steps']==384
    groups=[];prompts=[];positions=[]
    for i,row in enumerate(rows):
        pstep=[];step=[]
        for j in range(2):
            key=ids[2*i+j]
            quad=row[j*4:j*4+4]
            assert [t[0]for t in quad]==[t+str(n)+'/'+key for t in LETTERS for n in range(2)]
            for h,(k,x,y,mass)in enumerate(quad):
                assert mass==1 and y[-1]==tk.eos_token_id
                assert l.c.decoded(tk,x+y[:-1]).endswith(entries[8*i+4*j+h][2])
                pstep.append((k,x))
            (x0,x1,x2,x3)=[t[1]for t in quad]
            assert (x0==x2)==(x1==x3)==(policy=='blank')
            assert (x0!=x1)==(x2!=x3)==(key in rank)
            y0,y1,y2,y3=[t[2]for t in quad]
            assert y0==y3 and y1==y2 and (y0!=y1)==(key in rank)
            assert sorted([y0,y1])==sorted([y2,y3])==sorted([y0,y2])==sorted([y1,y3])
            step.append((key,sorted((y0,y1))))
            positions.append([len(t[1])+len(t[2])for t in quad])
        groups.append(step);prompts.append(pstep)
    fixed=dict(order=hx(ids),targets=hx(groups),copies=sum(by_label),steps=len(rows),n=3072,
               supervised_tokens=stats['out'],mass=stats['mass'])
    return rows,dict(fixed=fixed,order=hx(conditions),inputs=hx(prompts),stats=stats,history=hx(rows),
                     maxima=max(map(max,positions)),by_label=by_label)
def batches(tk,data):
    for corpus in CORPORA:
        cat,goals,proposals=u.messages(corpus,data)
        for view in VIEWS:
            letter,helper=(view.split('_')if view!='none'else (None,None))
            texts=[prompt(cat,g,proposals[helper][i]if helper else None,letter)for i,g in enumerate(goals)]
            inputs=l.inputs(tk,texts)
            assert len(inputs)==len(goals) and max(map(len,inputs))+a.CAP<=4096
            yield corpus+'_'+view,corpus,goals,inputs
def test(m):
    a.setup(m)
    tk=l.c.get_tokenizer(m);data=b.resources()
    same={}
    for policy in ARMS:
        rows,ds=dataset(tk,data,119301,policy)
        assert same.setdefault('fixed',ds['fixed'])==ds['fixed']
        if policy!='blank':
            for key in ('stats','inputs'):assert same.setdefault(key,ds[key])==ds[key]
        print(policy,ds['by_label'],ds['maxima'],ds['stats'],flush=True)
    for name,c,g,x in batches(tk,data):
        print(name,len(x),max(map(len,x)),flush=True)
    print('all passed',m,hx(pins(m)),flush=True)
def run(args,job,check):
    m,seed,policy=parse(args)
    if not check:w.strict.setup('strict')
    a.setup(m);node=OUT/job;lock=pins(m)
    budget={'o37':5120,'qwen3':4096,'phi14':3072}[m]
    if check:
        prior=load(node/'complete.json')
        assert prior['job']==job and prior['pins']==lock and prior['args']==args
        assert all(sha(node/q)==v for q,v in prior['digests'].items())
        r=None;tk=l.c.get_tokenizer(m);state=prior['state']
    else:
        node.mkdir(parents=True)
        r=l.init(m,seed,node);r.budget=budget;tk=r.tok
        state={'before':adapter_digest(r)}
    meta=load(node/'environment.json')
    assert meta['base']==load(ROOT/'env'/(m+'.json'))and meta['model']==m and meta['seed']==seed
    assert 'H200'in meta['device']
    data=b.resources();xs,ds=dataset(tk,data,seed,policy)
    files=['environment.json','bill.json']
    if check:
        assert prior['training']==ds
        bill=load(node/'bill.json')
    else:
        print('practice',args,ds,flush=True)
        bill=l.train(r,xs);state['after']=adapter_digest(r)
        put(node/'bill.json',bill)
    assert state['before']!=state['after']and bill['lr']==.0001
    l.checkbill(bill,xs)
    print('weights',args,state,flush=True)
    tests={};decoded={}
    for name,corpus,goals,seqs in batches(tk,data):
        texts,tests[name]=a.generate(node,name,tk,seqs,r)
        if not check:assert state['after']==adapter_digest(r)
        files.append(name+'.jsonl.gz')
        decoded[name]=(corpus,goals,texts)
    assert pins(m)==lock
    info=dict(job=job,args=args,training=ds,state=state,pins=lock,metrics=tests,budget=budget,
              device=meta['device'],digests={q:sha(node/q)for q in files})
    if check:p.prove(node,info,decoded)
    else:freeze(node/'complete.json',info)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test(sys.argv[2])
    elif sys.argv[1]=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(sys.argv[1])
