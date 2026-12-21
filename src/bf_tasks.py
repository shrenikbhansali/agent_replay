"""Metadata eligibility and overlap. Does not import benchmark code. No generated replies or live APIs."""
from api_data import ROOT,OUT,fn,sha,dump,read,write,order
from api_extract import MORE
from api_survey import passes,ok
from collections import Counter,defaultdict
import sys,re,json,math
BASE=ROOT/'external'/'cl-code'/'skills'
DIR=BASE/'ShishirPatil--gorilla'/'berkeley-function-call-leaderboard'/'bfcl_eval'/'data'
HOME=OUT.parent/'berkeley'
def file(name):return HOME/(name+'273.json')
def norm(x):return ' '.join(re.findall('[a-z0-9]+',x.lower()))
def bare(name):return ''.join(norm(name.split('.')[-1]).split())
def signatures(v):return tuple(sorted(norm(k)for k in v['parameters']))
def materialize(path):
    objs=[json.loads(s)for s in path.read_text().splitlines()if s.strip()]
    assert len(objs)==len(set(x['id']for x in objs))
    return {x['id']:x for x in objs}
def valid(x,truth):
    if len(truth)not in (1,2):return 'cardinality'
    if any(len(v)!=1 for v in truth):return 'functions'
    y=[next(iter(v))for v in truth]
    if len(set(y))<len(y):return 'repeat'
    if len(x['question'])!=1 or len(x['question'][0])!=1:return 'dialog'
    q=x['question'][0][0]['content']
    if not isinstance(q,str)or not(6<len(q)<=580):return 'length'
    tools=x['function'];names=[v['name']for v in tools]
    if len(set(names))!=len(names)or not set(y)<=set(names)or not len(names)<=16:return 'pool'
    for t in tools:
        name=t['name']
        if not re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_.]{0,79}',name):return 'name'
        if MORE.search(name)or not ok(t):return 'domain'
        if 'properties' not in t['parameters']or not t['parameters']['properties']:return 'schema'
        if len(dump(t))>2200:return 'length'
    if not passes(q+' '+dump(tools)+' '+dump(truth))or MORE.search(q):return 'domain'
    if any(not isinstance(v[k],dict)or not v[k]or not all(isinstance(c,list)and c for c in v[k].values())
           for v,k in zip(truth,y)):return 'targets'
    for y0,f in zip(truth,y):
        prop=tools[names.index(f)]['parameters']
        if not set(y0[f])<=set(prop['properties']) or not set(prop.get('required',[]))<=set(y0[f]):return 'malformed'
    return None
def similarity(a,b):
    u=len(a|b)
    return 0. if not u else len(a&b)/u
def split():
    HOME.mkdir(parents=True,exist_ok=True)
    stamp=read(BASE/'ShishirPatil--gorilla.json')
    assert stamp['commit']=='6ea57973c7a6097fd7c5915698c54c17c5b1b6c8'
    raw=read(fn('train','tasks'));names=read(fn('train','pages'))
    train_q={norm(v['q'])for v in raw.values()}
    vocab=[set(q.split())for q in sorted(train_q)]
    byname={bare(k)for k in names}
    train_sig={signatures(v)for v in names.values()}
    train_both={(bare(k),signatures(v))for k,v in names.items()}
    tasks={};truth={};tags={};counts={};files={};seen=set()
    for group in ['simple_python','multiple','parallel','parallel_multiple']:
        path=DIR/f'BFCL_v4_{group}.json'
        answers=DIR/'possible_answer'/path.name
        qset=materialize(path);ys=materialize(answers)
        assert set(qset)==set(ys)
        files[group]=[sha(path),sha(answers)]
        c=Counter()
        for u,x in qset.items():
            ori=ys[u]['ground_truth']
            reason=valid(x,ori)
            if reason:c[reason]+=1;continue
            q=x['question'][0][0]['content']
            work=norm(q)
            if work in seen:c['duplicate']+=1;continue
            seen.add(work)
            pages={};req={}
            for item in x['function']:
                k=item['name'];p=item['parameters']
                req[k]=p.get('required',[])
                pages[k]=dict(name=k,description=item['description'],parameters=p['properties'])
            y={f:a for s in ori for f,a in s.items()}
            sim=max(similarity(set(work.split()),s)for s in vocab)
            namehits=sum(bare(k)in byname for k in y)
            same=sum((bare(k),signatures(pages[k]))in train_both for k in y)
            sighits=sum(signatures(pages[k])in train_sig for k in y)
            clean=not namehits and sim<0.75 and work not in train_q
            assert u not in tasks
            tasks[u]=dict(q=q,pages=pages,arity=len(y))
            truth[u]=dict(y=y,required=req)
            tags[u]=dict(group=group,arity=len(y),n=len(pages),clean=clean,name=namehits,same=same,sig=sighits,
                         near=sim,exact=work in train_q)
            c['keep']+=1
        counts[group]=dict(c);print(group,c)
    print('all',len(tasks),'profiles',Counter((v['arity'],v['n']>v['arity'],v['clean'])for v in tags.values()))
    print('overlap',{key:sum(bool(r[key])for r in tags.values())for key in ['name','same','sig','exact','clean']},
          'near',sum(r['near']>=.75 for r in tags.values()))
    print('tools',len({k for x in tasks.values()for k in x['pages']}))
    for k,v in dict(tasks=tasks,y=truth,tags=tags).items():files[k]=write(file(k),v)
    write(file('manifest'),dict(commit=stamp['commit'],hashes=files,counts=counts))
if __name__=='__main__':split()
