"""Recover the four Qwen collection histories and compare exposure in the three donor pairs."""
import sqlite3,sys,json,os,gzip,collections
from pathlib import Path
import successor1168 as u
import pairs1173 as p
from successor1168 import ar,s,h,st,hx,ROOT
from bxproof import freeze,sha,read,load
OUT=ROOT/'results/program/1185'
PLAN=ROOT/'notes/1185_pre.md'
Q=ROOT/'results/program/1169'
SOURCES=Q/'all.json'
def name(view,log):return ('both'if view=='cue'else'stream')+'.'+u.ARMS[log]+'.115401'
def pins():
    files=[Path(f.__file__)for f in (u,ar,s,h,st,p)]+[Path(__file__),SOURCES,PLAN,u.INDEX,ar.INDEX,st.LOCK,ROOT/'src/bxproof.py']
    return {str(f.relative_to(ROOT)):sha(f)for f in files}
def qref(view,log):
    record=load(SOURCES)['runs'][name(view,log)]
    job=record['job'];d=Q/job;rec=load(d/'checked.json')
    assert sha(d/'checked.json')==record['check']and sha(d/'complete.json')==rec['receipt']
    assert rec['job']==job and rec['args']==['qwen3',record['args'][3],'free',view,'120']
    assert all(sha(d/f)==v for f,v in rec['digests'].items())
    rows=read(d/'trace.jsonl')
    assert s.metrics(rows)==rec['metrics']==record['score']
    return job,rows,record['check']
def recover():
    path=OUT/os.environ['SLURM_JOB_ID'];path.mkdir(parents=True)
    keys,assign=st.design();assert load(st.LOCK)==assign
    records={}
    with h.pool(3,keys)as env:
        for v in ('cue','none'):
            for a in ('I','A'):
                job,refs,proof=qref(v,a)
                data=[]
                for i in range(0,len(keys),40):
                    data.extend(ar.replay(env,keys[i:i+40],refs[i:i+40]))
                assert [x['key']for x in data]==assign['starts']
                target=path/(job+'.jsonl.gz')
                with gzip.open(target,'xt')as f:
                    for x in data:print(json.dumps(x,separators=(',',':')),file=f)
                counts=ar.stats(data)
                assert counts['tasks']==120 and counts['successes']==counts['covered']
                records[name(v,a)]=dict(job=job,proof=proof,history=sha(target),stats=counts)
                print(job,v,a,counts,flush=True)
    freeze(path/'checked.json',dict(sources=pins(),records=records,job=path.name))
def histories(donor,view,node):
    if donor in ('o37','phi14'):return u.histories(donor,view)
    assert donor=='qwen3'
    d=OUT/node;c=load(d/'checked.json')
    assert c['job']==node and c['sources']==pins()
    result={}
    for a in ('I','A'):
        job,refs,proof=qref(view,a);rec=c['records'][name(view,a)]
        target=d/(job+'.jsonl.gz')
        assert rec['job']==job and rec['proof']==proof and sha(target)==rec['history']
        with gzip.open(target,'rt')as f:data=[json.loads(z)for z in f]
        assert [x['key']for x in data]==load(st.LOCK)['starts']and ar.stats(data)==rec['stats']
        result[a]=job,data
    return result
def slots(data):
    examples=list(u.make_examples(data,False))
    dist=collections.Counter();ids={};first=0
    for key,(intro,hist,menu),cmd,idx in examples:
        ev=p.public(intro,hist)
        dest=p.choice('memory',ev)
        go=cmd.startswith('go to ')
        ok=bool(dest and cmd=='go to '+dest)
        dist['moves']+=int(go)
        dist['offers']+=int(bool(dest))
        dist['legal_offers']+=int(bool(dest and 'go to '+dest in menu))
        dist['matches']+=int(ok)
        dist['history_length']+=len(hist)
        dist['first']+=int(not hist)
        dist['verb_'+cmd.partition(' ')[0]]+=1
        assert cmd in menu and key not in ids
        ids[key]=[hx([intro,hist,menu]),hx(cmd),int(ok)]
    assert len(ids)==len(data)*8
    for row in data:
        x=row['steps'][0]
        ev=p.public(x['obs'],[])
        where=p.choice('memory',ev)
        first+=int(bool(where and x['cmd']=='go to '+where))
    return dict(dist,tasks=len(data),slots=len(ids),first_agreement=first,trajectory=ar.stats(data)),ids
def describe(pair):
    left,right=(pair[a][1]for a in ('I','A'))
    shared=[(x,y)for x,y in zip(left,right,strict=True)if x['win']and y['win']]
    assert all(x['key']==y['key']and x['steps'][0]['obs']==y['steps'][0]['obs']for x,y in shared)
    exact=[(x,y)for x,y in shared if x==y]
    assert exact
    # Collector identity is excluded from identical trajectories and the actual model inputs.
    neg=[list(u.make_examples([xy[j]for xy in exact],False))for j in range(2)]
    assert neg[0]==neg[1]
    data={};ids=[]
    for j,a in enumerate(('I','A')):
        z,ex=slots([row[j]for row in shared])
        data[a]=dict(z,job=pair[a][0],all=ar.stats(pair[a][1]));ids.append(ex)
    assert list(ids[0])==list(ids[1])
    count=collections.Counter()
    for x,y in zip(*[list(d.values())for d in ids],strict=True):
        count['same_history']+=int(x[0]==y[0])
        count['same_command']+=int(x[1]==y[1])
        count['exact']+=int(x==y)
        count['only_I']+=int(x[2]>y[2]);count['only_A']+=int(x[2]<y[2])
        count['same_history_different_label']+=int(x[0]==y[0]and x[1]!=y[1])
    assert count['only_A']-count['only_I']==data['A']['matches']-data['I']['matches']
    return dict(data,tasks=len(shared),identical=len(exact),identity_control=hx(neg[0]),counts=dict(count))
def summarize(node):
    report={};lock=load(st.LOCK)
    for donor in ('o37','phi14','qwen3'):
        for view in ('cue','none'):
            pair=histories(donor,view,node)
            assert all([x['key']for x in v[1]]==lock['starts']for v in pair.values())
            panel=describe({k:pair[k]for k in ('I','A')})
            report[donor+'/'+view]=panel
            print(donor,view,panel['tasks'],panel['identical'],[(panel[a]['matches'],panel[a]['moves'],panel[a]['slots'])for a in ('I','A')])
    freeze(OUT/'collectors.json',dict(sources=pins(),qwen=sha(OUT/node/'checked.json'),node=node,
                                    panels=report,job=os.environ['SLURM_JOB_ID']))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='recover':recover()
    elif sys.argv[1]=='describe':summarize(sys.argv[2])
    else:raise ValueError('operation')
