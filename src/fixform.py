"""372. Training and inference exercises without judgment prompts."""
from refresh import ROOT,HOME,DEST363 as D,BANK,SEED,get,read,write,sha,public
from pathlib import Path
import sys
OUT=D/'repair372'
TRAIN=('blank','base','adapt','in','out')
CONTROLS=('raw','live')
METHODS=TRAIN+CONTROLS
def stage(k):
    if k in ('base','adapt'):return 'own'
    if k in ('in','out'):return 'fold'
    if k in ('blank','raw','live'):return 'beg'
    raise ValueError(k)
def path(s,r):return OUT/f'input_{s}_{r}.json'
def common():return [ROOT/'notes'/'372_replay_pre.md',ROOT/'src'/'fixform.py',ROOT/'src'/'reviewdata.py',ROOT/'src'/'drafts.py',BANK]
def links(s,r):
    from renew import datafile,verified
    from exercisecheck import manifest
    from siblingcheck import manifest as fold
    p=common()
    if r=='own':return p+[manifest(s)]
    if r=='fold':return p+[fold(s)]
    assert r=='beg'
    return p+[datafile(s),verified(s,'adapt')]
def build(s,r):
    import agent_signals
    from renew import observed,trusted
    from reviewdata import messages,rich
    from exercisecheck import frozen as source
    from siblingcheck import frozen as folded
    w=public();bank=get(BANK)['examples']
    def blank(u):
        row=w['work'][u]
        schema=rich(**w['fields'][row['db']])
        return ('Answer a question with SQLite. Use the exact table and column names from this schema.\n'+schema+
            '\nQuestion: '+row['q']+'\nReturn a single SQLite SELECT query only. End with a semicolon. No Markdown or commentary.')
    def expand(u,z,meta):
        row=w['work'][u];assert (z['sql']is None)==(meta[0]=='parse')
        return next(messages(row['q'],w['fields'][row['db']],meta,z['sql']))
    h={q.name:sha(q)for q in links(s,r)}
    if r=='beg':
        a=observed(s)
        t=trusted(s,'adapt')['records']
        work=a['probe']+a['dev']
        todo={'blank':[[u,blank(u)]for u in work]}
        for g in 'DM':
            j=a['keys'].index('adapt'+g)
            todo[g]=[[u,expand(u,t[g][u],a['obs'][u]['meta'][j])]for u in work]
        return dict(files=h,requests=todo,examples={'blank':[[u,blank(u),sol]for u,q,sol in bank]})
    z=source(s)if r=='own'else folded(s)
    training={}
    for k in TRAIN:
        if stage(k)!=r:continue
        col=z['keys'].index(k+'D')
        training[k]=[[u,expand(u,z['records'][k+'D'][u],z['obs'][u]['meta'][col]),sol]for u,q,sol in bank]
    return dict(files=h,examples=training)
def getdata(s,k):
    w=read(path(s,'beg'));a=stage(k)
    if k in CONTROLS:rows=[]
    elif a=='beg':rows=w['examples'][k]
    else:rows=read(path(s,a))['examples'][k]
    return rows,{v:z for v,z in w['requests'].items()if (k=='blank')==(v=='blank')}
def save(s,r):
    import agent_signals
    from schoollm import tokenize
    from sql_write import pack
    from transformers import AutoTokenizer
    z=build(s,r)
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/('olmo'+s)),trust_remote_code=False,local_files_only=True)
    bank=get(BANK)['examples']
    gold=tokenize(tok,bank)
    for k,t in z['examples'].items():
        b=tokenize(tok,t);assert [(u,y)for u,x,y in b]==[(u,y)for u,x,y in gold]
        print('inputs',s,k,len(t),max(len(x)+len(y)for u,x,y in b),sum(len(x)for u,x,y in b),flush=True)
    for k,t in z.get('requests',{}).items():
        x=pack(t,tok,3936)
        assert len(x)==2680
        print('inference',k,len(t),max(len(p)for u,p in x),sum(len(p)for u,p in x),flush=True)
    OUT.mkdir(exist_ok=True)
    p=path(s,r);assert not p.exists()
    print('frozen',s,r,write(p,z))
if __name__=='__main__':save(*sys.argv[1:])
