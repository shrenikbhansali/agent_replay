"""First-turn and follow-up collector. Public questions only, with earlier text from the same interaction."""
from project495 import visible,PUBLIC,ROOT,Path,os,sha,read,write,hashed,public
from drafts import rich,HOME
from collections import Counter
import trial483 as base
from trial483 import tok,params,sys
OUT=ROOT/'results/program/496';DOC=OUT/'board.json'
PREF='Translate this question to SQLite. Use exactly the table and column names below. Return one query only.'
def inputs():
    return list(dict.fromkeys(base.files()+[Path(__file__),PUBLIC,HOME/'manifest.json',ROOT/'notes/496_pre.md']+[
        ROOT/'src'/(n+'.py')for n in ('catalog495','project495','drafts')]))
def board():
    d=read(DOC);assert d['files']=={p.name:sha(p)for p in inputs()}
    return d
def utterance(history):
    return 'Earlier requests in the same conversation:\n'+'\n'.join(f'{i+1}. {q}'for i,q in enumerate(history))
def prompt(schema,ask,history):
    head=PREF
    if history:head+='\nInterpret the last question in the context of the same conversation.\n'+utterance(history)
    return head+'\nSchema:\n'+schema+'\nQuestion: '+ask+'\nSQL:'
def lab(pop):
    m={x['db']:x['prior']for x in pop.values()}
    groups=[]
    for s,n in [('stream',18),('dev',4)]:
        g=sorted([k for k,v in m.items()if v==s],key=lambda k:hashed('496|lab|'+k))
        assert len(g)==(89 if s=='stream'else 22)
        groups.extend(g[:n])
    assert len(set(groups))==22
    return groups
def make():
    from sql_write import pack
    z=visible()['turns'];g=lab(z);v=public()
    fields={b:rich(**v['fields'][b])for b in g};q={};cases={};info=Counter()
    for k,r in z.items():
        b=r['db']
        if b not in g:continue
        turns=r['messages'];ids=[]
        info[r['corpus']+'_dialogs']+=1
        for j,x in enumerate(turns):
            u=hashed(f'496|{k}|{j}');assert u not in q
            q[u]=prompt(fields[b],x,turns[:j]);ids.append(u)
            info[r['corpus']+'_all']+=1
            if j:info[r['corpus']+'_follow']+=1
        cases[k]=dict(**r,ids=ids)
    print('count',len(q),len(cases),info,flush=True)
    stats={}
    for m in ('olmo7','zd'):
        raw=pack(sorted(q.items()),tok(m),3936);stats[m]=dict(inp=sum(len(a)for k,a in raw),longest=max(len(a)for k,a in raw))
    print('tokens',stats)
    assert not DOC.exists()
    print('board',write(DOC,dict(files={p.name:sha(p)for p in inputs()},cases=cases,prompts=q,fields=fields,info=info,stats=stats)))
def paths():
    p=inputs()+[DOC]
    assert len(set(x.name for x in p))==len(p)
    return p
def items():return sorted(board()['prompts'].items())
def launch():base.run('496',DOC,items(),paths(),params('olmo7','D',3731))
def seal(job):
    assert not (OUT/'seal.json').exists()
    a,replies,proof=base.check('496',DOC,items(),paths(),job,tok('olmo7'))
    assert vars(a)==vars(params('olmo7','D',3731))
    assert set(replies)==set(board()['prompts'])and sum(t['inp']for t in replies.values())==board()['stats']['olmo7']['inp']
    print(write(OUT/'seal.json',dict(inputs=base.sources(paths()),run=proof,digest=write(OUT/'responses.json',replies),job=job)))
def locked():
    doc=board();r=read(OUT/'seal.json')
    assert r['inputs']==base.sources(paths())and r['digest']==sha(OUT/'responses.json')
    assert r['run']['digest']==sha(ROOT/'runs'/r['run']['source']/'complete.json')
    return doc,read(OUT/'responses.json')
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='board':paths();make()
    elif sys.argv[1]=='run':launch()
    else:assert sys.argv[1]=='seal';seal(sys.argv[2])
