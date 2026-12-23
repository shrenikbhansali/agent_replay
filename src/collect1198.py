"""Hold a collector's weights fixed while exchanging help when acquiring experience."""
import os,sys,sqlite3,collections,contextlib
from pathlib import Path
from bxproof import ROOT,load,sha,freeze
from trace499 import hx
import student1186 as a
import shopnext1191 as b
PLAN=ROOT/'notes/1198_pre.md'
OUT=ROOT/'results/program/1198'
INDEX=OUT/'inventory.json'
DONORS={'alf':('o37','qwen3','phi14'),'shop':('o37','qwen3')}
SHOPS={'o37':'7928114','qwen3':'7928289'}
VIEWS=('none','cue')
def sources():
    files=[Path(__file__),PLAN,Path(a.__file__),Path(a.log.__file__),Path(a.u.__file__),
           Path(b.__file__),Path(b.o.__file__),a.INDEX,*[b.OUT/v/'checked.json'for v in SHOPS.values()]]
    return {str(f.relative_to(ROOT)):sha(f)for f in files}
def pair(env,donor,arm,subset):
    assert donor in DONORS[env]and arm in ('A','I')and subset in ('common','all')
    data={};who={}
    for v in VIEWS:
        if env=='alf':
            who[v],rows=a.select(donor,v,arm,'all')
        else:
            who[v]=SHOPS[donor];rows=b.select(who[v],donor,arm,v,'all')
        data[v]=rows
    key='key'if env=='alf'else'id'
    ids={v:[z[key]for z in data[v]]for v in VIEWS}
    assert all(len(set(k))==len(k)for k in ids.values())
    common=set(ids['none'])&set(ids['cue'])
    matched={v:[x for x in data[v]if x[key]in common]for v in VIEWS}
    assert [r[key]for r in matched['none']]==[r[key]for r in matched['cue']]
    use=matched if subset=='common'else data
    cnt=dict(shared=len(common),jobs=who,n={v:len(x)for v,x in data.items()},
             tasks={v:hx([r[key]for r in x])for v,x in use.items()})
    def commands(x):
        return x['cmds']if env=='shop'else [e['cmd']for e in x['steps']]
    cnt['same']=sum(commands(x)==commands(y)for x,y in zip(matched['none'],matched['cue'],strict=True))
    cnt['actions']={v:sum(len(commands(r))for r in rows)for v,rows in use.items()}
    if env=='shop':cnt['eligible']={v:sum(sum(r['legal'])for r in rows)for v,rows in use.items()}
    return use,cnt
@contextlib.contextmanager
def selected(env,donor,arm,subset):
    """Provide an explicitly matched set to the original single-history tokenizers."""
    rows,record=pair(env,donor,arm,subset)
    if env=='alf':
        module=a
        def select(d,v,who,group):
            assert (d,who,group)==(donor,arm,subset)
            return record['jobs'][v],rows[v]
    else:
        module=b
        def select(node,d,who,v,group):
            assert (node,d,who,group)==(SHOPS[donor],donor,arm,subset)
            return rows[v]
    original=module.select;module.select=select
    try:yield rows,record
    finally:module.select=original
def training(tk,env,seed,donor,arm,subset,v,mode):
    assert mode in ('none','cue','mix')and v in VIEWS
    with selected(env,donor,arm,subset)as (rows,cnt):
        assert cnt==load(INDEX)['panels']['/'.join((env,donor,arm,subset))]['record']
        if env=='alf':xs,ds=a.dataset(tk,seed,donor,v,arm,subset,mode)
        else:xs,ds=b.dataset(tk,SHOPS[donor],donor,arm,v,subset,mode,seed)
        assert ds['games']==len(rows[v])
        if subset=='common':
            assert ds['stats']['n']==cnt['shared']*(8 if env=='alf'else 10)
        if env=='shop':assert ds['clipped']==0
        return xs,dict(ds,keys=cnt['tasks'][v])
def inventory():
    lock=sources();panels={}
    for env,donors in DONORS.items():
        for donor in donors:
            for arm in ('A','I'):
                for subset in ('common','all'):
                    label='/'.join((env,donor,arm,subset));samples={};align={}
                    with selected(env,donor,arm,subset)as (rows,record):
                        for v in VIEWS:
                            if env=='alf':
                                ex=list(a.u.make_examples(rows[v],False))
                                ids=[k for k,*_ in ex];keys=[hx((k.rsplit('_',1)[0],i))for k,_,_,i in ex]
                                offers=matches=legal=0
                                signatures=[]
                                for k,(intro,hist,menu),cmd,i in ex:
                                    ev=a.log.p.public(intro,hist);dest=a.log.p.choice('memory',ev)
                                    sug='go to '+dest if dest else None
                                    offers+=int(bool(sug));matches+=int(bool(sug)and cmd==sug)
                                    legal+=int(sug in menu)
                                    signatures.append((hx([intro,hist,menu]),hx(cmd),hx(sug),bool(sug),cmd==sug))
                            else:
                                triples,views,mask,stats=b.examples(SHOPS[donor],donor,arm,v,subset,'cue',119101)
                                ids=[k for k,_,_ in triples];keys=[hx((k.rsplit('_',1)[0],i))for k,_,i in triples]
                                offers=stats['offered'];matches=stats['matches'];legal=offers
                                signatures=[]
                                for (_,cmd,_),obs in zip(triples,views,strict=True):
                                    sug=b.w.click(obs['suggestion'])if obs['suggestion']else None
                                    signatures.append((hx(obs),hx(cmd),hx(sug),bool(sug),sug==cmd.lower()))
                            assert len(set(ids))==len(ids)
                            align[v]=dict(zip(ids,signatures,strict=True))
                            samples[v]=dict(n=len(ids),order=hx(ids),matches=matches,offers=offers,
                                  legal=legal,repeats=len(keys)-len(set(keys)),targets=hx(signatures))
                        counts=collections.Counter()
                        if subset=='common':
                            assert samples['none']['order']==samples['cue']['order']
                            for k,x in align['none'].items():
                                y=align['cue'][k]
                                if x[0]!=y[0]:continue
                                counts['same_public']+=1
                                assert x[2:4]==y[2:4]
                                if x[1]==y[1]:continue
                                counts['different_action']+=1
                                if x[4]!=y[4]:counts['solo_follows'if x[4]else'helped_follows']+=1
                        panels[label]=dict(record=record,samples=samples,aligned=counts)
                        if subset=='common':print(label,*record['n'].values(),record['shared'],record['same'],
                            [(x['matches'],x['offers'])for x in samples.values()],dict(counts),flush=True)
    assert lock==sources()
    freeze(INDEX,dict(sources=lock,panels=panels,job=os.environ['SLURM_JOB_ID']))
if __name__=='__main__':
    os.umask(0o077)
    inventory()
