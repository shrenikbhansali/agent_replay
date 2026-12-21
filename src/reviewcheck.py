"""352. Verify both extra responses, re-run all six and combine public observations and private fingerprints separately."""
from reviewdata import location,prepared,documents,parts,ROOT,read,write,sha,hashed,HOME,public,generate
from reviewlm import label,sources
from draftcheck import choices,parse
from draftexec import observations,partition,SRC,OUT,bounded,connect,extract,stored_objects,fixed,solve,selftest
from pathlib import Path
import collections,sys,json,zipfile,tempfile,sqlite3
def evidence(m):
    return {p.name:sha(p)for p in sources(m)+[ROOT/'src'/'reviewcheck.py',location(m)/'manifest.json',HOME/f'obs{m}.json']}
def verify(m):
    from transformers import AutoTokenizer
    plan=prepared(m);n=parts(m)
    prompts=read(location(m)/'prompts.json')
    v=public();x=choices(m);o=observations(m)
    assert generate(v,x,o)==(prompts,plan['work'])
    keys=sorted(prompts)
    results={};files={};formats=collections.Counter()
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/('olmo'+m)),local_files_only=True,trust_remote_code=False)
    for j in range(n):
        [p]=(ROOT/'runs').glob(label(m,j,n)+'_*/complete.json');d=p.parent
        stats=read(p);a=read(d/'args.json')
        assert a==dict(study=352,guide='review',model='olmo'+m,total=n,part=j,batch=64 if m=='7'else 96,
                toks=32768 if m=='7'else 49152,limit=160)
        assert stats['inputs']==plan['prompts']
        src=read(d/'hashes.json')
        assert src=={k.name:sha(k)for k in sources(m)}
        assert all(sha(d/'code'/k)==v0 for k,v0 in src.items())
        raw=d/'generations.jsonl'
        assert sha(raw)==stats['records']
        rows=[json.loads(line)for line in raw.open()]
        assert sorted(t['key']for t in rows)==keys[j::n]
        assert stats['subjects']==len(rows)and stats['generated']==sum(len(t['ids'])for t in rows)
        assert stats['exhausted']==sum(not t['eos']for t in rows)and stats['input']==sum(t['inp']for t in rows)
        t=[tok.apply_chat_template([dict(role='user',content=prompts[r['key']])],tokenize=False,add_generation_prompt=True)for r in rows]
        assert list(map(len,tok(t,add_special_tokens=False).input_ids))==[r['inp']for r in rows]
        for r in rows:
            ids=r['ids'];stop=r['eos']
            assert 1<=len(ids)<=160 and ids.count(tok.eos_token_id)==int(stop)
            if stop:assert ids[-1]==tok.eos_token_id
            else:assert len(ids)==160
            q=tok.decode(ids[:-1]if stop else ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            assert q==r['response']
            s,h=parse(q,stop)
            results[r['key']]=dict(sql=s,how=h,eos=stop,inp=r['inp'],out=len(ids))
            formats[h,int(stop)]+=1
        files[d.name]=stats
        print('verified',d.name,len(rows),flush=True)
    assert not set(x)&set(results) and len(x)==len(results)*2
    x.update(results)
    out=location(m)/'items.json'
    assert not out.exists()
    print('parsed',m,len(results),write(out,dict(files=evidence(m),jobs=files,items=x)),formats,flush=True)
    return v,x,o
def allinputs(m):
    v=public();r=prepared(m)
    for u,w in v['work'].items():
        k=r['work'][u];w.update(base=k['base'],actions=w['actions']+k['actions'])
    return v
def ledger(m):
    return dict(files=evidence(m),candidates=sha(location(m)/'items.json'),sqlite=sqlite3.sqlite_version)
def collect(m):
    v,x,o=verify(m)
    v=allinputs(m)
    selftest()
    assert sha(SRC)==v['table']
    first=read(HOME/f'fp_{m}.json')
    assert read(HOME/f'obs{m}.json')['files']==first['files']
    old=first['items']
    dbhash={v['db']:v['sha']for v in read(OUT/'inventory_train.json')}
    bydb=collections.defaultdict(list)
    for u,w in v['work'].items():bydb[w['db']].append((u,w))
    obs={};priv={};spent=0
    hist=collections.Counter();types=collections.Counter();rescue=collections.Counter()
    with tempfile.TemporaryDirectory()as tmp,zipfile.ZipFile(SRC)as z:
        for no,(db,reqs)in enumerate(sorted(bydb.items())):
            p,fp=extract(z,db,Path(tmp));assert fp==dbhash[db]
            c=bounded(connect(p));copy=fixed(c)
            for u,w in reqs:
                s=[x[k]['sql']for k in w['actions']]
                cache={q:solve(c,q) for q in dict.fromkeys(s)}
                spent+=sum(q is not None for q in cache)
                meta,y=zip(*(cache[q]for q in s))
                assert [list(t)for t in meta[:4]]==o[u]['meta']and list(y[:4])==old[u]
                assert partition(y[:4])==o[u]['group']
                hist.update(t[0]for t in meta[4:])
                group=partition(y)
                types[len(set(group[0])-{-1})]+=1
                rescue[bool(any(y[:4])),bool(y[4]),bool(y[5])]+=1
                obs[u]=dict(group=group,meta=meta)
                priv[u]=y
            copy.close();c.close();stored_objects.cache_clear();p.unlink()
    key=ledger(m)
    assert obs.keys()==v['work'].keys()
    for name,data in [('observed',obs),('private',priv)]:
        p=location(m)/(name+'.json');assert not p.exists()
        print('sealed',name,write(p,dict(**key,spent=spent,hist=hist,items=data)))
    print('finished',m,len(priv),hist,types,spent)
    print('repair',rescue)
def data(m):
    v=allinputs(m)
    x=read(location(m)/'items.json')
    o=read(location(m)/'observed.json')
    assert o['files']==x['files']==evidence(m) and o['candidates']==sha(location(m)/'items.json')
    return v,x['items'],o['items']
if __name__=='__main__':collect(*sys.argv[1:])
