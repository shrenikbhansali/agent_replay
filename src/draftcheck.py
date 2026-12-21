"""348. Retokenize all public requests and verify generated records. No judging."""
import json,sys,re,collections
import drafts as d
from drafts import ROOT,HOME,read,write,sha,public
def parse(t,eos):
    t=t.strip()
    fences=t.count('\x60\x60\x60')
    if fences:
        if fences!=2:return None,'fence'
        v=re.search(r'\x60{3}(?:sqlite|sql)?\s*(.*?)\s*\x60{3}',t,re.I|re.S)
        if v is None:return None,'fence'
        t=v[1].strip()
    elif not eos and not t.endswith(';'):return None,'cut'
    if not re.match(r'(?:select|with)\b',t,re.I):return None,'format'
    return t,('block'if fences else'plain')
def paths(m):
    return d.code()+[ROOT/'src'/q for q in ('lmcore.py','sql_write.py','draftlm.py')]+[ROOT/'env'/f'olmo{m}.json']
def codes(m):return paths(m)+[ROOT/'src'/'draftcheck.py',ROOT/'notes'/'349_execute_pre.md']
def verify(m):
    from transformers import AutoTokenizer
    manifest=public()
    formats=collections.Counter()
    f=HOME/'prompts.json';prompts=read(f)
    assert all(d.hashed(t)==k for k,t in prompts.items())
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/('olmo'+m)),local_files_only=True,trust_remote_code=False)
    n={'1':3,'7':6}[m]
    keys=sorted(prompts)
    records={};jobs={}
    for i in range(n):
        [sentinel]=(ROOT/'runs').glob(f'draft348_{m}_{i}of{n}_*/complete.json')
        folder=sentinel.parent
        meta=read(sentinel)
        assert meta['inputs']==manifest['prompts']
        src=read(folder/'hashes.json')
        assert src=={p.name:sha(p)for p in paths(m)}
        assert all(sha(folder/'code'/p)==v for p,v in src.items())
        a=read(folder/'args.json')
        assert [a[k]for k in ('study','part','total','limit','model','guide','batch','toks')]==[
            348,i,n,160,'olmo'+m,'public',64 if m=='7'else 96,32768 if m=='7'else 49152]
        shard=folder/'generations.jsonl'
        assert sha(shard)==meta['records']
        rows=[json.loads(line)for line in shard.open()]
        assert len(rows)==meta['subjects'] and sorted(z['key']for z in rows)==keys[i::n]
        assert sum(len(z['ids'])for z in rows)==meta['generated']
        assert sum(z['inp']for z in rows)==meta['input']
        assert sum(not z['eos']for z in rows)==meta['exhausted']
        tests=[tok.apply_chat_template([dict(role='user',content=prompts[z['key']])],tokenize=False,add_generation_prompt=True) for z in rows]
        lengths=list(map(len,tok(tests,add_special_tokens=False).input_ids))
        assert lengths==[z['inp']for z in rows]and max(lengths)<=3936
        for z in rows:
            stop=z['eos'];s=z['ids'];k=z['key']
            assert 1<=len(s)<=160 and s.count(tok.eos_token_id)==int(stop)
            if stop:assert s[-1]==tok.eos_token_id
            else:assert len(s)==160
            text=tok.decode(s[:-1]if stop else s,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            assert text==z['response']
            query,how=parse(text,stop)
            records[k]=dict(sql=query,how=how,eos=stop,inp=z['inp'],out=len(s))
            formats[how,int(stop)]+=1
        jobs[folder.name]=meta
        print('verified',folder.name,meta['subjects'],flush=True)
    assert len(records)==len(keys)==4*len(manifest['work'])
    result=HOME/f'choices{m}.json'
    assert not result.exists()
    key=write(result,dict(files={k.name:sha(k)for k in codes(m)},tasks=sha(HOME/'manifest.json'),jobs=jobs,items=records))
    print('parsed',m,key,len(records),formats,flush=True)
def choices(m):
    r=read(HOME/f'choices{m}.json')
    assert r['files']=={k.name:sha(k)for k in codes(m)} and r['tasks']==sha(HOME/'manifest.json')
    return r['items']
if __name__=='__main__':verify(*sys.argv[1:])
