"""Verify all responses and commit a single attempted answer in the local convention test."""
from gen469 import *
from exercisecheck import verify_model,records
from panelverify import tokenizer
from world465 import write
from collections import Counter
def paths():
    return {p.name:sha(p)for p in files()+[DOC,Path(__file__),ROOT/'src/exercisecheck.py',ROOT/'src/draftcheck.py']}
def dest(s):return OUT/s
def seal(s,jobids):
    y=dest(s);assert not (y/'seal.json').exists()
    tr=tokenizer(s);doc=load();batch=requests(doc)
    gen={};runs=[]
    for j in jobids:
        [f]=(ROOT/'runs').glob(f'local469_{s}_*_'+j+'/complete.json')
        d=f.parent;z=read(f);raw=read(d/'args.json')
        a=args(raw['s'],raw['k'],raw['v'])
        assert raw==vars(a)and tag(a)+'_'+j==d.name and a.s==s
        assert z['job']==j and z['board']==sha(DOC)
        verify_model(tr,s,d,a.k)
        pins=read(d/'hashes.json')
        assert pins=={p.name:sha(p)for p in files()}and all(sha(d/'code'/n)==sig for n,sig in pins.items())
        for v in a.v:
            key=v+str(a.k);assert key not in gen
            p=d/(v+'.jsonl');info=z['arms'][v]
            assert info['output']==sha(p)and info['proof']==proof(a,v)[1]
            gen[key]=records(tr,p,batch,info['cost'],batch=a.batch,toks=a.budget,limit=a.limit)
            assert set(gen[key])==set(doc['ids'])
        runs.append(dict(name=d.name,sha=sha(f),gpu=read(d/'environment.json')['gpu'],total=z['seconds']))
        print('verified',d.name,flush=True)
    assert set(gen)=={v+str(k)for v in 'DMX' for k in SEEDS}|{'B3731'}
    print('complete',write(y/'seal.json',dict(inputs=paths(),actors=runs,responses=write(y/'responses.json',gen))))
def verify(s):
    y=dest(s);a=read(y/'seal.json')
    assert a['inputs']==paths()
    for r in a['actors']:assert sha(ROOT/'runs'/r['name']/'complete.json')==r['sha']
    assert a['responses']==sha(y/'responses.json')
    return read(y/'responses.json')
if __name__=='__main__':
    os.umask(0o077);seal(sys.argv[1],sys.argv[2:])
