"""Reconstruct intake prompts and all tool calls before allowing evaluation."""
from intake493 import ROOT,OUT,sha,read,write,Path,os,sys,digest,DOC,params,files,name,token,CAP,participants,start,begin,finish,request,user,reset,checked,fixture,Counter
def target(job):return OUT/job
def pins():return {x.name:sha(x)for x in files()+[Path(__file__)]}
def found(job):
    [f]=(ROOT/'runs').glob('intake493_*_'+job+'/complete.json');d=f.parent
    n=read(d/'args.json');a=params(n['model']);z=read(f)
    assert vars(a)==n and z['job']==job and d.name==name(a)+'_'+job
    assert z['inputs']==sha(DOC)and z['output']==sha(d/'turns.json')
    pins=read(d/'hashes.json')
    assert pins=={p.name:sha(p)for p in files()}and all(sha(d/'code'/p)==v for p,v in pins.items())
    return d,a,z
def validate(t,x,meta,e,role='user'):
    ids=e['ids']
    assert e['role']==role and e['context']==meta and 1<=len(ids)<=CAP[role]
    assert len(x)==e['inp']<=e['batch_input']<=4096-CAP[role]
    assert len(ids)<=e['batch_output']<=CAP[role]
    assert ids.count(t.eos_token_id)==int(e['eos'])
    if e['eos']:assert ids[-1]==t.eos_token_id
    else:assert len(ids)==CAP[role]
    assert t.decode(ids[:-1]if e['eos']else ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)==e['text']
def seal(job):
    fixture();checked()
    d,a,z=found(job);missions=participants();records=read(d/'turns.json')
    assert z['roster']==digest(list(records)) and list(records)==list(missions)and len(records)==28
    db=reset();tr=token(a.model);total=Counter()
    for k,r in records.items():
        h=start()
        for e in r['turns']:
            begin(h);x,c=request(tr,'user',user(missions[k]),h['dialog'])
            validate(tr,x,c,e)
            finish(h,e,db)
        assert h==r and h['stop']and len(h['turns'])<=4
        total.update(h['bill'])
    assert dict(total)==z['used']
    print('sealed',write(target(job)/'seal.json',dict(job=job,run=d.name,receipt=sha(d/'complete.json'),
             source=pins(),charges=dict(total))))
def locked(job):
    d,a,z=found(job);p=read(target(job)/'seal.json')
    assert p['source']==pins()and p['receipt']==sha(d/'complete.json')and p['job']==job and p['run']==d.name
    return p,a,read(d/'turns.json')
if __name__=='__main__':
    os.umask(0o077);seal(sys.argv[1])
