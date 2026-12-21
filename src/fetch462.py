"""Acquire the selected public training databases. No executable repository code."""
from pathlib import Path
import hashlib,json,os,re,time,sys
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'external/cl-data/bird462'
OUT=ROOT/'results/program/462'
def h(s):return hashlib.sha256(('462|'+s).encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,z):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x')as f:json.dump(z,f,ensure_ascii=False,separators=(',',':'))
    return sha(p)
def manifest():
    a,b=[read(BASE/(s+'.json'))for s in ('data','db')]
    assert a['repo']=='birdsql/bird23-train-filtered' and b['repo']=='CChurney/bird-train-databases'
    assert (a['rev'],b['rev'])==('4068469807b255fcfc0816bdd520946fe460d256','b9d27ff92601076524819d1fd0a72d9e7ff4adcd')
    v=read(ROOT/'results/skills/spider/inventory_train.json')
    excl={t['db']for t in v}|{'cars','university','world'}
    hashes={t['sha']for t in v}
    db={}
    for item in b['tree']:
        s=item['path']
        if not s.endswith('.sqlite')or item['size']>=8*1024**2:continue
        key=s.split('/')[0]
        assert re.fullmatch(r'\w+',key)and s==key+'/'+key+'.sqlite' and key not in db
        if key not in excl and item.get('lfs',{}).get('oid') not in hashes:db[key]=item
    group=sorted(db,key=h)
    [src]=[q for q in a['tree']if q['path']=='data/train-00000-of-00001.jsonl']
    return {'data':a,'db':b},[('data',src,BASE/'private'/'train.jsonl')]+[('db',db[k],BASE/'db'/(k+'.sqlite'))for k in group[:20]]
def good(p,item):
    if not p.is_file()or p.stat().st_size!=item['size']:return False
    if p.name.endswith('.sqlite')or item['path'].endswith('.sqlite'):
        with p.open('rb')as f:
            if f.read(16)!=b'SQLite format 3\0':return False
    if 'lfs' in item:return sha(p)==item['lfs']['oid']
    return hashlib.sha1(('blob '+str(item['size'])+'\0').encode()+p.read_bytes()).hexdigest()==item['oid']
def fetch(args):
    import requests
    source,item,p=args
    if good(p,item):return sha(p)
    cfg=manifest()[0][source]
    url='https://huggingface.co/datasets/'+cfg['repo']+'/resolve/'+cfg['rev']+'/'+item['path']
    p.parent.mkdir(exist_ok=True,parents=True)
    temp=p.with_suffix('.part')
    for attempt in range(4):
        try:
            with requests.get(url,stream=True,timeout=(10,60))as stream:
                if stream.status_code!=200:raise ValueError(stream.status_code)
                with temp.open('wb')as f:
                    for part in stream.iter_content(1<<18):
                        f.write(part)
                        if f.tell()>item['size']:raise ValueError('size')
            assert good(temp,item)
            temp.replace(p)
            print('downloaded',p.name,item['size'],flush=True)
            return sha(p)
        except Exception as e:
            print('retry',attempt,p.name,type(e).__name__,str(e)[:9],flush=True)
            if attempt<3:time.sleep(2**attempt)
    raise ValueError(p.name)
def files():
    return [BASE/'data.json',BASE/'db.json',BASE/'README.md',ROOT/'notes/462_pre.md',Path(__file__)]
def check():
    z=read(OUT/'download.json')
    assert z['files']=={f.name:sha(f)for f in files()}
    _,req=manifest()
    assert z['results']=={p.name:sha(p) for _,item,p in req if good(p,item)}and len(req)==len(z['results'])
    assert not set(z['results'].values())&{t['sha']for t in read(ROOT/'results/skills/spider/inventory_train.json')}
    return req
def run():
    os.umask(0o077)
    a,req=manifest()
    if 'probe'in sys.argv:req=req[:2]
    with ThreadPoolExecutor(max_workers=3)as pool:
        results={p.name:v for (_,item,p),v in zip(req,pool.map(fetch,req))}
    with req[0][2].open()as f:
        print('train fields',sorted(json.loads(next(f)).keys()),'n',1+sum(1 for _ in f))
    if 'probe'in sys.argv:return
    print('verified',write(OUT/'download.json',dict(files={f.name:sha(f)for f in files()},results=results)))
    check()
if __name__=='__main__':run()
