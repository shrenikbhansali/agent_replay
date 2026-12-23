"""Pin public benchmark checkpoints and stage weights only on the job's temporary disk."""
from pathlib import Path
import hashlib,json,os,re,subprocess,sys,shutil,contextlib,tempfile,concurrent.futures
ROOT=Path(__file__).resolve().parents[1]
PINS={
 'q257':('Qwen/Qwen2.5-7B-Instruct','a09a35458c702b33eeacc393d103063234e8bc28',15242788168,'qwen2'),
 'q2514':('Qwen/Qwen2.5-14B-Instruct','cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8',29551669999,'qwen2'),
 'q314':('Qwen/Qwen3-14B','40c069824f4251a91eefaf281ebe4c544efd3e18',29552584193,'qwen3')}
def sha(f):
    with f.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def get(m,name,dest,n,ref=None):
    assert dest.name==name and '/'not in name and '..'not in name
    if not dest.exists():
        repo,rev=PINS[m][:2]
        partial=dest.with_suffix(dest.suffix+'.part')
        subprocess.run(['curl','--fail','--silent','--show-error','--location','--max-time','2400',
                        '--connect-timeout','20','--retry','4','--retry-delay','3','-C','-','-o',str(partial),
                        f'https://huggingface.co/{repo}/resolve/{rev}/{name}'],check=True)
        assert partial.stat().st_size==n
        if ref is not None:assert sha(partial)==ref
        partial.rename(dest)
    else:assert dest.stat().st_size==n and (ref is None or sha(dest)==ref)
def prepare(m):
    repo,rev,n,mode=PINS[m]
    meta=json.loads(subprocess.check_output(['curl','-fsSL','--retry','3','--max-time','60',
        f'https://huggingface.co/api/models/{repo}/tree/{rev}']))
    keep=[v for v in meta if re.fullmatch(r'(?:config\.json|generation_config\.json|merges\.txt|vocab\.json|'
          r'tokenizer(?:_config)?\.json|model\.safetensors\.index\.json|model-\d{5}-of-\d{5}\.safetensors)',v['path'])]
    assert sum(v['size']for v in keep)==n
    local=ROOT/'models'/m;local.mkdir(parents=True,exist_ok=True);files={}
    for v in keep:
        name=v['path'];dest=local/name
        if name.endswith('.safetensors'):
            digest=v['lfs']['oid'];assert re.fullmatch('[0-9a-f]{64}',digest)
        else:
            get(m,name,dest,v['size'])
            digest=sha(dest)
            if 'lfs'in v:assert v['lfs']['oid']==digest
            else:assert hashlib.sha1(b'blob '+str(v['size']).encode()+b'\0'+dest.read_bytes()).hexdigest()==v['oid']
        files[name]=dict(bytes=v['size'],sha256=digest)
    weights=set(json.loads((local/'model.safetensors.index.json').read_text())['weight_map'].values())
    assert weights=={k for k in files if k.endswith('.safetensors')}
    assert json.loads((local/'config.json').read_text())['model_type']==mode
    out=ROOT/'env'/(m+'.json')
    rec=dict(repo=repo,revision=rev,model_type=mode,files=files)
    if out.exists():assert json.loads(out.read_text())==rec
    else:
        with out.open('x')as f:json.dump(rec,f,indent=2,sort_keys=True);print(file=f)
    print(m,'verified metadata and tokenizer',len(weights),'weight shards pinned',flush=True)
def local_check(m):
    pin=ROOT/'env'/(m+'.json');meta=json.loads(pin.read_text())
    repo,rev,n,mode=PINS[m]
    assert (meta['repo'],meta['revision'],meta['model_type'])==(repo,rev,mode)
    assert sum(v['bytes']for v in meta['files'].values())==n
    for name,info in meta['files'].items():
        if name.endswith('.safetensors'):continue
        assert sha(ROOT/'models'/m/name)==info['sha256']
    return pin,meta
@contextlib.contextmanager
def stage(m):
    if m not in PINS:
        yield ROOT
        return
    pin,meta=local_check(m)
    with tempfile.TemporaryDirectory(prefix='bench1179_')as temp:
        path=Path(temp);assert shutil.disk_usage(path).free>PINS[m][2]+(5<<30)
        (path/'env').mkdir();(path/'env'/pin.name).symlink_to(pin)
        base=path/'models'/m;base.mkdir(parents=True)
        def fetch(item):
            name,info=item;dest=base/name
            if name.endswith('.safetensors'):get(m,name,dest,info['bytes'],info['sha256'])
            else:dest.symlink_to(ROOT/'models'/m/name)
            return name
        with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:
            for k in pool.map(fetch,meta['files'].items()):
                if k.endswith('.safetensors'):print('validated',m,k,flush=True)
        yield path
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:prepare(m)
