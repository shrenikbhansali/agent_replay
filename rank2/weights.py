"""Pin public task-model releases. No custom model code. Never stage weights in Git."""
from pathlib import Path
import os, json, requests, time, shutil, argparse
from rank2.acquire import PRIVATE, ROOT, sha

MODELS={
 'tulu':('Llama-3.1-Tulu-3-8B-RM','84e607acab8adab64fa8cdaa26a9391d28362802'),
 'q17':('Qwen3-1.7B','e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc'),
 'l1':('Llama-3.2-1B','b755d39d962b7f92117cfe386d8943cf691f16fb'),
 'q4':('Qwen3-4B','fd958fef475f323f4e6b195930e3dd918485c668'),
 'l3':('Llama-3.2-3B','beafe5f2e6a275ce8c556f68f2d82de7fefbc3d8'),
}
def verify(tag,check_weights=True):
    home=PRIVATE/'models'/tag
    lock=json.loads((ROOT/f'rank2/evidence/{tag}_lock.json').read_text())
    assert lock['revision']==MODELS[tag][1]
    for name,rec in lock['files'].items():
        if name.endswith('.safetensors') and not check_weights:continue
        assert (home/name).stat().st_size==rec['bytes'] and sha(home/name)==rec['sha256']
    return home

def get(tag,with_weights):
    model,rev=MODELS[tag]
    repo='allenai/'+model if tag=='tulu' else 'Skywork/Skywork-Reward-V2-'+model
    r=requests.get('https://huggingface.co/api/models/'+repo+'/revision/'+rev+'?blobs=true',timeout=30)
    r.raise_for_status()
    j=r.json()
    assert j['sha']==rev and j.get('gated') is False
    home=PRIVATE/'models'/tag
    home.mkdir(parents=True,exist_ok=True)
    sources={}
    for obj in j['siblings']:
        f=obj['rfilename']
        if '/' in f or not f.endswith(('.json','.jinja','.safetensors','merges.txt')):continue
        assert Path(f).name==f
        lfs=obj.get('lfs',{}).get('sha256')
        ref=lfs or obj['blobId']
        algo='sha256' if lfs else 'sha1'
        path=home/f
        temp=home/(f+'.partial')
        def check(p):
            assert p.stat().st_size==obj['size'] and sha(p,algo)==ref
        if f.endswith('.safetensors') and not with_weights:
            assert lfs
            sources[f]=dict(sha256=lfs,bytes=obj['size'])
            continue
        if not path.exists():
            for k in range(3):
                try:
                    with requests.get('https://huggingface.co/'+repo+'/resolve/'+rev+'/'+f,timeout=(20,150),stream=True) as resp:
                        resp.raise_for_status()
                        with temp.open('wb') as fp:
                            for chunk in resp.iter_content(1<<22):fp.write(chunk)
                    check(temp)
                    temp.replace(path)
                    break
                except (requests.RequestException,AssertionError) as e:
                    if k==2:raise RuntimeError(f'{tag} {f} {type(e).__name__}') from None
                    time.sleep(3*(k+1))
        check(path)
        sources[f]=dict(sha256=sha(path) if not lfs else ref,bytes=obj['size'])
        print(tag,f,'verified',flush=True)
    assert any(k.endswith('.safetensors') for k in sources)
    lock=ROOT/f'rank2/evidence/{tag}_lock.json'
    out=dict(model=repo,revision=rev,files=sources)
    if lock.is_file(): assert json.loads(lock.read_text())==out
    else: lock.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument('tag',choices=MODELS.keys())
    ap.add_argument('--weights',action='store_true')
    a=ap.parse_args()
    get(a.tag,a.weights)
