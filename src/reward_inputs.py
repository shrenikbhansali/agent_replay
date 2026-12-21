"""Fetch pinned public ratings and metadata from NVIDIA using released LFS checksums."""
import requests,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def fetch(name,revision,files):
    url=f'https://huggingface.co/api/datasets/nvidia/{name}/tree/{revision}?recursive=true&expand=true'
    r=requests.get(url,timeout=30); r.raise_for_status()
    lut={p['path']:p for p in r.json()}
    manifest={}
    for f in files:
        info=lut[f]; dest=ROOT/'external'/name/f
        dest.parent.mkdir(exist_ok=True,parents=True)
        if not dest.is_file():
            url=f'https://huggingface.co/datasets/nvidia/{name}/resolve/{revision}/{f}'
            r=requests.get(url,timeout=60); r.raise_for_status()
            v=r.content
        else:v=dest.read_bytes()
        sha256=hashlib.sha256(v).hexdigest()
        assert len(v)==info['size']
        if info.get('lfs'):assert sha256==info['lfs']['oid']
        else:assert hashlib.sha1(f'blob {len(v)}\0'.encode()+v).hexdigest()==info['oid']
        if not dest.exists():dest.write_bytes(v)
        manifest[f]=dict(sha256=sha256,bytes=len(v))
        print(name,f,len(v),sha256)
    meta=ROOT/'env'/(name+'.json')
    value=dict(name=name,ref=revision,files=manifest)
    if meta.exists():assert json.loads(meta.read_text())==value
    else:meta.write_text(json.dumps(value,indent=2)+'\n')
if __name__=='__main__':
    fetch('HelpSteer2','990b2711a36180dd19d9c94b8627844866f8982a',
          ['README.md','train.jsonl.gz','validation.jsonl.gz','preference/preference.jsonl.gz'])
