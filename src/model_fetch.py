"""Download pinned, ungated checkpoints to this project, never upload or load code."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

MODELS = {
    'smol360': ('HuggingFaceTB/SmolLM2-360M-Instruct', 'a10cc1512eabd3dde888204e902eca88bddb4951'),
    'smol17': ('HuggingFaceTB/SmolLM2-1.7B-Instruct', '31b70e2e869a7173562077fd711b654946d38674'),
    'olmo1': ('allenai/OLMo-2-0425-1B-Instruct', '48d788eca847d4d7548f375ad03d3c9312f6139e'),
    'olmo7': ('allenai/OLMo-2-1124-7B-Instruct','470b1fba1ae01581f270116362ee4aa1b97f4c84'),
    'smol3': ('HuggingFaceTB/SmolLM3-3B','a07cc9a04f16550a088caea529712d1d335b0ac1'),
}
ROOT=Path(__file__).resolve().parents[1]
CURL=['curl','--disable','--fail','--silent','--show-error','--location',
      '--connect-timeout','15','--max-time','1200','--retry','4','--retry-delay','2','--proto','=https']


def digest(p):
    gitobj=hashlib.sha1(f'blob {p.stat().st_size}\0'.encode())
    sha=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):
            gitobj.update(b)
            sha.update(b)
    return gitobj.hexdigest(),sha.hexdigest()


def download(name):
    repo,rev=MODELS[name]
    model=ROOT/'models'/name
    model.mkdir(exist_ok=True,parents=True)
    data=json.loads(subprocess.check_output(CURL+[f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true']))
    assert data['sha']==rev and not data['gated']
    meta=dict(repo=repo,revision=rev,model_type=data['config']['model_type'],files={})
    start=time.monotonic()
    for r in sorted(data['siblings'],key=lambda x:x['size']):
        file=r['rfilename']
        if not re.fullmatch(r'(?:(?:generation_config|config|tokenizer|tokenizer_config|special_tokens_map|added_tokens|model\.safetensors\.index|vocab)\.json|tokenizer\.model|chat_template\.jinja|merges.txt|model(?:-[0-9]+-of-[0-9]+)?\.safetensors|LICENSE(?:\.md|\.txt)?|README\.md)',file):
            continue
        path=model/file
        tmp=model/(file+'.part')
        if not path.exists():
            print('Downloading',name,file,r['size'],flush=True)
            if r['size']>100*1024**2:
                from range_fetch import stream
                stream(f'https://huggingface.co/{repo}/resolve/{rev}/{file}',tmp,r['size'])
            else:
                subprocess.run(CURL+['--continue-at','-','--output',str(tmp),f'https://huggingface.co/{repo}/resolve/{rev}/{file}'],check=True)
        p=path if path.exists() else tmp
        assert p.stat().st_size==r['size'], (p,p.stat().st_size,r['size'])
        gid,sha=digest(p)
        assert (sha==r['lfs']['sha256'] if 'lfs' in r else gid==r['blobId']), file
        if p==tmp:
            tmp.replace(path)
        meta['files'][file]={'bytes':r['size'],'sha256':sha}
    assert any(k.endswith('safetensors') for k in meta['files'])
    (ROOT / 'env' / f'{name}.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(f'{name} verified in {time.monotonic()-start:.1f}s', flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+',choices=MODELS)
    for n in p.parse_args().names:
        download(n)
