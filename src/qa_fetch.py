"""Pinned public QA inputs and AllenAI post-training checkpoints. No repository code."""
from stats_io import *
from range_fetch import stream
from model_fetch import CURL,digest as check_git
import subprocess
import re
from concurrent.futures import ThreadPoolExecutor

PINS=load(ROOT/'env/qa_raw.json')
SOURCES={'hellaswag':'data/validation','arc':['ARC-Challenge/test','ARC-Easy/test'],'openbook':'main/test',
         'winogrande':'winogrande_xl/validation','boolq':'data/validation',
         'glue':['mnli/validation_matched','mnli/validation_mismatched']}


def fetch(k):
    rec=PINS[k]
    model=rec['kind']=='models'
    name=rec['repo']
    rev=rec['revision']
    assert re.fullmatch('[0-9a-f]{40}',rev) and '/' in name
    if model:assert name.startswith('allenai/OLMo-2-') and rec['license']=='apache-2.0'
    dest=ROOT/'models'/k if model else ROOT/'external/qa'/k
    dest.mkdir(exist_ok=True,parents=True)
    keep=SOURCES.get(k,[])
    if isinstance(keep,str):keep=[keep]
    files={}
    for u in sorted(rec['files'],key=lambda r:r['size']):
        file=u['rfilename']
        if model:
            if not re.fullmatch(r'(?:README\.md|(?:generation_config|config|tokenizer|tokenizer_config|special_tokens_map|vocab|pytorch_model\.bin\.index)\.json|merges\.txt|pytorch_model(?:-[0-9]+-of-[0-9]+)?\.bin)',file):continue
        elif file!='README.md' and not (file.endswith('.parquet') and any(file.startswith(key+'-') for key in keep)):continue
        assert '..' not in file and not file.startswith('/')
        p=dest/file
        temp=p.with_suffix(p.suffix+'.part')
        p.parent.mkdir(parents=True,exist_ok=True)
        url='https://huggingface.co/'+('' if model else 'datasets/')+name+'/resolve/'+rev+'/'+file
        if not p.exists():
            print(k,file,u['size'],flush=True)
            if u['size']>100*1024*1024:
                stream(url,temp,u['size'],threads=4)
            else:
                subprocess.run(CURL+['--output',str(temp),url],check=True)
        obj=p if p.exists() else temp
        assert obj.stat().st_size==u['size']
        gid,sha=check_git(obj)
        assert (sha==u['lfs']['sha256'] if 'lfs' in u else gid==u['blobId']),(k,file)
        if obj==temp:temp.replace(p)
        files[file]={'bytes':u['size'],'sha256':sha}
    if model:assert any(s.endswith('.bin') for s in files)
    else:assert len(files)==1+len(keep)
    manifest=dict(repo=name,revision=rev,files=files)
    if model:
        assert load(dest/'config.json')['model_type']=='olmo2'
        manifest['model_type']='olmo2'
    p=ROOT/'env'/((k if model else 'qa_'+k)+'.json')
    if p.exists():assert load(p)==manifest
    else:p.write_text(json.dumps(manifest,indent=2)+'\n')
    print('verified',k,flush=True)


if __name__=='__main__':
    keys=sys.argv[1:]
    with ThreadPoolExecutor(2) as pool:list(pool.map(fetch,keys))
