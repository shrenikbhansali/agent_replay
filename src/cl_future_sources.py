"""Inspect public temporal transfer benchmarks. Pin small text-only data locally."""
from cl_data_info import DEST,ROOT
from model_fetch import CURL,digest
from pathlib import Path
import subprocess,re,json
from concurrent.futures import ThreadPoolExecutor

def get(repo):
    src=DEST/(repo.replace('/','--')+'.json')
    cfg=json.loads(src.read_text())
    assert cfg['repo']==repo and re.fullmatch('[a-f0-9]{40}',cfg['rev'])
    assert cfg['card']['license']=='mit'
    prefix='https://huggingface.co/datasets/'+repo+'/resolve/'+cfg['rev']+'/'
    where=DEST/('chronos'if 'Chronos'in repo else 'longmem')
    where.mkdir(exist_ok=True)
    for f in cfg['files']:
        n=f['rfilename']
        if not re.fullmatch(r'README.md|longmemeval_oracle.json|\w+\.jsonl',n):continue
        assert f['size']<20000000
        path=where/n
        tmp=path if path.is_file()else path.with_suffix(path.suffix+'.part')
        if tmp!=path:subprocess.run(CURL+['--output',str(tmp),prefix+n],check=True)
        gid,h=digest(tmp)
        assert f['size']==tmp.stat().st_size
        assert (h==f['lfs']['sha256']if'lfs'in f else gid==f['blobId'])
        if tmp!=path:tmp.replace(path)
        print(n,f['size'],h,flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(2)as ex:list(ex.map(get,['windszzlang/Chronos','xiaowu0162/longmemeval-cleaned']))
