"""Snapshot only the relevant public JSONL and provenance for transfer."""
from cl_data_info import DEST,ROOT
from model_fetch import CURL,digest
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys,json,re
SRC=DEST/'kyutai--KairosQA.json'
conf=json.loads(SRC.read_text())
assert conf['repo']=='kyutai/KairosQA' and conf['rev'].startswith('43211eda31205a036df7a2428df6903ac5fcb8b2')
F=DEST/'kairos'
def download(f):
    name=f['rfilename']
    assert name in ("README.md","test.jsonl")
    uri='https://huggingface.co/datasets/'+conf['repo']+'/resolve/'+conf['rev']+'/'+name
    to=F/name
    to.parent.mkdir(exist_ok=True,parents=True)
    p=to if to.is_file()else to.with_suffix('.part')
    if p!=to:
        subprocess.run(CURL+['--output',str(p),uri],check=True)
    obj,sha=digest(p)
    assert p.stat().st_size==f['size']
    assert (sha==f['lfs']['sha256'] if 'lfs'in f else obj==f['blobId'])
    if p!=to:p.replace(to)
    print(name,sha,f['size'],flush=True)
if __name__=='__main__':
    keys=sys.argv[1:]or ['README.md','test.jsonl']
    with ThreadPoolExecutor(3)as pool:list(pool.map(download,[q for q in conf['files']if q['rfilename'].startswith(tuple(keys))]))
