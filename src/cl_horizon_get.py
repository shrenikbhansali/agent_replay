"""Snapshot only the relevant public Parquet and provenance for transfer."""
from cl_data_info import DEST,ROOT
from model_fetch import CURL,digest
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys,json,re
SRC=DEST/'stellalisy--HorizonBench.json'
conf=json.loads(SRC.read_text())
assert conf['repo']=='stellalisy/HorizonBench' and conf['rev'].startswith('50941f0')
F=DEST/'horizon'
def download(f):
    name=f['rfilename']
    assert re.fullmatch(r'README\.md|(?:benchmark|sample)/test-\d+-of-\d+\.parquet',name)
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
    keys=sys.argv[1:]or ['README.md','sample/']
    with ThreadPoolExecutor(3)as pool:list(pool.map(download,[q for q in conf['files']if q['rfilename'].startswith(tuple(keys))]))
