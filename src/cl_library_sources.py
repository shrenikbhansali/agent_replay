"""Download public tagged data files only. Never execute source snippets."""
from cl_data_info import DEST,ROOT
from model_fetch import CURL,digest
import re,json,subprocess,shutil
from concurrent.futures import ThreadPoolExecutor
MAN=DEST/'JetBrains--LibEvoBench.json'
FIX=ROOT/'env/libevo.json'
if not FIX.exists():shutil.copy(MAN,FIX)
cfg=json.loads(FIX.read_text())
assert cfg['rev'].startswith('0fdd7fd') and re.fullmatch('[a-f0-9]{40}',cfg['rev'])and cfg['repo']=='JetBrains/LibEvoBench'
dest=DEST/'libevo'
def get(meta):
    name=meta['rfilename']
    if not re.fullmatch(r'(?:[a-z0-9_]+/train-[0-9-]+of-[0-9]+\.parquet|README.md|licenses.json)',name):return
    p=dest/name;p.parent.mkdir(exist_ok=True,parents=True)
    path=p if p.is_file() else p.with_suffix(p.suffix+'.part')
    url='https://huggingface.co/datasets/'+cfg['repo']+'/resolve/'+cfg['rev']+'/'+name
    if path!=p:subprocess.run(CURL+['--output',str(path),url],check=True)
    gid,sha=digest(path)
    assert path.stat().st_size==meta['size']
    assert (sha==meta['lfs']['sha256']if'lfs'in meta else gid==meta['blobId']),name
    if path!=p:path.replace(p)
    print(name,meta['size'],sha,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(3)as e:list(e.map(get,cfg['files']))
    assert len(list(dest.glob('*/*.parquet')))==19
