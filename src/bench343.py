"""343. Fetch selected data binaries and inspect benchmark schema. No task instructions are executed."""
from shop_world import ROOT,read,sha
from model_fetch import CURL
from pathlib import Path
from collections import Counter
import sys,subprocess
base=ROOT/'external'/'cl-data'
rev=read(base/'csyq--LifelongAgentBench.json')
dir0=base/'skills'/'lab'
def path(name):return dir0/(name+'.parquet')
def download():
    assert rev['repo']=='csyq/LifelongAgentBench' and rev['rev'].startswith('75054b6')
    dir0.mkdir(exist_ok=True,parents=True)
    for name in ('db_bench','knowledge_graph'):
        key=name+'/train-00000-of-00001.parquet'
        item,=[it for it in rev['files']if it['rfilename']==key]
        p=path(name)
        path0=p if p.is_file()else p.with_suffix('.part')
        url='https://huggingface.co/datasets/'+rev['repo']+'/resolve/'+rev['rev']+'/'+key
        if not p.is_file():subprocess.run(CURL+['--output',str(path0),url],check=True)
        assert sha(path0)==item['lfs']['sha256']and path0.stat().st_size==item['size']
        if p!=path0:path0.replace(p)
        print(url,sha(p),p.stat().st_size)
def data(name):
    sys.path.insert(0,str(ROOT/'.parquet'))
    import pyarrow.parquet as pq
    p=path(name)
    item,=[it for it in rev['files']if it['rfilename'].startswith(name+'/')]
    assert sha(p)==item['lfs']['sha256']
    return pq.read_table(p,use_threads=False).to_pylist()
def check():
    for name in ('db_bench','knowledge_graph'):
        rows=data(name);print(name,len(rows),list(rows[0]))
        for k,x in rows[0].items():print(k,type(x).__name__,str(x)[:168])
if __name__=='__main__':dict(download=download,check=check)[sys.argv[1]]()
