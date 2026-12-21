"""Acquire pinned public documentation and benchmark tables for an offline feasibility audit."""
from cl_data_info import ROOT,DEST
from model_fetch import CURL,digest
from concurrent.futures import ThreadPoolExecutor
import subprocess,json,sys
REVS={2:'ed956dea41521fc4499acbc63f966e0fd3c053ba',3:'7b00a090b35b7293e6efeeb19494207f32b5a9ee'}
FILES={'read':[(2,'README.md'),(3,'README.md'),(2,'column_descriptions.md')],
       'questions':[(2,'benchmark/text/train.csv'),(3,'samples/persona_queries.csv')],
       'test':[(2,'benchmark/text/val.csv'),(2,'benchmark/text/benchmark.csv')]}
def load(pair):
    i,name=pair
    repo=f'bowen-upenn/PersonaMem-v{i}'
    cfg=json.loads((DEST/(repo.replace('/','--')+'.json')).read_text())
    assert cfg['rev']==REVS[i] and cfg['repo']==repo
    assert cfg['card']['license']=={2:'cc-by-4.0',3:'cc-by-nc-4.0'}[i]
    meta,=[f for f in cfg['files']if f['rfilename']==name]
    path=DEST/f'personamem{i}'/name
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path if path.is_file()else path.with_suffix(path.suffix+'.part')
    if path!=tmp:
        base='https://huggingface.co/datasets/'+repo+'/resolve/'+cfg['rev']+'/'
        subprocess.run(CURL+['--output',str(tmp),base+name],check=True)
    gid,sha=digest(tmp)
    assert tmp.stat().st_size==meta['size']
    assert (sha==meta['lfs']['sha256']if'lfs'in meta else gid==meta['blobId'])
    if tmp!=path:tmp.replace(path)
    print(i,name,meta['size'],sha,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(2)as t:list(t.map(load,FILES[sys.argv[1]]))

