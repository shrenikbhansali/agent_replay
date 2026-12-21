"""Pinned public research inputs, data files only, checksum checked. See env/cl_data.json."""
from cl_data_info import DEST,ROOT
from model_fetch import CURL,digest
import re,json,sys,subprocess
from concurrent.futures import ThreadPoolExecutor
F=ROOT/'env'/'cl_data.json'
sources={'changes':'wepolyu/temporal-knowledge-conflict','wiki':'saxenan3/temporalwiki-drift-cl',
         'apigen':'argilla/apigen-function-calling'}
if not F.is_file():
    records={key:json.loads((DEST/(repo.replace('/','--')+'.json')).read_text())for key,repo in sources.items()}
    F.write_text(json.dumps(records,indent=2)+'\n')
else:records=json.loads(F.read_text())

def get(key):
    cfg=records[key]
    assert sources[key]==cfg['repo'] and re.fullmatch('[a-f0-9]{40}',cfg['rev'])
    base='https://huggingface.co/datasets/'+cfg['repo']+'/resolve/'+cfg['rev']+'/'
    dest=DEST/key;dest.mkdir(exist_ok=True)
    for meta in cfg['files']:
        name=meta['rfilename']
        if not re.fullmatch(r'(?:(?:data/)?[\w.-]+\.(?:parquet|jsonl|csv)|README.md|LICENSE)',name):continue
        assert '..'not in name
        p=dest/name
        p.parent.mkdir(exist_ok=True)
        path=p if p.is_file() else p.with_suffix(p.suffix+'.part')
        if path!=p:
            subprocess.run(CURL+['--output',str(path),base+name],check=True)
        gid,sha=digest(path)
        assert path.stat().st_size==meta['size']
        assert (sha==meta['lfs']['sha256']if'lfs'in meta else gid==meta['blobId']),(name,path.stat().st_size)
        if path!=p:path.replace(p)
        print(key,name,meta['size'],sha,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(3)as e:list(e.map(get,sys.argv[1:]or records.keys()))

