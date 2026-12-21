"""Small fixed benchmark splits. Download metadata and inert inputs only."""
import re,sys,json,subprocess
from model_fetch import CURL,digest
from cl_data_info import DEST,ROOT,info
def acquire(key='unifyai/continual-arc'):
    info(key)
    record=DEST/(key.replace('/','--')+'.json')
    cfg=json.loads(record.read_text())
    assert cfg['repo']==key and re.fullmatch('[a-f0-9]{40}',cfg['rev'])
    base='https://huggingface.co/datasets/'+cfg['repo']+'/resolve/'+cfg['rev']+'/'
    folder=DEST/'continual-arc';folder.mkdir(exist_ok=True)
    for d in cfg['files']:
        name=d['rfilename']
        if name!='README.md'and not name.startswith('instances/arc1-small'):continue
        assert '..'not in name and re.fullmatch(r'[\w./-]+',name)
        p=folder/name;p.parent.mkdir(exist_ok=True)
        tmp=p if p.exists()else p.with_suffix('.part')
        if tmp!=p:subprocess.run(CURL+['--output',str(tmp),base+name],check=True)
        gid,h=digest(tmp)
        assert tmp.stat().st_size==d['size']
        assert h==d['lfs']['sha256']if 'lfs'in d else gid==d['blobId']
        if p!=tmp:tmp.rename(p)
        print('verified',name,d['size'],h,flush=True)
if __name__=='__main__':acquire()
