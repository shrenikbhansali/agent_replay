"""Pin public text datasets for task eligibility. No Hub scripts or tool calls are run."""
from cl_data_info import DEST,ROOT,info
from model_fetch import CURL,digest
import sys,subprocess,json,re
from concurrent.futures import ThreadPoolExecutor
SOURCES={'ace':'Team-ACE/ToolACE','mt':'Salesforce/APIGen-MT-5k','glaive':'glaiveai/glaive-function-calling-v2',
         'taskbench':'microsoft/Taskbench','xlam':'Salesforce/xlam-function-calling-60k'}
def get(key):
    name=SOURCES[key]
    fp=DEST/(name.replace('/','--')+'.json')
    if not fp.exists():info(name)
    cfg=json.loads(fp.read_text())
    assert cfg['repo']==name and re.fullmatch('[0-9a-f]{40}',cfg['rev'])
    prefix='https://huggingface.co/datasets/'+name+'/resolve/'+cfg['rev']+'/'
    dest=DEST/'skills'/key;dest.mkdir(exist_ok=True,parents=True)
    for f in cfg['files']:
        n=f['rfilename']
        if not re.fullmatch(r'README\.md|[\w./-]+\.jsonl?',n)or '..'in n or n.startswith('/'):continue
        p=dest/n;p.parent.mkdir(exist_ok=True,parents=True)
        tmp=p if p.is_file()else p.with_suffix(p.suffix+'.part')
        if tmp!=p:subprocess.run(CURL+['--output',str(tmp),prefix+n],check=True)
        gid,h=digest(tmp)
        assert tmp.stat().st_size==f['size'] and (h==f['lfs']['sha256']if 'lfs'in f else gid==f['blobId'])
        if tmp!=p:tmp.rename(p)
        print('verified',name,cfg['rev'],cfg['card'].get('license'),n,f['size'],h,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(3)as ex:list(ex.map(get,sys.argv[1:]))
