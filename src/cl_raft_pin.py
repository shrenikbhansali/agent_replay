"""Read only the RAFT directory and root license of the much larger multi-project repository."""
from cl_sources import ROOT
import hashlib,json,requests
def pull():
    api='https://api.github.com/repos/ShishirPatil/gorilla'
    folder=ROOT/'ShishirPatil--gorilla'; manifest=ROOT/(folder.name+'.json')
    def read(path):
        r=requests.get(api+path,timeout=25);r.raise_for_status();return r.json()
    ref=json.loads(manifest.read_text())['commit']if manifest.exists()else read('/commits?per_page=1')[0]['sha']
    meta=read('/commits/'+ref)
    tree=meta['commit']['tree']['sha'];all_=read('/git/trees/'+tree+'?recursive=1')
    assert not all_['truncated']
    d=dict(repo='ShishirPatil/gorilla',commit=ref,git_tree=tree,date=meta['commit']['committer']['date'],
            url='https://github.com/ShishirPatil/gorilla.git',scope='raft source and documentation plus license',materialized={})
    for line in all_['tree']:
        p=line['path']
        if (line['type']!='blob'or line['mode']not in ('100644','100755')
           or not(p.startswith('raft/')or p.upper().startswith('LICENSE'))):continue
        if not p.endswith(('.py','.md','.sh','.yml','.toml','.txt','.yaml'))and 'license'not in p.lower():continue
        assert len(p)<200 and '..' not in p and not p.startswith('/')and '.git'not in p
        target=folder/p
        if target.exists():data=target.read_bytes()
        else:
            request=requests.get('https://raw.githubusercontent.com/ShishirPatil/gorilla/'+ref+'/'+p,timeout=24)
            request.raise_for_status();data=request.content
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==line['sha']
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():target.write_bytes(data);target.chmod(0o600)
        d['materialized'][p]=line['sha'];print(ref[:8],p,len(data),flush=True)
    assert d['materialized']
    manifest.write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':pull()
