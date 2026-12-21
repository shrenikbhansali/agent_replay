"""Copy only offline engine, retail environment and simulator sources from the reviewed git tree."""
from pathlib import Path
import json,hashlib,ast,os
BASE=Path(__file__).resolve().parents[1]
SRC=BASE/'external/cl-code/Infini-AI-Lab--ServeLearnBench'
TARGET=BASE/'.bench/retail'
COMMIT='57aa919b5ae71d60c38a7ed559262447406f1e8b'
def digest(obj):return hashlib.sha256(obj).hexdigest()
def allow(name):
    if name=='LICENSE':return True
    if not name.startswith('servelearnbench/'):return False
    part=name.split('/',1)[1]
    if part in ('__init__.py','domains/__init__.py','protocol.py','scenarios.py','prompts.py'):return True
    if part.startswith(('engine/','domains/retail/'))and part.endswith('.py'):return True
    if part.startswith('domains/retail/data/')and part.endswith('.json'):return True
    return False

def check(name,data):
    tree=ast.parse(data,filename=name)
    modules=set();calls=set()
    for n in ast.walk(tree):
        if isinstance(n,ast.Import):modules.update(k.name.split('.')[0]for k in n.names)
        if isinstance(n,ast.ImportFrom) and not n.level:modules.add(n.module.split('.')[0])
        if isinstance(n,ast.Call):
            v=n.func
            if isinstance(v,ast.Name):calls.add(v.id)
            if isinstance(v,ast.Attribute)and isinstance(v.value,ast.Name):calls.add(v.value.id+'.'+v.attr)
    unsafe={'exec','eval','compile','__import__','os.system','os.popen','os.environ','os.getenv','os.remove','os.unlink','os.chmod'}
    assert not calls&unsafe,(name,calls&unsafe)
    allowed=set('__future__ importlib hashlib pydantic datetime typing abc copy json os random re'.split())
    if name=='servelearnbench/scenarios.py':allowed.add('servelearnbench')
    assert not modules-allowed,(name,modules-allowed)
    if 'open'in calls:assert name.endswith(('/load.py','/generate.py'))
    return sorted(modules)
def prepare():
    meta=json.loads(SRC.with_suffix('.json').read_text())
    assert meta['commit']==COMMIT
    inv={}
    for name,obj in sorted(meta['materialized'].items()):
        if not allow(name):continue
        data=(SRC/name).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==obj
        inv[name]=dict(hash=digest(data),modules=check(name,data)if name.endswith('.py')else [])
        p=TARGET/name
        p.parent.mkdir(exist_ok=True,parents=True)
        if p.exists():assert p.read_bytes()==data
        else:
            p.write_bytes(data)
            p.chmod(0o400)
    assert set(inv)=={str(f.relative_to(TARGET))for f in TARGET.rglob('*')if f.is_file()}
    d=json.dumps(dict(commit=COMMIT,files=inv),indent=1)
    out=BASE/'.bench/retail.json'
    if out.exists():assert out.read_text()==d
    else:out.write_text(d)
    print('verified',len(inv),digest(d.encode()))
if __name__=='__main__':prepare()
