"""Store the newly acquired benchmark data as a checked tar and a pinned git object database."""
from pathlib import Path
import json,hashlib,tarfile,os
base=Path(__file__).resolve().parents[1]/'external/cl-code'
slug='gtynnn060110-hash--continual-skill-bench-final'
root=base/slug
folder='Continual-Skill-Bench'
meta=json.loads((base/(slug+'.json')).read_text())
assert meta['commit']=='91c76f887c2a422d1f8d4c1adacc944c9c2ad6c1'
files={n:v for n,v in meta['materialized'].items()if n.startswith(folder+'/')}
assert len(files)==30711
def digest(s):return hashlib.sha1(b'blob '+str(len(s)).encode()+b'\0'+s).hexdigest()
def run():
    os.umask(0o077)
    path=base/(slug+'-data.tar')
    if not path.exists():
        tmp=path.with_suffix('.temp')
        with tarfile.open(tmp,'x')as tape:
            for name in files:
                p=root/name
                assert p.is_file() and not p.is_symlink() and '..' not in p.parts and p.resolve().is_relative_to((root/folder).resolve())
                tape.add(p,arcname=name,recursive=False)
        tmp.rename(path)
    seen={}
    with tarfile.open(path,'r')as tape:
        for item in tape:
            assert item.isfile() and item.name not in seen
            seen[item.name]=digest(tape.extractfile(item).read())
    assert seen==files
    print('verified archive',len(files),path.stat().st_size,flush=True)
    dirs=set()
    for name,v in files.items():
        f=root/name
        while f!=root:
            f=f.parent
            if f!=root:dirs.add(f)
        f=root/name
        if f.exists()and not f.is_symlink()and digest(f.read_bytes())==v:f.unlink()
    for p in sorted(dirs,key=lambda x:-len(x.parts)):
        try:p.rmdir()
        except OSError:pass
    print('compressed representation and git objects retained',path.name)
if __name__=='__main__':run()
