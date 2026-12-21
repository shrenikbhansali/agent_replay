"""Run the WebShop worker against byte-identical local database and search assets."""
from pathlib import Path
import hashlib,time,os,sys,tempfile,shutil,json
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'results/program/524'
SPLIT=DEST/'split.json'
def clone(a,b,ref):
    assert not b.exists()
    d=hashlib.sha256();n=0
    with a.open('rb')as x,b.open('xb')as y:
        for part in iter(lambda:x.read(8<<20),b''):
            d.update(part);y.write(part);n+=len(part)
    assert d.hexdigest()==ref and n==a.stat().st_size==b.stat().st_size
    return n
def stage(loc):
    import index506,site508
    before=time.monotonic();entries=[x.split()for x in index506.LOG.read_text().splitlines()]
    assert len(entries)==19 and sum(name.startswith('indexes/')for _,name in entries)==18
    db=json.loads((site508.HERE/'products.json').read_text())
    src=site508.FILE/'goods.db';count=src.stat().st_size
    count+=sum((index506.DATA/name).stat().st_size for _,name in entries)
    assert shutil.disk_usage(loc).free>count+(2<<30)
    (loc/'indexes').mkdir()
    n=clone(src,loc/'goods.db',db['token'])
    for expected,name in entries:
        assert '..'not in Path(name).parts and not name.startswith('/')
        n+=clone(index506.DATA/name,loc/name,expected)
    assert n==count
    site508.FILE=loc;index506.DATA=loc
    print('stage',n,round(time.monotonic()-before,2),flush=True)
if __name__=='__main__':
    import site521
    os.umask(0o077)
    with tempfile.TemporaryDirectory()as loc:
        stage(Path(loc))
        if sys.argv[2]=='test':site521.SPLIT=SPLIT
        site521.serve(int(sys.argv[1]),sys.argv[2])
