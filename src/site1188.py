"""Test small integer WebShop session positions on local training fixtures only."""
import sys,os,json,random,tempfile,collections
from pathlib import Path
import site521 as base
import stage524
from shop_world import read,sha,connect
from site508 import FILE,HERE
def prices():
    import orjson
    assert sha(FILE/'goods.db')==read(HERE/'products.json')['token']
    rng=random.Random(303)
    db=connect(FILE);count=draws=0
    try:
        for pos,raw in db.execute('select pos,data from items order by rowid'):
            assert pos==count;count+=1
            item=orjson.loads(raw)
            if not item['pricing']:price=100.
            elif len(item['pricing'])==1:price=item['pricing'][0]
            else:
                price=rng.uniform(*item['pricing'][:2]);draws+=1
            assert item['price']==price
    finally:db.close()
    assert count==1181430 and draws>0
    check=random.Random(303)
    for _ in range(draws):check.random()
    assert rng.getstate()==check.getstate()
    return dict(products=count,draws=draws,final=base.digest(rng.getstate()))
def install(server,goals):
    assert list(goals)==[str(j).zfill(5)for j in range(len(goals))]
    assert set(goals).isdisjoint(server.service.public)
    for key,value in goals.items():
        assert int(key)not in server.service.server.goals
        server.service.server.goals[int(key)]=value
        server.service.public[key]=value['instruction_text']
    server.allow=set(goals)
class Rehearsal(base.Live):
    def __init__(self,loc,test):
        assert not test
        super().__init__(loc,False)
        rows=self.split['groups']['probe'][:48]
        assert min(map(int,rows))>=1500 and set(rows)<=self.allow
        goals={str(i).zfill(5):self.service.server.goals[int(k)]for i,k in enumerate(rows)}
        install(self,goals)
def serve(cls,fd):
    base.Live=cls
    with tempfile.TemporaryDirectory()as folder:
        stage524.stage(Path(folder))
        base.serve(int(fd),'run')
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='prices':
        record=prices()
        with Path(sys.argv[2]).open('x')as f:json.dump(record,f)
        print(record,flush=True)
    else:
        assert sys.argv[2]=='run'
        serve(Rehearsal,sys.argv[1])
