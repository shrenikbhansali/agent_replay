"""318. Static rendering of public text from a product page, independent of traces and simulator rewards."""
from shop_world import ROOT,OUT,read,write,sha,accepted,connect,product
from shop_queries import FOLDER,filename,public_item
import sys,time
def path(split,what):return OUT/f'page318_{split}_{what}.json'
def clean(x):return ' '.join((x or '').split())
def page(doc):
    a=clean(doc['Description'])
    b=clean(' '.join(str(x)for x in doc['BulletPoints']if x))
    assert all(accepted(z)for z in (a,b)if z)
    return {'description':a,'features':b}
def code():
    return {p:sha(ROOT/'src'/p)for p in ('shop_world.py','shop_queries.py','shop_details.py')}
def generate(split):
    assert split in ('train','dev')
    tic=time.monotonic()
    idx=connect(FOLDER)
    assert not path(split,'cards').exists()
    items=read(filename(split,'items'))
    out={}
    for k,v in items.items():
        doc=product(idx,k)
        assert public_item(doc)==v
        out[k]=page(doc)
    assert set(items)==set(out)
    dest=write(path(split,'cards'),out)
    sig=dict(code=code(),cust=sha(filename(split,'items')),cards=dest,count=len(out),size=path(split,'cards').stat().st_size,
          has={k:sum(bool(x[k])for x in out.values())for k in ('description','features')})
    write(path(split,'seal'),sig)
    print('rendered',split,sig,round(time.monotonic()-tic,2),flush=True)
def pages(split):
    sig=read(path(split,'seal'))
    assert sig['code']==code() and sig['cust']==sha(filename(split,'items')) and sig['cards']==sha(path(split,'cards'))
    cards=read(path(split,'cards'));assert len(cards)==sig['count']
    return cards,sha(path(split,'seal'))
if __name__=='__main__':
    for s in sys.argv[1:]:generate(s)
