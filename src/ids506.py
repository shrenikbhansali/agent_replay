"""Compare full ASIN support in the upstream index with the raw product identifiers."""
import os,sys,collections,ijson,time
from index506 import sha,read,ROOT,Path,RAW,DATA,DEST,connect,FOLDER,package,tempfile,REV,json
def indexed(tmp):
    import jnius
    cls=jnius.autoclass
    F=cls('java.io.File');D=cls('org.apache.lucene.store.FSDirectory')
    R=cls('org.apache.lucene.index.DirectoryReader')
    source=D.open(F(str(DATA/'indexes')).toPath())
    reader=R.open(source)
    try:
        terms=cls('org.apache.lucene.index.MultiTerms').getTerms(reader,'id')
        print('terms',reader.numDocs(),terms.size())
        iterator=terms.iterator();items=set()
        while True:
            v=iterator.next()
            if v is None:break
            k=v.utf8ToString()
            assert k not in items
            items.add(k)
        assert len(items)==reader.numDocs()
    finally:reader.close();source.close()
    return items
def main():
    f=DEST/'audit.json';s=read(f)
    assert all(sha(ROOT/k)==v for k,v in s['sources'].items())
    assert sha(RAW/'items_shuffle.json')==s['raw']['webshop/data/items_shuffle.json']
    with tempfile.TemporaryDirectory()as d:
        w=package(d)
        ids=indexed(d)
        assert len(ids)==s['docs']
        w.close()
    print('inverted',len(ids))
    con=connect(FOLDER)
    seen=set();c=collections.Counter();gap=[]
    with (RAW/'items_shuffle.json').open('rb')as f0:
        for i,k in enumerate(ijson.items(f0,'item.asin')):
            assert isinstance(k,str)
            if k=='nan'or len(k)>10 or k in seen:c['skip']+=1;continue
            seen.add(k)
            if k not in ids:
                c['absent']+=1
                c['absent_eligible']+=int(bool(con.execute('select 1 from items where id=?',(k,)).fetchone()))
                gap.append(i)
            if (i+1)%300000==0:print('raw',i,len(gap))
    con.close()
    c.update(raw=len(seen),docs=len(ids),extra=len(ids-seen))
    assert len(seen)==1181430 and c['docs']-c['extra']==c['raw']-c['absent']
    print(c,gap[:8],gap[-8:])
    with (DEST/'support.json').open('x')as out:json.dump(dict(gap=gap,counters=c,pin=sha(Path(__file__)),source=sha(f)),out)
if __name__=='__main__':
    os.umask(0o077);main()
