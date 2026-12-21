"""Count system and annotation coverage. No severity or score values."""
from stats_io import *
from wmt25_fetch import ITEM,FILE
from collections import Counter


def inspect():
    assert digest(FILE)==ITEM['sha256']
    ids=set();dups=0
    total=Counter();names=Counter();columns=Counter();schema=Counter()
    with FILE.open() as f:
        for line in f:
            z=json.loads(line)
            doc=z['doc_id']
            if doc in ids:dups+=1
            ids.add(doc)
            lang=doc.split('_#_')[0]
            total[lang]+=1
            if 'scores' not in z:continue
            for sys,a in z['scores'].items():
                names[(lang,sys,len(a))]+=1
                for r in a:
                    schema[tuple(sorted(r))]+=1
    print('unique',len(ids),'repeated',dups,'schema',schema)
    print(total)
    print(Counter(s for _,s,n in names).most_common(35))
    print('counts by number of ratings',Counter(n for _,s,n in names))
    write('wmt25_inventory.csv',[dict(language=l,system=s,ratings=n,records=m,total=total[l]) for (l,s,n),m in names.items()])


if __name__=='__main__':inspect()
