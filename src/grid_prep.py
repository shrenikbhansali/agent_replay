"""Construct common blind prompts directly from audited v1 prompt records and datasets."""
from stats_io import *
from qa_data import SPLITS,question,render,records,DEST
from grid_paths import GRID
import re,gzip


def prepare():
    sys.path.insert(0,str(ROOT/'.parquet'))
    import pyarrow.parquet as pq
    GRID.mkdir(exist_ok=True)
    same=iter(records('native.jsonl.gz'))
    ban1=re.compile(r'\b(all|none|both|either|neither)\b.{0,40}\b(above|below|preceding|following)\b',flags=re.I)
    ban2=re.compile(r'\b[A-E]\b.{0,4}\b(and|or|nor|AND|OR|NOR)\b.{0,4}\b[A-E]\b')
    seen=0
    with gzip.GzipFile(str(GRID/'questions.jsonl.gz'),'wb',mtime=0) as out:
        for name,(k,part) in SPLITS.items():
            manifest=load(ROOT/'env'/f'qa_{k}.json')
            file,=[p for p in manifest['files'] if p.startswith(part+'-') and p.endswith('.parquet')]
            raw=ROOT/'external/qa'/k/file
            assert digest(raw)==manifest['files'][file]['sha256']
            rows=pq.read_table(raw).to_pylist()
            drop=0
            for i,row in enumerate(rows):
                q,options,_=question(k,row)
                first=next(same)
                assert first['uid']==name+'/'+str(i) and first['text']==render(q,options,range(len(options)))
                sensitive=any(ban1.search(s) or ban2.search(s) for s in [q,*options])
                drop+=int(sensitive)
                out.write((json.dumps(dict(uid=first['uid'],q=q,options=options,flag=sensitive),ensure_ascii=False)+'\n').encode())
                seen+=1
            print(name,'potential dependencies',drop,'out of',len(rows))
    assert next(same,None) is None and seen==38274
    s=digest(GRID/'questions.jsonl.gz')
    (GRID/'prompts.sha256').write_text(s+'\n')
    print(s)


if __name__=='__main__':prepare()
