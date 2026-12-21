"""Collect public, held-out positions from local pinned train partitions."""
from release import *
import inc_prep
import stats_io as io


def run():
    decisions()
    old=ORIGINAL/'inputs.jsonl.gz'
    assert digest(old)==load(ORIGINAL/'extraction.json')[old.name]
    with gzip.open(old,'rt') as f:exclude={key(json.loads(s)) for s in f}
    out=BASE/'pool.jsonl.gz'
    logs=[]
    used=set()
    with gzip.open(out,'xt',encoding='utf8',compresslevel=3) as f:
        for t,task in enumerate(SETS):
            training=list(inc_prep.read(t,'train'))
            assert len(training)==inc.TRAIN[t]
            order=np.random.default_rng([SEED,0,t]).permutation(len(training))
            valid=rejected=duplicates=blank=0
            for j,row in enumerate(order):
                x,y=training[row]
                if not x:blank+=1;continue
                k=key(x)
                if k in exclude:rejected+=1;continue
                if k in used:duplicates+=1;continue
                used.add(k)
                print(json.dumps([t,int(row),x,y],ensure_ascii=False),file=f)
                valid+=1
                if valid==55000:break
            assert valid==55000
            info=dict(dataset=task,total=len(training),examined=j+1,prior_text=rejected,
                      blank=blank,duplicate=duplicates,eligible=valid,old_unique=len(exclude))
            print(info)
            logs.append(info)
            del training
    io.write('release/raw.csv',logs)
    print(stamp(BASE/'pool.json',dict(notes=digest(NOTE),old=digest(old),pool=digest(out),summary=logs,
           definitions=digest(ROOT/'src/release.py'),code=digest(__file__))))


if __name__=='__main__':run()
