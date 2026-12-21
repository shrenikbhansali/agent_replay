"""Read only the two expected text members of the pinned Europarl v7 file."""
from pathlib import Path
import hashlib,tarfile,tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'external/euro-v1'
ARCHIVE=BASE/'fr-en.tgz'
URL='https://www.statmt.org/europarl/v7/fr-en.tgz'
SIG='80f5d52113e23bfe51f890569ed69d2a1348127bca0894d07d1d23e0d0fac1e9'
SIDES=['en','fr']

def pairs():
    h=hashlib.sha256()
    with open(ARCHIVE,'rb') as f:
        for c in iter(lambda:f.read(2**20),b''):
            h.update(c)
    assert h.hexdigest()==SIG
    with tarfile.open(ARCHIVE,'r|gz') as tar,tempfile.TemporaryFile(mode='w+b') as tmp:
        for i,entry in enumerate(tar):
            assert i<2 and entry.isfile() and entry.name=='europarl-v7.fr-en.'+SIDES[i] and entry.size<400000000
            stream=tar.extractfile(entry)
            if i==0:
                for c in iter(lambda:stream.read(2**20),b''):tmp.write(c)
            else:
                tmp.seek(0)
                for idx,(a,b) in enumerate(zip(tmp,stream,strict=True)):
                    yield idx,' '.join(a.decode('utf-8').split()),' '.join(b.decode('utf-8').split())
    assert i==1

def words(text):
    return sum(any(ch.isalpha() for ch in word) for word in text.split())

def lengths():
    hist=np.zeros((65,65),np.int64)
    flags=empty=same=0
    for i,a,b in pairs():
        if a.startswith('<') or b.startswith('<'):flags+=1;continue
        n,m=words(a),words(b)
        if not n or not m:empty+=1;continue
        hist[min(64,n),min(64,m)]+=1
        if a==b:same+=1
    print('rows',i+1,'markup',flags,'empty',empty,'identical',same,'eligible',hist.sum())
    for s,e in [(1,4),(1,5),(1,6),(1,8),(5,9),(6,12),(7,12),(9,15),(10,19),(13,19),(16,24),(20,30),(25,39),(31,64),(40,64)]:
        print('length',s,e,'both',hist[s:e+1,s:e+1].sum(),'min',hist[s:,s:].sum()-hist[e+1:,e+1:].sum())

if __name__=='__main__':
    lengths()

