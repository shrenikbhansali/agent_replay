"""MASSIVE v1.1, static archive only. No extraction, external code or inputs."""
import tarfile,json,re,hashlib,collections
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'external/massive-v1'
RAW=OUT/'massive-1.1.tar.gz'
SHA='4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577'
URL='https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz'

def data(locales=None,metadata=False):
    assert hashlib.sha256(RAW.read_bytes()).hexdigest()==SHA
    seen=set()
    with tarfile.open(RAW,mode='r|gz') as tar:
        for m in tar:
            match=re.fullmatch(r'1\.1/data/([A-Za-z0-9-]+)\.jsonl',m.name)
            if m.isdir():continue
            assert m.isfile() and m.size<100_000_000
            if not match:
                if metadata:
                    print(m.name,m.size)
                    if m.name.endswith(('NOTICE.md','CITATION.md')):print(tar.extractfile(m).read().decode()[:1050])
                continue
            lang=match.group(1)
            assert lang not in seen
            seen.add(lang)
            if locales is None or lang in locales:
                yield lang,[json.loads(v) for v in tar.extractfile(m)]
    if locales is not None:assert not set(locales)-seen


if __name__=='__main__':
    counts=collections.Counter()
    splitcounts=collections.Counter()
    langs=set()
    testids=None;meta={}
    for lang,z in data(metadata=True):
        if not langs:print('fields',list(z[0]))
        langs.add(lang)
        splitcounts.update([tuple(sorted(collections.Counter(r['partition'] for r in z).items()))])
        ids=set()
        for r in z:
            counts[r['scenario']]+=1
            if r['partition']=='test':ids.add(r['id'])
            v=(r['partition'],r['scenario'],r['intent'])
            if r['id'] not in meta:meta[r['id']]=v
            elif meta[r['id']]!=v:
                print('conflict',lang,r['id'])
        if testids is None:testids=ids
        testids&=ids
    print('locales',len(langs),sorted(langs))
    print('labels',len(counts),counts)
    print('fields',splitcounts,'common test IDs',len(testids),'all IDs',len(meta))
