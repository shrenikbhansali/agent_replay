"""Fetch pinned assets. SFT safetensors are sharded without an index; build from the file headers."""
from stats_io import *
import model_fetch as models
import qa_fetch as ds
import struct
from concurrent.futures import ThreadPoolExecutor

PINS=load(ROOT/'env/pros_raw.json')
SETS=dict(race=['high/test','middle/test'],snli='plain_text/test',
          anli=['plain_text/test_r'+str(i) for i in (1,2,3)],sciq='data/test',csqa='data/validation')
ds.PINS=PINS;ds.SOURCES=SETS


def fetch_model(name):
    a=PINS[name]
    assert name in ('zs','zd') and a['license']=='mit'
    models.MODELS[name]=(a['repo'],a['revision'])
    models.download(name)
    p=ROOT/'env'/f'{name}.json'
    d=load(p)
    assert d['model_type']=='mistral'
    loc=ROOT/'models'/name
    mapping={}
    size=0
    for key in sorted(d['files']):
        if not key.endswith('.safetensors'):continue
        with open(loc/key,'rb') as f:
            n=struct.unpack('<Q',f.read(8))[0]
            assert n<10000000
            hdr=json.loads(f.read(n))
        ends=[0]
        for t,v in hdr.items():
            if t=='__metadata__':continue
            assert t not in mapping
            mapping[t]=key
            a,b=v['data_offsets'];assert b>a>=0
            ends.append(b)
            size+=b-a
        assert max(ends)+8+n==d['files'][key]['bytes']
    index='model.safetensors.index.json'
    if name=='zs':
        serial=json.dumps(dict(metadata=dict(total_size=size),weight_map=mapping),indent=2,sort_keys=True)+'\n'
        if (loc/index).exists():assert (loc/index).read_text()==serial
        else:(loc/index).write_text(serial)
        d['files'][index]=dict(bytes=(loc/index).stat().st_size,sha256=digest(loc/index),derived=True)
        p.write_text(json.dumps(d,indent=2)+'\n')
    assert load(loc/index)['weight_map']==mapping
    print(name,'header checked',len(mapping),size,flush=True)


if __name__=='__main__':
    tasks=list(SETS) if sys.argv[1]=='data' else ['zs','zd']
    with ThreadPoolExecutor(2) as pool:list(pool.map(ds.fetch if tasks[0] in SETS else fetch_model,tasks))
