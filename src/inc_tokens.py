"""Pre-tokenize inputs only. No outcome arrays are read."""
from inc import *
import gzip
from transformers import AutoTokenizer


def run(model):
    p=DEST/'inputs.jsonl.gz'
    extract=load(DEST/'extraction.json')
    assert extract[p.name]==digest(p)
    with gzip.open(p,'rt') as f:inputs=[json.loads(s) for s in f]
    assert len(inputs)==extract['texts']
    path=ROOT/'models'/model
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
    encode=lambda t:tok.encode(t,add_special_tokens=False)
    head=encode(PREFIX.rstrip())
    tail=encode(SUFFIX)
    letters=[encode(s) for s in ANSWERS]
    assert all(len(z)==1 and encode(SUFFIX+x)==tail+z for x,z in zip(ANSWERS,letters))
    letters=[z[0] for z in letters]
    assert len(set(letters))==18
    seq=[];full=[]
    for i in range(0,len(inputs),10000):
        items=[' '+s for s in inputs[i:i+10000]]
        ids=tok(items,add_special_tokens=False,return_attention_mask=False,verbose=False)['input_ids']
        full.extend(map(len,ids))
        seq.extend([head+r[:160]+tail for r in ids])
        print(model,i,len(items))
    lens=np.asarray(list(map(len,seq)),dtype=np.int32)
    full=np.asarray(full,dtype=np.int32)
    assert min(full)>0
    # Explicitly concatenate tokenized pieces. Check suffix IDs, duplicates after truncation, pad ID.
    data=np.full((len(lens),int(lens.max())),tok.eos_token_id,dtype=np.int32)
    for i,r in enumerate(seq):data[i,:len(r)]=r
    hashes=[hashlib.sha256(data[i,:lens[i]].tobytes()).hexdigest() for i in range(len(lens))]
    test=set(hashes[:sum(TEST)])
    tr=set(hashes[sum(TEST):])
    file,report=base_files(model)
    assert not file.exists()
    np.savez(file,tokens=data,lengths=lens,full=full,letters=np.asarray(letters,dtype=np.int32))
    stats_=[]
    for name,lo,hi in [('dbpedia',0,TEST[0]),('news',TEST[0],sum(TEST)),('train',sum(TEST),len(lens))]:
        stats_.append(dict(name=name,**stats(lens[lo:hi]),truncated=int((full[lo:hi]>160).sum()),
            cross=sum(v in (test if name=='train' else tr) for v in hashes[lo:hi]),dups=hi-lo-len(set(hashes[lo:hi]))))
    desc=dict(source=digest(p),file=digest(file),model=model,meta=digest(ROOT/f'env/{model}.json'),pad=tok.eos_token_id,
              header=head,tail=tail,letters=letters,stats=stats_,tokenizer=digest(path/'tokenizer.json'))
    freeze(report,desc)
    print(model,letters,stats_)


if __name__=='__main__':run(sys.argv[1])
