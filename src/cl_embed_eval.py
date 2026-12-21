"""BERT mean pooling using the two approved local encoder snapshots."""
from lmcore import ROOT,meta,sha,make_run,now
from transformers import AutoTokenizer,AutoModel
import json,numpy as np,torch,argparse
from torch.nn import functional as F
PANEL=ROOT/'results/cl/dolphin_rank/public'
NAMES=('morgan','alex','riley')
def load(p):return json.loads(p.read_text())
@torch.inference_mode()
def main(a):
    t=now()
    m=a.model
    d=ROOT/'models'/m
    where=ROOT/'env'/f'{m}.json'
    files=[__file__,ROOT/'src/cl_embed_fetch.py',ROOT/'src/cl_embed_prep.py',where,ROOT/'notes/205_dense_pre.md']
    dest=make_run('dolrank_'+m,a,files)
    info=load(where)
    assert all(sha(d/p)==r['sha256']for p,r in info['files'].items())
    tok=AutoTokenizer.from_pretrained(str(d),trust_remote_code=False,local_files_only=True)
    net=AutoModel.from_pretrained(str(d),local_files_only=True,trust_remote_code=False,
                                      use_safetensors=True,dtype=torch.float32,attn_implementation='eager').cuda().eval()
    assert net.config.model_type=='bert'
    length=load(d/'sentence_bert_config.json')['max_seq_length']
    torch.backends.cuda.matmul.allow_tf32=False
    def encode(texts,tag):
        prefix=tag+': 'if m=='e5base'else ''
        rows=tok([prefix+x for x in texts],truncation=False,padding=False,return_attention_mask=False,verbose=False)
        sizes=np.array(list(map(len,rows['input_ids'])))
        out=np.zeros((len(texts),net.config.hidden_size),np.float32)
        for part in np.array_split(np.argsort(sizes,kind='stable'),(len(texts)+63)//64):
            data=tok([prefix+texts[i]for i in part],padding=True,truncation=True,max_length=length,return_tensors='pt')
            assert (data['attention_mask'].sum(1).numpy()==np.minimum(sizes[part],length)).all()
            data=data.to('cuda')
            h=net(**data).last_hidden_state
            mask=data['attention_mask'].unsqueeze(-1)
            e=F.normalize((h*mask).sum(1)/mask.sum(1),dim=1)
            out[part]=e.cpu().numpy()
        assert np.allclose(np.linalg.norm(out,axis=1),1.,atol=2e-5)
        return out,dict(n=len(sizes),max=int(sizes.max()),tokens=int(np.minimum(sizes,length).sum()),truncated=int((sizes>length).sum()))
    log={};pan={}
    for n in NAMES:
        src=PANEL/(n+'.json')
        x=load(src)
        assert set(x)=={'ids','docs','tasks','queries'}
        z,u=encode(x['docs'],'passage');q,v=encode(x['queries'],'query')
        log[n]=dict(source=sha(src),docs=u,queries=v)
        pan[n+'_d']=z;pan[n+'_q']=q
        print(n,u,v,round(now()-t,1),flush=True)
    np.savez(dest/'enc.npz',**pan)
    meta(dest/'complete.json',dict(input=log,encoder=m,rev=info['revision'],elapsed=now()-t,gpu=torch.cuda.get_device_name(),
            max_length=length,embeddings=sha(dest/'enc.npz'),hwm=torch.cuda.max_memory_allocated()))
    print('complete',dest.name,now()-t)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['e5base','minilm'])
    main(p.parse_args())
