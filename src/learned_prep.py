"""Prepare the two matched views. No inference or weights are loaded."""
from collections import Counter
from time import monotonic
from transformers import AutoTokenizer
from learned import *
from news_source import pairs,words,prefix

CODE=('learned_prep.py','learned.py','news.py','news_source.py','sent.py','euro.py','euro_source.py')

class Encoder:
    def __init__(self,key):
        self.model=key
        self.tok=AutoTokenizer.from_pretrained(ROOT/'models'/key,local_files_only=True,trust_remote_code=False)
        ix=2*MODELS.index(key)
        self.seen=set()
        for k in [0,1,2,3,'train']:
            d=euro.data(ix,k)
            self.seen.update(tags(d))
        for k in range(4):
            self.seen.update(tags(news.data(ix,k)))
        self.letters,self.pad=d['letters'],d['pad']
        self.before=len(self.seen)
        print(key,'prior',self.before,'letters',self.letters)
        self.x=np.full((2,N,WIDTH),int(self.pad),dtype=np.int32)
        self.length=np.zeros((2,N),dtype=np.int32)
        self.tail=self.tok.encode('Text:'+SUFFIX,add_special_tokens=False)[len(self.tok.encode('Text:',add_special_tokens=False)):]

    def batch(self,prompts):
        self.code=self.tok(prompts,add_special_tokens=False,padding=False,return_attention_mask=False).input_ids
        assert len(self.code)==len(prompts)
        for i in [0,len(prompts)//2,len(prompts)-1]:
            for suffix,token in zip('AB',self.letters):
                assert self.tok.encode(prompts[i]+' '+suffix,add_special_tokens=False)==self.code[i]+[int(token)]
        assert all(x[-len(self.tail):]==self.tail for x in self.code)

    def check(self,i):
        self.lines=self.code[4*i:4*i+4]
        if max(map(len,self.lines))>WIDTH:return 'too_long'
        self.keys=[hashlib.sha256(np.asarray(x,'<i').tobytes()).digest() for x in self.lines]
        if len(set(self.keys))<4:return 'within'
        if any(t in self.seen for t in self.keys):return 'other'
        return ''

    def accept(self,j):
        self.seen.update(self.keys)
        for t,x in enumerate(self.lines):
            b,side=divmod(t,2)
            self.x[b,2*j+side,:len(x)]=x
            self.length[b,2*j+side]=len(x)

    def saveall(self,ids,keys,articles):
        assert self.length.min()>0 and len(self.seen)==self.before+2*N
        files={}
        for b in range(2):
            files[b]=save(path(self.model,b),x=self.x[b],length=self.length[b],letters=self.letters,
                         raw_length=self.length[b].copy(),key=keys,id=ids,pad=self.pad,document=articles)
            print('view',self.model,b,'max',self.length[b].max(),'tokens',self.length[b].sum())
        return files

def main():
    design()
    start=monotonic()
    raw=[p for p in pairs()if p[2]!=p[3] and all(14<=words(x)<=24 for x in p[2:])]
    order=np.random.default_rng([SEED,0]).permutation(len(raw))
    print('eligible',len(raw))
    enc=[Encoder(m)for m in MODELS]
    accepted=[];docs=Counter();bad=Counter()
    for pos in range(0,len(raw),1024):
        cand=[raw[j]for j in order[pos:pos+1024]]
        prompts=[PREFIX+(prefix(v,k)if k else v)+SUFFIX for _,_,a,b in cand for k in CUTS for v in (a,b)]
        for en in enc:en.batch(prompts)
        for i,(row,doc,a,b)in enumerate(cand):
            if docs[doc]>=6:
                bad['doc']+=1;continue
            why=[en.check(i)for en in enc]
            if any(why):
                bad[next(k for k in why if k)]+=1;continue
            for en in enc:en.accept(len(accepted))
            accepted.append((row,doc));docs[doc]+=1
            if len(accepted)==N//2:break
        if pos%8192==0:print('try',pos,'kept',len(accepted),round(monotonic()-start))
        if len(accepted)==N//2:break
    assert len(accepted)==N//2 and len(set(x[0]for x in accepted))==len(accepted)
    ids,articles=np.repeat(np.array(accepted,np.int32),2,axis=0).T
    keys=np.arange(N,dtype=np.int32)%2
    assert max(docs.values())<=6
    print('rows',len(accepted),'documents',len(docs),'rejected reasons',bad)
    old=restore(news.BASE/'selection.npz',load(news.PREP)['selection'])
    assert not np.intersect1d(ids,old['id']).size
    overlap=len(set(articles)&set(old['document']))
    shared=int(np.isin(articles,old['document']).sum())
    print('article overlap',overlap,shared)
    files={en.model:en.saveall(ids,keys,articles)for en in enc}
    summary=save(BASE/'selection.npz',id=ids,document=articles,key=keys)
    print('committed',stamp(PREP,dict(eligible=len(raw),rejected=dict(bad),documents=len(docs),overlap=overlap,shared=shared,plan=digest(PLAN),
                code=codes(CODE),source=SIG,training=digest(euro.LAUNCH),selection=summary,prepared=files)))

if __name__=='__main__':main()
