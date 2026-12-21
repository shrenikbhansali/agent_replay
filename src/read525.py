"""Model choices on live training-source WebShop games."""
import sqlite3
from shop525 import *
from home519 import actor,LABELS,KEYS
from grid507 import score,render,NS,math
MODES={'model':['ML','MM'],'options':['LM','AM']}
def name(m,v):return 'read525_'+m+'_'+v
def scripts():
    return [Path(__file__),KEYS,*[ROOT/f'src/{f}.py'for f in ('home519','grid507','alphabet517')],
            *[p for p in sources()if p.suffix in('.py','.md')]]
def listing(row):
    return 'Result '+str(row['rank']+1)+' | '+row['price']+' | '+row['title'][:240]
def message(ev):
    goal=ev['goal'];items=ev['candidates']
    clipped=0
    if ev['task']=='open':
        text=('Select the one search result that best satisfies the shopping request. Check the product type, attributes, '
              'size, intended use and total price. You can select product variants after opening the result. '
              'Reply with just the code for the best result.\nRequest: '+goal+'\nSearch results:\n')
        opts=[listing(x)for x in items]
        clipped=sum(len(x['title'])>240 for x in items)
    else:
        v=ev['context']
        clipped=int(len(v['item']['title'])>240)
        text=('Choose a product option that best satisfies the shopping request. Match the requested size, color, '
              'style or quantity if specified. Reply with just the code for the best option.\nRequest: '+goal+
              '\nProduct: '+listing(v['item'])+'\nSelections so far: '+(', '.join(v['picked'])or 'none')+
              '\nSelect '+v['group']+' from:\n')
        opts=items
    assert opts
    if len(opts)>len(LABELS):return dict(fallback='labels',clip=clipped),None
    seed=hx([text,opts])
    perm=sorted(range(len(opts)),key=lambda i:hx([seed,i,opts[i]]))
    text+='\n'.join(LABELS[j]+'. '+opts[i]for j,i in enumerate(perm))
    text+='\nRequest: '+goal
    return dict(perm=perm,clip=clipped,format=hx(text)),text
def prompt525(ev,tr):
    p,msg=message(ev)
    if msg:
        n=len(tr.encode(render(tr,msg),add_special_tokens=False))
        if n>3496:return dict(fallback='length',clip=p['clip'],ntok=n),None
        p['ntok']=n
    return p,msg
def answer(ev,p,rec):
    if 'fallback'in p:
        assert rec is None
        return dict(**deterministic(ev,'L'),**p)
    z=rec['logits'];perm=p['perm']
    assert len(z)==len(perm)and all(map(math.isfinite,z))
    assert rec['tokens']==p['ntok']<=rec['padded']<=3496 and rec['padded']%8==0
    return dict(which=perm[max(range(len(z)),key=lambda i:z[i])],method='M',format=p['format'],clip=p['clip'],rec=rec)
def reader(r):
    def act(need,games):
        plans={i:prompt525(ev,r.tok)for i,ev in need.items()}
        keys=[i for i,(p,s)in plans.items()if s is not None]
        answers=score(r,[plans[i][1]for i in keys],cap=18432)
        recs=dict(zip(keys,answers))
        out={}
        for i,ev in need.items():
            rec=recs.get(i)
            if rec:rec['logits']=rec['logits'][:len(ev['lex'])]
            out[i]=answer(ev,plans[i][0],rec)
        return out
    return act
def run(m,v):
    import torch
    from lmcore import make_run
    torch.set_num_threads(1);torch.backends.cuda.enable_cudnn_sdp(False)
    assert m in ('olmo7','zd')and v in MODES
    t=time.monotonic();a=NS(m=m,v=v,k=10525)
    d=make_run(name(m,v),a,scripts());r=actor(m,d,a.k)
    target=goals();assert len(target)==384
    rep=play(d,MODES[v],target,reader(r))
    print('done',put(d/'complete.json',dict(**rep,model=m,which=v,counts=r.counts,total=time.monotonic()-t,
               peak=torch.cuda.max_memory_allocated()/2**20)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

