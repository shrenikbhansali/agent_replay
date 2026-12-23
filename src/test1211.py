"""CPU infrastructure test using dummy choices, with both corrected and unchanged turns."""
import os,sys,sqlite3
import repair1211 as f
from repair1211 import a,b,g,l,w,affected
def test(args):
    assert not os.environ.get('SLURM_JOB_GPUS')
    spec,x,src=f.original(args)
    env,m=spec[:2]
    w.configure(env,m)
    assert f.pins(args,spec,x)
    tk=l.c.get_tokenizer(m)
    view='none'
    rows=f.reference(env,src,view)
    population=a.u.panels()[0]if env=='alf'else list(b.target())
    keys=[k for k,y in zip(population,rows,strict=True)if affected(y)][:3]
    prior=[y for y in rows if affected(y)][:3]
    assert keys
    fake=object()
    def generate(r,seqs,cap):
        assert r is fake
        text='look'if env=='alf'else'click[< prev]'
        answer=l.c.encode(tk,text)+[tk.eos_token_id]
        assert len(answer)<=cap
        return [answer for _ in seqs]
    l.generate=generate
    def choose(r,prompts,menus):
        assert r is fake
        return [list(g.command(tk,menu[0]))for menu in menus]
    g.constrained=choose
    def conduct(r,expected):
        with (a.h.pool(3,keys)if env=='alf'else b.w.shop())as client:
            return (f.alf if env=='alf'else f.shop)(client,keys,tk,r,view,prior,expected)
    rec=conduct(fake,None)
    assert rec==conduct(None,rec)
    assert not any(map(affected,rec))
    assert all(any(z['intervened']for z in x['steps'])for x in rec)
    assert f.reconstruct(prior,rec)==rec
    print('repair replay OK',env,len(keys),flush=True)
if __name__=='__main__':test(sys.argv[1:])
