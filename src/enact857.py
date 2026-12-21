"""Grade neither goals nor labels here. Run each distinct canonical call once per episode."""
import sqlite3,os,sys
import paths785 as prior_impl
import round856 as copies
from round856 import design,ROOT,Path,hx,sha,put,load,FORMS
from cross855 import ref,prev,fit,lib,choose,cur
from paths785 import prior,history,game,joint
from joint674 import view
OUT=ROOT/'results/program/857'
ARMS=tuple(v+form for v in design.ARMS for form in FORMS)
config=view(prior_impl.config,copies=copies)
def dest(a):return OUT/a.tag/a.order/a.part
def pin(a):
    p=view(prior_impl.pin,copies=copies)(a)
    for f in [Path(__file__),Path(prior_impl.__file__),Path(joint.__file__)]:
        p['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return p
def action_table(tag,s,k,lines):
    i=int(k)
    users=ref.entries(s,i)
    assert len(users)==84*(i+1)
    slots={};trials={};digests={};index=None;lengths={}
    for form in FORMS:
        messages,routes,bank,ix=design.episodes(tag,s,i,form)
        if index is None:index=ix
        assert index==ix
        for v in design.ARMS:
            out=lines[v][k][form]
            assert set(out)==set(messages)
            for w in ref.VIEWS:
                per=trials[v+form+w]={}
                for x in users:
                    u=x['case'];key=routes[u][w];pred=out[key]
                    assert digests.setdefault(key,pred['digest'])==pred['digest']
                    lane=(u,w,form if tag[0]=='A'else 'both')
                    assert lengths.setdefault(lane,pred['inputs'])==pred['inputs']
                    f=lib.decode(pred['text'],bank);assert f and lib.emit(f)==pred['text']
                    code=hx([k,u,f]);job=dict(case=u,form=f)
                    assert slots.setdefault(code,job)==job
                    per[u]=code
    assert len(trials)==20
    return slots,trials,index
def checked_models(a):
    lines={};models={};seals={}
    for v in design.ARMS:
        lines[v],checked,seals[v]=copies.access(copies.config(a.tag,a.order,v))
        assert len(lines[v])==5
        assert checked['parent']==(None if v=='B'else seals['B'])
        bills=[]
        for i,b in enumerate(checked['bills'][-5:],1):
            stats=b['serve']
            assert stats['F']['index']==stats['L']['index']
            assert b['after']==checked['adapters'][str(i)]
            if v=='B'or (v in 'XY'and i>1):
                assert b['start']==checked['adapters'][str(i-1)]
            else:assert b['start']==models['B']['bills'][i-1]['start']
            if v!='B':
                control=models['B']['bills'][i-1]
                fields=['inputs','outputs','layout','logical','steps','targets','near','n']
                if a.tag[0]in 'OT':fields+=['widths','padded']
                assert all(b['train'][u]==control['train'][u]for u in fields)
            if v in 'PQ':
                other=models['X'if v=='P'else'Y']['bills'][i-1]
                assert b['train']==dict(other['train'],copy=v)
                if i==1:assert b['start']==other['start']
            # The original simulation indexes post-initial transitions starting at 0.
            bills.append(dict(b,serve=dict(stats,index=stats['F']['index'])))
        models[v]=dict(checked,bills=bills)
    return lines,models,seals
def collect(a):
    fn=view(prior_impl.collect,action_table=lambda *q:action_table(a.tag,*q),checked_models=checked_models)
    return fn(a)
tests=view(prior_impl.tests,collect=collect)
checked=view(prior_impl.checked,collect=collect,dest=dest,pin=pin)
main=view(prior_impl.main,config=config,pin=pin,tests=tests,dest=dest)
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
