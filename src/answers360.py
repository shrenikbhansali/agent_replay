"""Compare witness choices using hash-checked saved outcomes, paired over all 1,244 cases."""
from afterorders import md,p,iv,ROOT
import csv,json,hashlib
D=ROOT/'results/skills/spider/learn348/teach354/options360'
def get(d,k,key):
    p=d/(k+'.csv')
    v=json.loads((d/'scored.json').read_text())
    assert v['result'][p.name]==hashlib.sha256(p.read_bytes()).hexdigest()
    return {r[key]:r for r in csv.DictReader(p.open())}
def page():
    a=[];b=[]
    for s in (1,7):
        g={};summ={}
        for part in ('base','loss'):
            d=D/f'dev_{s}_3541_{part}'
            t=get(d,'summary','k')
            if summ:assert summ['actual']==t['actual']
            g.update(get(d,'groups','contrast'));summ.update(t)
        for k in summ:
            r=summ[k];link=D/f'dev_{s}_3541_{"base"if k in ("actual","short","long","rand")else"loss"}'
            title=f'[{s}B {k}](../{link.relative_to(ROOT)}/summary.csv)'
            v=k+'_vs_actual'
            a.append([title,r['out_train'],r['success'],p(r['exact']),iv(g[v])if k!='actual'else'—',r['executable'],r['nonempty'],r['new'],r['changed']])
            if k!='actual':
                b.append([title]+[iv(g[k+'_'+n])for n in ('nonempty','novel','exec')])
    return md(['Student and list','SQL tokens','Solved','Rate','Change','Executed','Nonempty','New wins','Predictions changed'],a)+'\n\n'+md(
        ['Change vs submitted','Success, nonempty','Success, new','Valid execution'],b)
if __name__=='__main__':print(page())
