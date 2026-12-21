"""Tables from verified grade ledgers. No request observations."""
from pathlib import Path
from statistics import mean
import csv
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/skills/graphs'
cells=[(m,a)for a in 'hm'for m in '17']
def name(m,a):return m+'B '+{'h':'HF','m':'MM'}[a]
def allrows(file):return list(csv.DictReader((OUT/file).open()))
def by(file,key='contrast'):return {r[key]:r for r in allrows(file)}
def p(x):return f'{100*float(x):.2f}'
def iv(r,both=False):
    j='both_'if both else''
    return p(r['mean'])+' ['+p(r[j+'low'])+', '+p(r[j+'high'])+']'
def md(head,rows):
    return '\n'.join('| '+' | '.join(row)+' |' for row in [head,['---']+['---:']*(len(head)-1)]+rows)
def link(label,file):return f'[{label}](../results/skills/graphs/{file})'
def repeated():
    v=[];g=[]
    for m,a in cells:
        file=f'orders344_{m}_{a}_8_groups.csv'
        d=by(file)
        b=allrows(file.replace('groups','orders'))
        me=lambda t:mean([float(r[t])for r in b])
        assert abs(me('gain')-me('B')+me('P'))<1e-6
        v.append([link(name(m,a),file),f"{me('gain'):.1f}",p(me('PP')),p(me('BB')),*[iv(d[t],True)for t in ('total','history','matched','length','interaction')]])
        g.append([name(m,a)]+[d[t]['positive']+' / 8'for t in ('total','history','matched','length','interaction')])
    return md(['Collector','Extra approved','P (%)','B (%)','Own gain','History','Equal count','Count + length','Interaction'],v)+'\n\n'+md(['Orders with a positive contrast','Own gain','History','Equal count','Count + length','Interaction'],g)
def repeatedmix():
    v=[];g=[];b=[]
    for m,a in cells:
        f=f'mix347_{m}_{a}_groups.csv'
        d=by(f)
        v.append([link(name(m,a),f)]+[p(d[t]['mean'])for t in ('positive','binary')]+[iv(d[t],True)for t in ('routed_w','routed_r','routed_both','routed_wr')])
        g.append([name(m,a)]+[iv(d[t],True)for t in ('fixed_wr','reset_wr','swap_wr','fixed_minus_routed_wr','routed_vsfull')])
        b.append([name(m,a)]+[p(d[t]['mean'])for t in ('fixed_w','fixed_r','fixed_both','reset_w','reset_r','reset_both','swap_w','swap_r','swap_both')])
    return md(['Collector','Hit (%)','Full (%)','W','R','WR','Interaction'],v)+'\n\n'+md(['Interaction','Fixed','Reset','Swap','Fixed − routed','Routed WR − full agent¹'],g)+'\n\n'+md(['Effect','Fixed W','R','WR','Reset W','R','WR','Swap W','R','WR'],b)
def deep():
    v=[]
    for a,t in [('h','all'),('h','exclusive'),('m','all')]:
        f=f'reps339_{a}_{t}_full_groups.csv'
        d=by(f);b=allrows(f.replace('groups','seeds'))
        assert len(b)==12 and abs(mean(float(q['joint_delta'])for q in b)-float(d['average_joint']['mean']))<1e-9
        pos=sum(float(r['joint_delta'])>0 for r in b)
        v.append([link(('HF'if a=='h'else'MM')+(' all'if t=='all'else' equal'),f)]+[p(d[k+'_joint']['mean'])for k in ('11','17','71','77')]+[iv(d['average_joint']),str(pos)+' / 12',iv(d['average_nodes'])])
    return md(['Archive','1→1','1→7','7→1','7→7','Mean exact','Positive pairs','Mean node set'],v)
def scores():
    v=[]
    for m,a in cells:
        d=by(f'fit336_{m}_{a}_all_summary.csv','arm')
        f=f'proper342_{m}_{a}_v1_summary.csv';b=by(f,'key')
        v.append([link(name(m,a),f),p(d['hit']['exact'])]+[p(b[t]['success'])for t in ('hitsoft','hitwide')]+[p(d['full']['exact'])]+[p(b[t]['success'])for t in ('small','linear','quadratic','brier','brier4','brier16')])
    return md(['Collector','P','P ×¼','P ×4','B','B small','Linear','Squared misses','Brier','Brier ×4','Brier ×16'],v)
def single():
    v=[];g=[]
    for m,a in cells:
        f=f'route341_{m}_{a}_v1_groups.csv';d=by(f)
        e=f.replace('route341','exact346');b=by(e)
        for k in ('full','hit'):
            v.append([link(name(m,a)+(' B'if k=='full'else' P'),f)]+[p(d[k+'_'+s]['mean'])for s in ('cell_000','w','r','m','vs_none_110','gain')]+[iv(d[k+'_wr']),iv(d[k+'_wrm']),iv(b[k+'_wr'])])
        g.append([link(name(m,a),e),p(max(abs(float(q['mean']))for t,q in b.items()if t.endswith('_vs60')))])
    return md(['Log','Hit fit (%)','W','R','M','WR','All','W × R','W × R × M','W × R at 300'],v)+'\n\n'+md(['Longer fit','Largest absolute change in pp'],g)
if __name__=='__main__':
    import sys
    for s in sys.argv[1:]:
        print(dict(deep=deep,scores=scores,single=single,order=repeated,mix=repeatedmix)[s]().replace('-0.00','0.00'))
