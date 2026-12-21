"""Round and link grade CSV ledgers. Keeps the SQL and workflow units separate."""
from afterorders import ROOT,OUT,md,p,iv
import csv,json,sys,math
DB=ROOT/'results/skills/spider/learn348'
def get(path,k='contrast'):
    return {r[k]:r for r in csv.DictReader(path.open())}
def ref(title,path):return f'[{title}](../{path.relative_to(ROOT)})'
def fmt(m,a):return str(m)+'B '+{'h':'HF','m':'MM'}[a]
def query():
    rows=[];alt=[];two=[];costs=[]
    for w in (4,6):
        for m in (1,7):
            d=DB/f'policy353_{m}_{w}';f=d/'groups.csv';a=get(f)
            link=ref(f'{m}B / {w}',f)
            s=get(d/'summary.csv','method');t=get(d/'different.csv')
            rows.append([link]+[s[u]['earned']for u in ('P','B')]+[p(a[k]['mean'])for k in ('vote','P','B','attainable')]+[
                iv(a['B-P']),iv(a['B-vote'])])
            alt.append([link,s['B']['vary'],p(t['B']['mean'])]+[p(a[k]['mean'])for k in ('zero','W','R','M','WR','ind','square')]+[iv(a['B-WR'])])
            if w==6:
                two.append([link]+[iv(a[k])for k in ('B_vs_four','gainCeiling','review_increment','control_increment','review-base')])
            y=[r for r in csv.DictReader((d/'costs.csv').open())if r['split']=='dev']
            costs.append([ref(f'{m}B / {w}',d/'costs.csv')]+[str(sum(int(r[k])for r in y))for k in ('input','output','read','cut','executed','eligible')])
    return '\n\n'.join([md(['Size / drafts','Stream P','Stream B','Vote','P','B','Attainable','B − P','B − vote'],rows),
        md(['Size / drafts','Contested','B there','Initial','W','R','M','WR','Independent','Brier','B − WR'],alt),
        md(['Extra drafts','B vs four','Ceiling gain','Review adds','Independent adds','Review vs first try'],two),
        md(['Dev charge','Draft input','Draft output','Judge input','Capped','Calls','Executable'],costs)])
def school():
    r=[];s=[]
    for m in (1,7):
        d=DB/'teach354'/f'run354_7_4_{m}_3541';f=d/'groups.csv';a=get(f)
        r.append([ref(str(m)+'B',f)]+[p(a[k]['mean'])for k in ('base','Ball','Pall','Bequal','Pequal')]+[iv(a[k])for k in ('Ball_base','gain_all','gain_equal')])
        s.append([ref(str(m)+'B',d/'summary.csv')]+[a[k]['better']for k in ('Ball','old_best','Ball_outside','Ball_inside_miss')]+[iv(a['Ball_old_best']),iv(a['nonempty_gain_equal'])])
    return md(['Student','Start','B all','P all','B equal','P equal','B vs start','B − P all','B − P equal'],r)+'\n\n'+md(
        ['Student','B wins','Any original','New wins','Missed old','B vs any old','Equal gain, nonempty'],s)
def project():
    r=[];s=[];t=[]
    for a in 'hm':
        for m in '17':
            sig=OUT/f'lessons355_{m}_{a}.json';stat=json.loads(sig.read_text())
            ab=stat['results']['B']
            f=OUT/f'proj356_{m}_{a}_summary.csv';v=get(f,'key')
            g=get(OUT/f'proj356_{m}_{a}_groups.csv')
            val=lambda key:float(v[key]['distance2'])
            upper=val('B_joint');lower=float(v['B_joint']['lower'])
            separate=val('B_separate')
            r.append([ref(fmt(m,a),sig),str(stat['keys']),str(stat['lessons']),f"{ab['squared'][2]:.2f}",f"{ab['floor']:.2f}",
                p(ab['relative']),f"{ab['mass']:.2f}"])
            s.append([ref(fmt(m,a),f),f"{float(v['B_target']['norm2']):.2f}",f'{lower:.3f}',f'{upper:.3f}',f'{separate:.3f}',
                f'{lower-separate:.3f}',f"{val('P_joint'):.6f}"])
            t.append([ref(fmt(m,a),OUT/f'proj356_{m}_{a}_groups.csv')]+[p(v[k]['rate'])for k in ('P_target','B_target','B_joint',
                 'B_separate','B_keyed','B_keysonly','B_shareexample')]+[iv(g['B_joint_vs_P_target']),iv(g['B_separate_vs_B_joint'])])
    return '\n\n'.join([md(['Setting','Approvals','Lessons','Memory squared norm','Memory lower bound','%','Positive mass'],r),
        md(['Setting','Total squared norm','Common lower','Common upper','Separate upper','Gap at least','P common upper'],s),
        md(['Setting','P','B','Common','Separate','Split M','Project M','Example','Common − P','Separate − common'],t)])
def book():
    prior=[];cal=[];rate=[];aux=[]
    for a in 'hm':
        for m in '17':
            d=OUT/f'pupil357_{m}_{a}';f=d/'groups.csv';tab=get(f);info=get(d/'messages.csv','key')
            link=ref(fmt(m,a),f)
            def page(x,k):return p(tab[x+k]['mean'])
            for n in ('1536','6144'):
                cell=info[n+'_B_common']
                tag=n+'_'
                for mode,dest in [('prior',prior),('cal',cal)]:
                    k=mode+'_'+tag
                    dest.append([link,n,page(mode+'_','P_target')]+[page(k,t)for t in ('P_common','B_common','apart','short')]+[
                         iv(tab[k+'vs_P_target']),iv(tab[k+'vs_P_common'])])
                rate.append([ref(fmt(m,a),d/'messages.csv'),n,cell['bits'],cell['comparisons'],cell['requests']]+[
                    page('cal_'+tag,z)for z in ('B_common','B_wr','B_w','B_r','B_m','uniform','request','sampled')])
            aux.append([link]+[page('',t)for t in ('teacher_P','teacher_B','cal_B_joint','cal_B_separate','cal_1536_B_common','cal_6144_B_common')])
    h=['Setting','K','P fit','List P','List B','Separate','Equal cost','B list − P fit','B list − P list']
    return '\n\n'.join(['**Initial grammar**\n\n'+md(h,prior),'**Positive grammar**\n\n'+md(h,cal),
         md(['Setting','K','Bits','Unique','Sources','All','WR','W','R','M','Uniform','By request','Sampled'],rate),
         md(['Setting','Original P','Original B','Continuous common','Continuous separate','1,536','6,144'],aux)])
if __name__=='__main__':print(dict(query=query,school=school,project=project,book=book)[sys.argv[1]]())
