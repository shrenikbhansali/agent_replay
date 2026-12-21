"""Census design risks for the prospective length sensitivity in study 110."""
import sys
import numpy as np
import stats_io as io
import xn
import length_stage as study
import point_law as law,point_report as shared

def block(sid):
    cfg=study.config()
    seal=study.load(study.RESULT)
    assert seal['launch']==study.digest(study.LAUNCH)
    cases=study.restore(study.BASE/'variants.npz',seal['views'])
    data=[]
    hits=[]
    proof=shared.proofs()
    for var in ('original','shape','complete'):
        bits=cases[f'{var}_{sid}']
        m=int(bits[0].sum())
        recs=shared.verify(m,law.all_rules(m),proof)
        for name,v in recs.items():
            for pos in (1,2):
                t=int((bits[0]&~bits[pos]).sum())
                u=int((~bits[0]&bits[pos]).sum())
                score=law.raw(v,t)/500**2
                view=dict(**xn.identifier(sid),variant=var,method=name,side=pos,m=m,t=t,u=u,gain=u-t,
                          mse_pp=score,pp=np.sqrt(score),norm=score*500**2*25000/max(1,m*m))
                data.append(view)
                if name=='quota':hits.append(view)
    io.write(f'length/risk_{sid}.csv',data)
    for r in hits:print(r['task'],r['size'],r['variant'],r['side'],r['m'],r['t'],r['gain'])


def collect():
    rows=sum([io.csv_rows(study.REPORT/f'risk_{i}.csv')for i in range(6)],[])
    assert len(rows)==6*3*7*2
    io.write('length/risks.csv',rows)
    results=[]
    for (task,v,meth),rs in sorted(io.group(rows,['task','variant','method']).items()):
        pp=[np.sqrt(np.mean([float(r['mse_pp'])for r in rs if r['side']==pos]))for pos in ('1','2')]
        assert len(rs)==6
        results.append(dict(task=task,variant=v,method=meth,s1=pp[0],s2=pp[1],worst=max(pp)))
    older={ (r['group'],r['method']):r for r in io.csv_rows(io.RES/'point/fresh_summary.csv')}
    for r in results:
        p=next(x for x in results if x['task']==r['task']and x['variant']==r['variant']and x['method']=='quota')
        r.update(ratio=r['worst']/p['worst'],diff=r['worst']-p['worst'])
        if r['variant']=='original':
            assert abs(r['worst']-float(older[(r['task'],r['method'])]['max_pp']))<1.e-10
        if r['method'] in ['mixed','stopped','quota']:
            print(r['task'],r['variant'],r['method'],round(r['worst'],7),round(r['ratio'],6))
    io.write('length/summary.csv',results)
    sens=io.csv_rows(study.REPORT/'sensitivity.csv')
    for (task,subset),rs in sorted(io.group([r for r in sens if r['lang']=='all'],['task','subset']).items()):
        print(task,subset,'sums',{k:sum(int(v[k])for v in rs)for k in ('shape','length','cross','n')})
        if task=='nli' and subset=='short':print([(r['sid'],r['slot'],r['length'])for r in rs])
    nli={r['variant']:r for r in results if r['task']=='nli'and r['method']=='mixed'}
    print('prediction sign',all((r['ratio']>1)==(nli['original']['ratio']>1) for r in nli.values()))
    print('prediction 25%',all((r['ratio']>=1.25)==(nli['original']['ratio']>=1.25) for r in nli.values()))


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:block(int(sys.argv[1]))

