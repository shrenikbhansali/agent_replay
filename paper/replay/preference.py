"""Recover the deployment table, favorable controls and paired intervals from certified 862 outputs."""
from pathlib import Path
import itertools
HERE=Path(__file__).resolve().parent
def build(rows,item):
    table=[];appendix=[]
    for m,label in [('olmo7','OLMo 7B'),('olmo1','OLMo 1B'),('olmo13','OLMo 13B'),('zd','Zephyr 7B')]:
        means,effects,fits=[rows('862/'+m+'/'+v+'.csv')for v in ('means','effects','fits')]
        for kind in 'OA':
            spec=dict(kind=kind,part='all',search='E')
            def val(r):return 100*float(item(means,rule=r,**spec)['value'])
            def diff(r):return [100*float(item(effects,contrast='route-'+r,**spec)[k])for k in ('value','lo','hi')]
            def series(r):return {(x['draw'],x['assignment']):100*float(x['value'])for x in fits
                        if all(x[k]==v for k,v in spec.items())and x['rule']==r}
            for r in ('best','Bhalf','half','reverse','route','other'):
                f=series(r);assert len(f)==(18 if m=='olmo7'else 6)
                assert abs(val(r)-sum(f.values())/len(f))<1e-8
                if r!='route':assert abs(val('route')-val(r)-diff(r)[0])<1e-8
            assert all(abs(v-max(series('plus')[k],series('minus')[k]))<1e-8 for k,v in series('best').items())
            assert abs(2*val('half')-val('route')-val('reverse'))<1e-8
            delta,lo,hi=diff('best')
            if kind=='O':
                table.append(label+' & '+' & '.join('%.2f'%val(r)for r in ('best','route'))+r' & $%.2f$ & %.2f\\'%(delta,val('Bhalf')))
                if m=='olmo7':
                    assert all(x>series('best')[k]for k,x in series('route').items())
                    assert [round(x,2)for x in (val('route'),val('best'),delta,lo,hi,val('Bhalf'))]==[55.79,52.77,3.02,.06,4.68,55.85]
            appendix.append(label+' & '+('Order'if kind=='O'else 'List')+' & '+
                ' & '.join('%.2f'%val(r)for r in ('half','other','reverse','best','route','Bhalf'))+
                r' & $%.2f\ [%.2f,%.2f]$\\'%(delta,lo,hi))
    for name,data in [('repair',table),('restore',appendix)]:
        (HERE/'tables'/(name+'.tex')).write_text('\n'.join(data)+'\n')
