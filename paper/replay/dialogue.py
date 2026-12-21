"""Report dialogue transfer in the service-order design, respecting per-draw paired differences."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
def build(rows,item):
    lines=[];support=[]
    for m in ('olmo7',):
        path='765/'+m+'/12345_MLBP/'
        data,effects,changes,cross=[rows(path+f+'.csv')for f in ('levels','effects','changes','cross')]
        for part in ('novel','value','all'):
            withdraw={}
            for group in ('incoming','earlier'):
                query=dict(part=part,panel=group,order='pool')
                def row(v,c,h):return item(data,**query,policy=v,view=c,phase=h)
                def interval(metric):
                    r=item(effects,**query,contrast=metric)
                    return [100*float(r[w])for w in ('value','lo','hi')]
                z=[100*float(row('B',c,h)['joint'])for h in ('before','after')for c in 'FL']
                v=interval('B.withdraw')
                assert abs(z[1]-z[0]-z[3]+z[2]-v[0])<1e-9
                withdraw[group]=v[0]
                api=row('B','F','before')
                g={'incoming':'Incoming','earlier':'Earlier'}[group]
                h={'novel':'New call','value':'New value','all':'All'}[part]
                lines.append(g+' & '+h+' & '+api['unique']+' & '+api['dialogues']+' & '+
                    ' & '.join('%.2f'%x for x in z)+r' & $%.2f\ [%.2f,%.2f]$\\'%tuple(v))
                if part=='novel'and group=='incoming':
                    by=[x for x in cross if x['policy']=='B'and x['part']==part and x['panel']==group and x['before']=='L']
                    assert sum(int(x['count'])for x in by)==546 and sum(int(x['count'])for x in by if x['after']=='both')==420
                    assert (api['unique'],api['dialogues'])==('469','251')
                    assert [round(x,2)for x in z+v]==[20.34,43.91,65.88,68.18,21.26,17.38,25.17]
            r=item(changes,order='pool',part=part,contrast='B.withdraw')
            assert abs(100*float(r['value'])-withdraw['incoming']+withdraw['earlier'])<1e-9
    (HERE/'tables'/'dialogue.tex').write_text('\n'.join(lines)+'\n')
