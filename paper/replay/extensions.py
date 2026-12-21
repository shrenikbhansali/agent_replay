"""Read receipts to regenerate the fixed-position, token, household and acquisition results."""
from pathlib import Path
from support import fmt
import json,hashlib
HERE=Path(__file__).resolve().parent
def build(rows,item):
    root=HERE.parents[1]/'results/program'
    def fetch(tag):
        file=root/(tag+'.csv')
        receipt=json.loads((file.parent/'checked.json').read_bytes())
        assert receipt['files'][file.stem]==hashlib.sha256(file.read_bytes()).hexdigest()
        return rows(tag+'.csv')
    def store(name,lines):
        (HERE/'tables'/(name+'.tex')).write_text('\n'.join(' & '.join(line)+r'\\'for line in lines)+'\n')
    def score(q,*keys):return [fmt(q[k])for k in keys]
    def ci(z):return '[%s, %s]'%tuple(score(z,'lo','hi'))
    def pair(z,*keys):return ' / '.join(score(z,*keys))
    credit=[];names=[];order=[];traffic=[];game=[];retention=[];benefit=[]
    for b in ('7','1'):
        model=b+'B'
        p='775/olmo'+b+'/all/'
        avg=fetch(p+'means');diff=fetch(p+'effects')
        for v in 'MAUVB':
            z=item(avg,arm=v,group='earlier')
            assert z['n']=='1184'
            credit.append([model,v,*score(z,'D_method','R_method','D','R')])
        for key,text in [('A-M','A$-$M'),('V-U','V$-$U'),('role','Difference')]:
            z=item(diff,contrast=key,group='earlier',metric='V_method')
            names.append([model,text,fmt(z['value']),ci(z)])
        d=fetch('770/olmo'+b+'/1_PS/effects')
        for h,code in [('P','Start'),('S','End')]:
            q=lambda c:item(d,part='all',kind=h,draw='mean',assignment='mean',contrast=c,metric='joint')
            z=q('D')
            assert z['n']=='689'and z['apis']=='30'
            order.append([model,code,*[fmt(q(v)['estimate'])for v in ('match','conflict','B','D')],ci(z)])
        p='761/olmo'+b+'/all/'
        means=fetch(p+'means');t=fetch(p+'transitions');fees=fetch(p+'fees')
        for v in ('D','R','J','K','P','Q','E','RD','DR','B'):
            slots=[x for x in fees if x['arm']==v]
            assert len(slots)==3
            both=[item(means,arm=v,group=g)for g in ('incoming','earlier','all')]
            text=[pair(z,'D','R')for z in both]
            inp,pad=[format(sum(int(x[q])for x in slots),',')for q in ('inputs','padded')]
            traffic.append([model,v,*text,inp,pad])
        for g,which in [('incoming','All'),('incoming_novel','New')]:
            scores=[item(t,arm=v,group=g,before='retrieve',after='both')for v in ('R','K','B')]
            assert len(set(z['original']for z in scores))==1
            retention.append([model,which,scores[0]['original'],*[z['count']for z in scores]])
    p='756/olmo7/123/'
    means=fetch(p+'means');effects=fetch(p+'effects')
    for g,label in [('incoming','Incoming'),('earlier','Earlier'),('incoming_novel','Incoming, new'),('earlier_novel','Earlier, new')]:
        z=[item(means,variant='VX',group=g,state=w,policy=u)for w in ('before','after')for u in ('D','R')]
        game.append([label,*[fmt(a['win'])for a in z]])
    for v,u,label in [('VM','D','Direct'),('VL','R','Retrieved'),('VX','D','Mixed, direct'),('VX','R','Mixed, retrieved'),
                      ('VX','age','Mixed, age'),('VX','audit','Mixed, checks'),('VX','copy','Copy first')]:
        r=[item(means,variant=v,group='all',state=w,policy=u)for w in ('before','after')]
        benefit.append([label,*[fmt(a['win'])for a in r],*[str(round(float(a['tokens'])))for a in r]])
    z=item(effects,variant='VX',group='incoming-earlier',measure='substitution')
    assert fmt(z['value'],2)=='17.46'
    for k,v in dict(credit=credit,roles=names,other=order,practice=traffic,house=game,bothways=retention,rules=benefit).items():store(k,v)
