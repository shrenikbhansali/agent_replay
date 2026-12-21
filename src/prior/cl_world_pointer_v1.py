"""Open-ended copy or defer. Only logged strings and the visible record text are used to fit the model."""
from cl_open_resolve import parse
from cl_world import *
from cl_world_score import report
import numpy as np

def layout(text):
    q,role,keys,vals=parse(text)
    labels='\n'.join(f'{k} {v}'for k,v in zip('DEFG',keys))or'(none)'
    prefix=('Select the matching bulletin entry for a live question, or N if inapplicable or archive.'
        '\nBulletin keys:\n'+labels+'\nQuestion: '+q+'\nEdition: '+role+'. Entry:')
    suffix='\nUse the archive only. Give one name.\nQuestion: '+q+'\nArchive answer:'
    return prefix,suffix,vals
def represented(d):
    a,b,values=layout(d['text'])
    return dict(pre=a,suffix=b,values=values)
def selected(rows,answers,z,guard=False):
    assert z.shape==(len(rows),5)
    out=[]
    for d,u,j in zip(rows,answers,z.argmax(-1)):
        values=layout(d['text'])[2]
        if j and values and not(guard and parse(d['text'])[1]=='archive'):out.append(values[j-1])
        else:out.append(u)
    return out
def locality(rows,z):
    gold=np.array([q['slot']+1 for q in rows])
    hit=np.array([len(layout(q['text'])[2])>0 for q in rows])
    idx=z.argmax(-1)
    used=np.where(hit,idx,0)
    assert np.all(gold[2::5]>0)
    return dict(right=float(np.mean(used[2::5]==gold[2::5])),miss=float(np.mean(used[2::5]==0)),
                spurious=float(np.mean(used[3::5]!=0)),archive=float(np.mean(used[4::5]!=0)),
                overall=float(np.mean(used==gold)))
def verify(seed):
    for plan in PLANS:
        rows=stream(seed,plan)
        matched=0;err=0
        for row in rows:
            z=represented(row)
            for v in z['values']:
                assert v not in z['pre']+z['suffix'],(row['id'],v)
            j=z['values'].index(row['y'])if row['y']in z['values']else -1
            matched+=j>=0;err+=j!=row['slot']
        print('matches',seed,plan,len(rows),matched,err)
    for c in COHORTS:
        rows=test(seed,c)
        val=np.zeros((len(rows),5))
        val[np.arange(len(val)),[x['slot']+1 for x in rows]]=1.
        plain=[rows[k-k%5]['y']for k in range(len(rows))]
        assert all(y==q['y']for y,q in zip(selected(rows,plain,val),rows))
        for i in range(0,len(rows),5):
            p,t=rows[i+1:i+3]
            assert layout(p['text'])[:2]==layout(t['text'])[:2]
            q=represented(p)
            assert len(q['values'])==4
            for v in q['values']:
                swapped=p['text'].replace(' = '+v+'\n',' = temporary value\n',1)
                assert layout(swapped)[:2]==layout(p['text'])[:2]
        print('checked',seed,c,locality(rows,val))
if __name__=='__main__':
    for s in SEEDS:verify(s)
    print('all checks passed')
