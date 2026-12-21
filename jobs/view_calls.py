"""Concise renderer of the audited, history-paired JSON action reports."""
import argparse,csv
from pathlib import Path
def show(m):
    d=Path('results/cl/calls_'+m)
    if not d.is_dir():
        print(m,'not evaluated')
        return
    def data(name):
        p=d/(name+'.csv')
        return list(csv.DictReader(p.open()))if p.is_file()else []
    def fmt(v,k=100):return f'{float(v)*k:.2f}'
    def tab(row,keys):return ' '.join(fmt(row[t])for t in keys.split())
    calls=data('calls_mean')
    other=data('other_mean')
    learning=data('learning_mean')
    print(m,'free exact legal slot raw center rendered all8 override explicit pair same strict-n,free primary 2nd 3rd')
    for r in calls:
        if r['kind']!='implicit'or r['tool']!='all':continue
        k=r['stage']
        def find(source,**kwargs):
            return next((v for v in source if v['stage']==k and all(v[t]==a for t,a in kwargs.items())),{})
        a=find(data('paired_mean'),subset='strict')
        b=find(data('paired_mean'),subset='all')
        print(k,tab(r,'correct exact valid slot raw center render_center'),fmt(find(data('strict8_mean'))['correct']),
              *(fmt(find(calls,tool='all',kind=u)['correct'])for u in ('single','explicit')),tab(b,'both same'),
              (str(a['groups'])+' '+fmt(a['score']))if a else '- -','|',*(fmt(find(other,tool='all',team=g)['correct'])for g in ('current','familiar','fresh')))
    print('stage method, profile, mistakes/16, first, identified by turn')
    for v in learning:
        p=next(u for u in data('bindings_mean')if u['method']==v['method']and u['stage']==v['stage'])if v['method']in ('raw','center')else {}
        print(v['stage'],v['method'],fmt(p['correct'])if p else '-',fmt(v['mistakes'],1),fmt(v['first']),fmt(v['turns'],1))
    for v in data('calls_effects'):
        if v['kind']=='implicit'and v['tool']=='all':
            vals=[float(x['correct'])for x in data('calls_diff')if all(x[t]==v[t]for t in ('tool','arm','base','kind'))]
            print(v['arm'],'-',v['base'],tab(v,'correct correct_min correct_max'),f'{sum(z>0 for z in vals)}/{len(vals)}')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('models',nargs='*',default=['olmo1','olmo7'])
    for m in p.parse_args().models:show(m)
