"""Write the matched support tables for order-complete SGD panels from certified outputs."""
from pathlib import Path
import sys,csv,hashlib,collections,json
ROOT=Path(__file__).resolve().parents[1]
def report(b):
    assert b in ('1','7')
    m='olmo'+b
    q=ROOT/'results/program/765'/m/'12345_MLBP'
    stamp=json.loads((q/'checked.json').read_bytes())
    def read(k):
        f=q/(k+'.csv')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==stamp['files'][k]
        with f.open()as h:return list(csv.DictReader(h))
    levels=read('levels');d=read('effects');e=read('changes');x=read('cross');fees=read('fees');over=read('overlap')
    rows=[];say=rows.append
    say('# Service introductions for OLMo 2 '+b+'B across all five training orders\n')
    say('[Plan](763_pre.md) · [Certified results](../results/program/765/'+m+'/12345_MLBP/checked.json) · [All effects](../results/program/765/'+m+'/12345_MLBP/effects.csv) · [Transition blocks](../results/program/765/'+m+'/12345_MLBP/cross.csv) · [Refresh script](../src/report765.py)\n')
    say('The service curriculum uses 400 teaching calls in 192 training dialogues and 520 development calls in 256 different dialogues. For each service introduction after the first, we install the current signatures and examples and assess all available services before and after the parameter update. Signatures are always visible. F gives signatures alone and L adds the nearest two examples. Each history is trained separately from the same initial model. M always practices in F, L always practices in L, B alternates within each teaching slot and P reassigns intact example blocks among the recipients in each step. Correctness requires both the method and the string-valued arguments.\n')
    def tab(labels):
        say('| '+' | '.join(labels)+' |');say('|'+'|'.join(['---']+['---:']*(len(labels)-1))+'|')
    def row(label,z):say('| '+label+' | '+' | '.join(map(str,z))+' |')
    def get(ary,**x):
        z=[r for r in ary if all(r[k]==v for k,v in x.items())]
        assert len(z)==1,(x,len(z));return z[0]
    def value(q):return '%.2f'%(100*float(q))
    def band(r):
        mid=value(r['value'])
        return mid+' ['+value(r['lo'])+', '+value(r['hi'])+']'if r['lo']else mid+' (sparse)'
    def ef(panel,part,metric,o='pool'):return band(get(d,panel=panel,part=part,order=o,contrast=metric))
    def change(part,metric):return band(get(e,part=part,order='pool',contrast=metric))
    def lev(panel,part,v,metric):
        return [value(get(levels,order='pool',panel=panel,part=part,phase=a,view=c,policy=v)[metric])for a in ('before','after')for c in 'FL']
    say('Calls are averaged within dialogue first, then across eligible dialogues within service, across eligible services at a release, across releases, then across orders. The same 10,000 dialogue resamples in each service are used for all policies and decision times. Draws missing an eligible service are excluded. Each interval requires 95% complete draws. The intervals reflect the dialogues for these fitted histories. Repeated presentations across curricula have no extra statistical independence. A new payload is a complete nonempty call absent from teaching through that release. A new value requires at least one argument value absent from all calls taught by then.\n')
    say('## Contribution of the examples on a mixed learner\n')
    tab(['Group','Decisions','Distinct calls','Dialogues','Before (pp)','After (pp)','Reduction (pp)'])
    for h in ['incoming','earlier']:
        for p in ['all','novel','value']:
            z=get(d,order='pool',panel=h,part=p,contrast='B.withdraw')
            row(h+' '+p,[z['n'],z['unique'],z['dialogues'],ef(h,p,'B.pre'),ef(h,p,'B.post'),band(z)])
    say('\nAdditional reduction for incoming calls over earlier calls on the novel subset is **'+change('novel','B.withdraw')+'** points. On all decisions the difference is '+change('all','B.withdraw')+' points.\n')
    tab(['Incoming novel calls with B (%)','Before F','Before L','After F','After L'])
    for k in ('joint','method','arguments','valid','declared'):row(k,lev('incoming','novel','B',k))
    say('\n### Primary estimates in each order\n')
    tab(['Order','B reduction on incoming novel calls (pp)','Change in assistance from L vs P on earlier calls (pp)'])
    for o in '12345':row(o,[ef('incoming','novel','B.withdraw',o),ef('earlier','all','L-P.post',o)])
    say('\n### Where the initially assisted successes go\n')
    u=[r for r in x if r['policy']=='B'and r['panel']=='incoming'and r['part']=='novel']
    def num(a,b,t):return sum(int(r['count'])for r in t if (not a or r['before']==a)and (not b or r['after']==b))
    assert num(None,None,u)==int(get(d,panel='incoming',order='pool',part='novel',contrast='B.pre')['n'])
    assert not any(r['before']not in ['neither','F','L','both']for r in u)
    say('Raw decision events are counted once per curriculum. Rows give the state before and columns the state after. These counts do not use the service weights of the primary estimates.\n')
    modes=['neither','F','L','both']
    tab(['Before / after','Neither','F only','L only','Both'])
    for a in modes:row(a,[num(a,b,u)for b in modes])
    say('\nAmong events correct only with examples before training, '+str(num('L','both',u))+' of '+str(num('L',None,u))+' become correct under both displays. This is a descriptive conditioning on prior success. It cannot attribute the change to the retrieved example itself.\n')
    tab(['Breakdown','L only before','Both after','F only after','L only after','Neither after'])
    for k in ['order','service']:
        for val in sorted({r[k]for r in u}):
            sub=[r for r in u if r[k]==val];row(k+' '+val,[num('L',b,sub)for b in (None,'both','F','L','neither')])
    say('\n## Reassigning example blocks\n')
    tab(['Group','L versus P change in example benefit before (pp)','After (pp)','Before minus after (pp)','P minus L under L after (pp)'])
    for h in ['earlier','incoming']:
        row(h,[ef(h,'all',k)for k in ['L-P.pre','L-P.post','L-P.withdraw','P.L-L.L.after']])
    say('\nThe incoming minus earlier difference in the post-update dependence contrast is '+change('all','L-P.post')+' points. Check each endpoint. A larger difference between assisted and direct calls can arise from a loss of direct success.\n')
    for h,p in [('incoming','novel'),('earlier','all'),('incoming','all')]:
        say('### '+h.capitalize()+' '+p+'\n')
        tab(['History and metric (%)','Before F','Before L','After F','After L'])
        for v in 'MLBP':
            for metric in ['joint','valid']:row(v+' '+metric,lev(h,p,v,metric))
    say('\n### Exposure and numerical checks\n')
    tab(['Training policy','Total slots','Example pairs','Reassigned','Full copies','Correct method','Logical inputs','Padded'])
    for v in 'MLBP':
        sub=[r for r in fees if r['policy']==v];assert len(sub)==40
        def total(*fields):return sum(int(r[q])for q in fields for r in sub)
        row(v,[total('n')]+[total('new_'+k,'old_'+k)for k in ['show','move','copy','method']]+[total('inputs'),total('padded')])
    for o in '12345':
        for i in '12345678':
            z=[r for r in fees if r['stage']==i and r['order']==o and r['policy']in 'LP']
            assert len(z)==2 and all(z[0][k]==z[1][k]for k in ('sizes','schedule','demonstrations','inputs','targets'))
    say('\nThe training bills sum over all five independent runs per policy. P and L share batch-level targets, demonstrations, schedule and unpadded input lengths. P redistributes whole blocks across the batch, which can mix incoming and earlier slots. F and L always refer to the same deployment inputs across learners. For '+str(len(over))+' comparisons with earlier runs using identical prompts, '+str(sum(abs(int(r['change']))for r in over))+' exact-call indicators change on rebatching, a net change of '+str(sum(int(r['change'])for r in over))+' correct calls. All reported estimates use the newly evaluated matched batches.\n')
    path=ROOT/'notes'/('765_'+b+'b.md')
    path.write_text('\n'.join(rows)+'\n')
    print('verified',m,path)
if __name__=='__main__':
    for b in sys.argv[1:]:report(b)
