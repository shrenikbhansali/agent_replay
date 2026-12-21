"""Report prespecified endpoints, reliability and manipulation. No model outputs or text keys."""
from pathlib import Path
import sys,csv,hashlib,collections,itertools,json,statistics
ROOT=Path(__file__).resolve().parents[1]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def num(x):return f'{float(x)*100:.2f}'
def ci(r):return num(r['value'])+' ['+', '.join(num(r[k])for k in ('lo','hi'))+']'
def stream(m):
    assert m in ('7','1')
    paths={i:ROOT/'results'/'program'/str(i)/('olmo'+m)for i in [884,902,904]}
    checks={k:json.loads((p/'checked.json').read_bytes())for k,p in paths.items()}
    for i in (902,904):assert checks[i]['ref']==sha(paths[884]/'checked.json')
    def read(i,key):
        p=paths[i]/(key+'.csv')
        assert checks[i]['files'][key]==sha(p)
        with p.open()as f:return list(csv.DictReader(f))
    def index(i,key,names):
        tab=read(i,key)
        g={tuple(x[k]for k in names.split()):x for x in tab}
        assert len(tab)==len(g);return g
    z=index(884,'levels','panel metric mode block rule endpoint')
    e=index(884,'effects','panel metric mode block rule baseline endpoint')
    a=index(902,'levels','panel block rule metric')
    r=index(902,'effects','panel block rule baseline metric')
    d=index(904,'summary','group signed phase branch')
    fees=read(884,'fees');nums=read(884,'numerics')
    def get(name,k,block='pool',panel='all',metric='joint'):
        return z[panel,metric,'signed'if k in ('J','familiar','conflict')else'serving',block,name,k]['value']
    def diff(h,g,k,block='pool',panel='all',metric='joint'):
        return e[panel,metric,'signed'if k in ('J','familiar','conflict')else'serving',block,h,g,k]
    def xt(h,g,k,block='pool',panel='all'):return ci(diff(h,g,k,block,panel))
    order=['0']+[h+c for c in '12'for h in 'TICUDH']
    for b,p in itertools.product(['pool','B'],['all','novel','fresh']):
        for h in order:
            assert abs(float(a[p,b,h,'mean']['value'])-float(get(h,'mean',b,p)))<1e-10
    pk=diff('T1','I1','J');assert abs(float(pk['value'])-checks[884]['primary'])<1e-10
    out=[]
    def row(*args):out.append('| '+' | '.join(map(str,args))+' |')
    def head(*args):row(*args);row('---',*(['---:']*(len(args)-1)))
    def para(t):out.extend([t,''])
    title='primary study'if m=='7'else'smaller-model replication'
    para('# Learning from approved proposals at '+m+'B, '+title)
    para('21 December 2026 · [Credit rules](879_pre.md) · [Four-display decomposition](901_pre.md) · [Practice](903_pre.md) · [Reproduce](../src/report910.py)')
    para(' · '.join(f'[{i} score certificate](../results/program/{i}/olmo{m}/checked.json), job {cert["job"]}'for i,cert in checks.items()))
    para(f"The predeclared contrast for the first cycle is **{ci(pk)} percentage points**. It compares ordinary replay of successful proposals T with independent pairing I, using the gap between familiar and conflicting deployments. The corresponding change under T from the original learner is **{xt('T1','0','J')}**. A positive contrast between T and I does not imply amplification over time.")
    para('Each parent tried 368 requests under four displays. The only feedback was an exact-call bit on its own free-form proposals. All six successors then practiced from this same collection. They separately tried 368 additional requests after the update and practiced from their own new successes. Each assessment uses the same 460 disjoint training-source development requests. No feedback on these probes. Each row averages the six assigned parents or reports the separate balanced parent B. These systems share an initialization. Assessment is a text comparison, with no service execution.')
    para('T replays successful displays. I preserves the two marginal frequencies separately for every request. C also preserves all four display totals in each optimizer step. U practices every accepted answer equally across the four displays. D gives all credit to unaided presentations. H concentrates it on displays that failed, falling back to U when all succeeded. A successful request receives as many units of credit as its number of successes. No rule can manufacture an answer when all four attempts failed.')
    para('## Behavior of the next learner')
    head('Rule','Familiar','Conflict','Gap','Neither','List','Examples','Both','Mean','Min','B mean','B min')
    for h in order:
        row(h,*[num(get(h,k))for k in ['familiar','conflict','J','D','F','R','L','mean','min']],
            num(get(h,'mean','B')),num(get(h,'min','B')))
    para('\nFamiliar, conflicting and their difference use 32 earlier APIs in 16 complete pairs, 320 requests. This is a diagnostic use of the initial assignment of the reference API. The other columns include 46 tools and all 460 requests, with no assignment at deployment. Min is the worst fixed display within each fit, averaged over fits. B has no assignment. Scores are percentages except differences in points.')
    head('Difference','Gap','Familiar','Conflict','Mean','Min')
    for h,g in [('T1','I1'),('T1','C1'),('T2','I2'),('T2','C2'),('T1','0'),('T2','0'),('I2','0'),('C2','0'),('U1','0'),('U2','0'),
          ('T1','U1'),('T2','U2'),('I2','U2'),('D2','U2'),('H2','U2'),('U2','U1')]:
        row(h+' − '+g,*[xt(h,g,k)for k in ('J','familiar','conflict','mean','min')])
    para('\nPaired percentile intervals use 10,000 stratified resamples within introduction release of API pairs for signed comparisons or APIs for deployment. All intervals condition on these fits and histories. Multiple comparisons are descriptive beyond the original primary contrast.')
    head('Block','Gap T1 − I1','Gap T2 − I2','Mean U1 − T1','Mean U2 − T2')
    def reverse(row):
        x=dict(row)
        for k,j in zip(['value','lo','hi'],['value','hi','lo']):x[k]=-float(row[j])
        return ci(x)
    for b in ['rep1','rep2','rep3','B']:
        row(b,*[xt('T'+i,'I'+i,'J',b)if b!='B'else'—'for i in '12'],
             *[reverse(diff('T'+i,'U'+i,'mean',b))for i in '12'])
    para('\n## Transfer beyond recurring answers')
    head('Subset','APIs','n','Gap T1 − I1','Mean T2 − parent','Mean U2 − parent','Mean U2 − T2','B mean U2 − T2')
    for p in ['all','novel','fresh']:
        g=diff('T2','0','mean',panel=p)
        row(p,g['apis'],g['n'],xt('T1','I1','J',panel=p)+' (n='+diff('T1','I1','J',panel=p)['n']+')',ci(g),
            xt('U2','0','mean',panel=p),*[reverse(diff('T2','U2','mean',b,p))for b in ['pool','B']])
    para('\nEvery request is new. Novel requires a nonempty reference call absent from the original teaching. Fresh excludes every call occurring in either practice wave as well, regardless of acceptance. The gap uses the subset of complete-pair APIs within each panel. Numbers of requests differ between this and the full service panel. Weight represented tools equally.')
    head('Rule','API','Arguments','Valid','Declared','Teaching copy','Strict')
    for h in order:row(h,*[num(get(h,'mean',metric=k))for k in ['method','arguments','valid','declared','copies','strict']])
    para('\nWhole-call success requires the right method and the exact typed argument map. The copy rate checks stripped text against the original teaching answers.')
    para('## What changed on the same requests?')
    head('Rule','Mean','Two','Three','Any','All','Newly reached','Lost','Within','Newly reached unaided')
    for h in order:
        row(h,*[num(a['all','pool',h,k]['value'])for k in ['mean','try2','try3','reach','uniform']],
            *[num(r['all','pool',h,'0',k]['value'])if h!='0'else'—'for k in ['gain','loss','within','direct_gain']])
    para('\nTwo and Three give success with a verifier after sampling that many distinct displays uniformly without replacement. Any uses all four. All requires the same request to be solved under every display. The three terms newly reached, lost and within sum to the change in mean since the parent. They are percentage points of original traffic. The last column is a contribution to unaided accuracy alone. All comparisons are conditional on the four greedy attempts, not an inventory of every latent ability.')
    head('Contrast','Mean','Any','All','Within','Unaided')
    for h,g in [('T1','I1'),('T2','I2'),('T2','0'),('I2','0'),('U2','0'),('T2','U2'),('H2','U2')]:
        row(h+' − '+g,*[ci(r['all','pool',h,g,k])for k in ['delta','reach','uniform','within','direct']])
    para('\nThe [16-by-16 transition counts](../results/program/902/olmo'+m+'/patterns.csv) and [five-state aggregation](../results/program/902/olmo'+m+'/counts.csv) include all blocks and the numerical repeat. Rows retain raw integer counts and weighted frequencies.')
    para('## What changed in practice?')
    head('Wave and rule','Success','Any','All','Singleton mass','Movable with I','Moved','To failed','Familiar in log','Familiar credit')
    for h in order[1:]:
        y=d['assigned','0',h[1],h[0]];y1=d['assigned','1',h[1],h[0]]
        row(h,*[num(y[k])for k in 'success reach perfect single eligible_move moved to_failure'.split()],
            num(y1['observed']),num(y1['trained']))
    para('\nMovements are percentages of the credit received by the same branch. The first seven numerical columns use all 46 tools in the six signed fits. The last two use only the 32 paired tools. The last column uses the weighting rule actually applied. Each cycle-two row begins from its own second-wave collection. Differences in approved actions in that wave are downstream of learning.')
    head('Rule','Approved calls','Requests','Steps','Updated prompts','Input tokens','Target tokens','Log inputs','Log outputs')
    for h in order[1:]:
        ix=[x for x in fees if x['cycle']==h[1]and x['branch']==h[0]and x['fit']!='B'];assert len(ix)==6
        row(h,*[f'{statistics.mean(float(x[k])for x in ix):,.1f}'for k in 'accepted covered steps n inp out log_inputs log_outputs'.split()])
    para('\nCounts are per assigned learner. Each wave costs 1,472 proposed actions per branch, with a shared physical collection at wave one. Training evaluates all four presentations even at zero credit. Token charges here exclude the 1,840 separate assessment calls per checkpoint.')
    diffcount=sum(int(x['score_diff'])for x in nums);total=sum(int(x['n'])for x in nums)
    para(f'Numerical repeats of T on X1 and Y1 disagree on {diffcount:,} of {total:,} assessment decisions over both cycles, with {sum(int(x["text_diff"])for x in nums):,} different texts. The adapters have identical hashes on {sum(int(x["adapters_equal"])for x in nums)} of four comparisons. See [the per-fit table](../results/program/884/olmo{m}/numerics.csv).')
    (ROOT/'notes'/('910_'+m+'b.md')).write_text('\n'.join(out)+'\n')
    print(m,checks[884]['job'],len(out),sha(ROOT/'notes'/('910_'+m+'b.md')))
if __name__=='__main__':stream(*sys.argv[1:])
