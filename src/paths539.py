"""First change in an executed history, paired by a fresh game. All denominators include ties."""
import sqlite3,re,collections,itertools,os,sys
from audit538 import ROOT,Path,read,write,put,hx,sha,json,FOLDER,NAMES,runfile,membership
PLAN=ROOT/'notes/539_pre.md'
OUT=ROOT/'results/program/539'
def histories(d,m,v,draw,mode):
    a,rows,proof=runfile(d,m,v,draw,mode)
    filename=Path(proof['file']);tag=filename.parent.name
    prefix='_'.join(['agent536',d,m,v,draw,tag,proof['job']])
    folder=ROOT/'runs'/prefix
    got=[r for z,r in map(json.loads,(folder/'rollouts.jsonl').open())if z==mode]
    assert len(got)==len(rows)
    for r,x in zip(got,rows):
        assert r['case']==x['case']and r['first']==x['initial']and r['mission']==x['mission']
        assert r['score']==float(x['reward'])and r['win']==int(x['win'])and len(r['path'])==int(x['steps'])
        assert not r['path']or r['path'][0]['before']==r['first']
        assert all(v['after']==w['before']for v,w in zip(r['path'],r['path'][1:]))
    return got,proof,rows
def kind(d,c):
    if d=='shop':
        if c=='click[buy now]':return 'submit'
        if c.startswith('search['):return 'search'
        if c in ('click[next >]','click[< prev]','click[back to search]'):return 'nav'
        if re.fullmatch(r'click\[[a-z0-9]{10}\]',c):return 'id_like'
        if c.startswith('click['):return 'button'
        return 'invalid'
    cmd=(c.split()or [''])[0]
    return cmd if cmd in 'go take clean heat cool move use pickup inventory look examine open close turn toggle drop'.split()else 'other'
def change(domain,a,b,same_h):
    left=a['path'];right=b['path'];n=min(len(left),len(right))
    assert all(a[k]==b[k]for k in ('case','first','mission'))
    j=0
    for u,v in zip(left,right):
        assert u['before']==v['before']
        if same_h and (u['rule']is not None or v['rule']is not None):
            assert u['rule']==v['rule']and u['cmd']==v['cmd']
        if u['cmd']!=v['cmd']:break
        assert u['after']==v['after']
        j+=1
    if j==n:
        assert len(left)==len(right)and a['score']==b['score']and a['win']==b['win']and a['end']==b['end']
        detail=dict(who='same',source='tie',left='same',right='same',valid='same',which=-1)
    else:
        u,v=left[j],right[j]
        assert (u['rule']is not None or u['reader'])and(v['rule']is not None or v['reader'])
        assert u['rule']is None or v['rule']is None
        who='auto_left'if u['rule']is not None else 'auto_right'if v['rule']is not None else 'models'
        if who=='models':
            cause='same_prompt'if u['reader']['digest']==v['reader']['digest']else'different_prompts'
            which=-1
        else:
            cause='automatic';which=u['rule']if u['rule']is not None else v['rule']
        detail=dict(who=who,source=cause,left=kind(domain,u['cmd']),right=kind(domain,v['cmd']),
             valid='both'if u['legal']and v['legal']else'only_left'if u['legal']else'only_right'if v['legal']else'neither',which=which)
    return dict(**detail,prefix=j,differ=int(j<n),prior_auto_L=sum(y['rule']is not None for y in left[:j]),
         prior_auto_R=sum(y['rule']is not None for y in right[:j]),gain=a['win']-b['win'],delta=a['score']-b['score'],
         winL=a['win'],winR=b['win'],union=int(a['win']or b['win']),both=int(a['win']and b['win']),
         attempts=2-b['win'],steps=len(right)+(1-b['win'])*len(left),
         calls=sum(y['reader']is not None for y in right)+(1-b['win'])*sum(y['reader']is not None for y in left))
def tally(rows):
    out=[]
    def single(field,value,x):
        n=len(x);count=lambda k:sum(z[k]for z in x)
        ret=dict(group=field,value=value,n=n,different=count('differ'),left_win=count('winL'),right_win=count('winR'),
                help=sum(r['gain']==1 for r in x),hurt=sum(r['gain']==-1 for r in x),net=count('gain'),
                gain=count('gain')/n,delta=count('delta')/n,union=count('union'),both=count('both'),prefix=count('prefix')/n,
                attempts=count('attempts'),steps=count('steps'),calls=count('calls'))
        assert ret['help']-ret['hurt']==ret['net']==ret['left_win']-ret['right_win']
        assert ret['union']==ret['right_win']+ret['help']==ret['left_win']+ret['hurt']
        return ret
    out.append(single('all','all',rows))
    for field in ('novel','who','source','valid','pair','left','right','which','changed_after'):
        tmp=collections.defaultdict(list)
        for r in rows:tmp[r[field]].append(r)
        out.extend(single(field,v,rs)for v,rs in sorted(tmp.items()))
    return out
def run(m,draw,modes,which='all'):
    assert modes in ('PH','PMHB')
    meta={};table=[];details=[];source={}
    for d in (list(NAMES)if which=='all'else [which]):
        arms={}
        for v in 'UR':
            for x in modes:
                k=v+x;episodes,proof,rows=histories(d,m,v,draw,x)
                arms[k]=episodes;source[d+'_'+k]=proof
            cluster,novel=membership(d,rows)
        for l,r in itertools.combinations(arms,2):
            l,r=(r,l) # The second named condition minus the first.
            common=(l[1]in 'HB')==(r[1]in 'HB')
            prefix=dict(domain=d,contrast=l+'-'+r)
            group=[]
            for i,(a,b)in enumerate(zip(arms[l],arms[r])):
                item=change(d,a,b,common)
                note=dict(**prefix,case=a['case'],novel=int(novel[i]),groupid=hx(cluster[i]),**item,
                  pair=item['left']+'-'+item['right'],changed_after=int(item['prefix']>0))
                details.append(note);group.append(note)
            table.extend(dict(**prefix,**line)for line in tally(group))
    target=OUT/m/('bank'+draw)/(modes+'_'+which)
    target.mkdir(exist_ok=False,parents=True)
    files={k:write(target/k,data)for k,data in [('changes.csv',details),('summary.csv',table)]}
    print('done',put(target/'audit.json',dict(files=files,inputs=source,
        pins={str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),PLAN,ROOT/'src/audit538.py']},job=os.environ['SLURM_JOB_ID'])))
    for r in table:
        if r['group']=='all':print(r['domain'],r['contrast'],*[r[k]for k in ('different','left_win','right_win','help','hurt','union')])
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

