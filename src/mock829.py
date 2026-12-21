"""Verify estimator signs against an older, known result. Test call compilation without new scores."""
import os,sys,sqlite3
import measure828 as study
from measure828 import grade,paired,ARMS,FORMS,sheet,design,Path,sha,hx
from mark827 import paths
def mock(m,s):
    fixtures,_,_=paired.input_rows(m,s)
    ref={(x['group'],x['view'],x['metric']):x for x in sheet(paired.OUT/m/s/'effects.csv')if x['contrast']=='A-M'}
    for c in ('own','other'):
        def pick(v,f):
            if v=='B':return v
            j=FORMS.index(f)
            t=design.TREAT[v][j if c=='own'else 1-j]
            return 'A' if t=='+'else 'M'
        source={k:{v+f:row[pick(v,f)] for v,f in ARMS}for k,row in fixtures.items()}
        tab=study.analyze(m,s,source);cnt=0
        for r in tab['effects']:
            w=r['contrast']
            if w not in ('own','other','A-M'):continue
            row=ref[r['group'],r['view'],r['metric']]
            for field in ('value','lo','hi'):
                if row[field]=='':
                    assert r[field]==''
                else:
                    expected=float(row[field])if w in (c,'A-M')else 0.
                    assert abs(expected-r[field])<1e-10,(field,r,row)
            cnt+=1
        assert cnt==3*len(ref)
        print('recovered',m,s,c,cnt,flush=True)
    # Route the same legal public command through all twenty conditions. It must use one outcome per request.
    i=1;k=str(i);comp={v:{k:{}}for v in design.ARMS}
    for f in FORMS:
        msgs,routes,bank,_=design.episodes(s,i,f)
        call=design.source(s,i)[0][0]['call']
        assert design.interpret(design.render(call.split(' | '),f),bank,f)==call
        for v in comp:
            comp[v][k][f]={h:dict(text=call,inputs=1,outputs=2,digest=h)for h in msgs}
    slots,trials,_=paths.action_table(s,k,comp)
    assert len(slots)==168 and len(trials)==20 and all(t==trials['BFD']for t in trials.values())
    outcomes={}
    for x in design.ref.entries(s,i):
        u=x['case'];idx=trials['BFD'][u]
        outcomes[idx]=dict(case=u,mission=hx(x['q']),win=0,steps=0,path=[],reason='mock',invalid=0)
    g=dict(slots=slots,plans={k:trials},outcomes=outcomes,lines=comp)
    _,desc=design.lib.audit.enrolled()
    arrived={x['case']:j for j in range(6)for x in design.prev.public(s,j)[32:]}
    rows=grade.process(m,s,k,g,desc,arrived)
    assert len(rows)==1680 and sum(r['incoming']for r in rows)==840
    assert all(r['D_win']==r['R_win']==0 and r['D_path']==r['R_path']for r in rows)
    assert all('src/'+x+'.py'in grade.pins(m,s)['files']for x in ('format823','rotate825','paths826','mark827'))
    print('fixture passed',len(rows),sha(Path(study.__file__)),hx(trials))
if __name__=='__main__':os.umask(0o077);mock(*sys.argv[1:])
