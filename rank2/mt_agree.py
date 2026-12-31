"""Compare the independent checker to the two WMT studies and check every missing entrant."""
import json,sys
import numpy as np
from pathlib import Path
from rank2.mt_data import ROOT,SEL,sha
from rank2.mt_admission import IDS,check_admission
from rank2.incoming import LOCK
from rank2.mt_verify import check
from rank2.label_lock import check_incoming
from rank2.mt_inference import SEED,DRAWS

DEFAULT=ROOT/'rank2/evidence'
def compare(ind=DEFAULT/'mt_independent.json',entrants=DEFAULT/'mt_entrants.json'):
    base=check()
    z=base['analyses']['main']
    direct=json.loads(Path(ind).read_text())
    new=json.loads(Path(entrants).read_text())
    a=check_admission()['panels'];b=check_incoming()['panels']
    assert direct['locks']==dict(admission_ids=sha(IDS),decisions=sha(SEL),incoming=sha(LOCK))
    assert new['primary']==sha(SEL) and new['omissions']==sha(IDS) and new['policies']==sha(LOCK)
    assert direct['seed']==new['seed']==SEED and direct['draws']==new['draws']==DRAWS
    assert base['groups']==direct['component_union']
    assert all(v==sha(ROOT/'rank2'/k) for k,v in new['code'].items())
    err=[]
    def check_values(x,y):
        diff=float(np.max(abs(np.array(x)-np.array(y))))
        assert diff<1.e-8,(x,y,diff)
        err.append(diff)
    def effect(x,y):
        check_values(x['mean'],y['value'])
        check_values(x['percentile95'],y['ci'])
        check_values(x['resample_sd'],y['se'])
        if 'family' in y:check_values(x['percentile98.75'],y['family'])
        # Local deletion diagnostics from direct.py omit untouched groups.
        if x.get('invalid_deletions')==0 and 'deletion_range' in x:
            check_values(x['deletion_range'],y['delete'])
    def treatment(x,y):
        effect(x['Full-Pair'],y['primary'])
        effect(x['Full'],y['scores']['Full'])
        effect(x['Pair'],y['scores']['Pair'])
    for k,x in direct['summary'].items():
        y=z['summary'][k if '-' in k else 'both-'+k]
        assert x['changed']==y['switch'] and x['panels']==y['panels']
        treatment(x,y)
    for k,x in direct['assessment'].items():
        y=z['panels'][k]
        assert y['n']==x['rows'] and y['documents']==x['components']
        treatment(x['effects'],y)
        if k not in a:continue
        group=new['panels'][y['lp']]
        assert group['key']==k and set(group['omissions'])==set(a[k]['omit'])
        for s,v in group['omissions'].items():
            assert v['choice']==b[k][s]['choice']
            check_values(v['full'],np.array(y['curves'])[:,-1])
            for m,h in v['shifts'].items():
                check_values(h['entry']+h['reselect'],h['overall'])
                check_values(h['after'],v['scores'][m])
            for name,c in v['choice'].items():
                check_values(v['scores'][name],v['full'][c])
                check_values(v['regret'][name],max(v['full'])-v['full'][c])
            check_values(v['scores']['Mix'],np.array(v['full'])@b[k][s]['mixed'])
        if y['lp']!='en-bho_IN':continue
        r=x['effects'];o=group['shy']
        for u,t in [('Incumbent_Full-Pair_on18','gain'),('Incumbent_Full-Pair_on17','incumbent_gain'),
               ('Interaction','interaction'),('Shy_grade','shy'),('Uniform','uniform')]:
            effect(r[u],o[t])
        for i,m in enumerate(y['models']):
            item=o['by_judge'][m]
            for u,t in [('Two-Uniform','two_uniform'),('Full-Uniform','full_uniform'),
                         ('exposure','exposure'),('remove_Shy','recovery')]:
                effect(r[m+'/'+u],item[t])
            check_values(direct['bho_curves']['K1_to_K18'][i],item['curve'])
            check_values(direct['bho_curves']['K1_to_K17'][i],item['excluding'])
    assert len(direct['assessment'])==28 and sum(len(x['omissions']) for x in new['panels'].values())==253
    print('PASS',len(err),max(err))
    return new

if __name__=='__main__':compare(*sys.argv[1:])
