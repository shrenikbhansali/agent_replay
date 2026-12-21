"""Paired ESA judgments on published WMT25 system outputs. No inference requires annotations."""
from stats_io import *
from wmt25_fetch import FILE,ITEM
import gzip
from collections import Counter
import wmt_data as wd

NAMES=('Claude-4','Gemini-2.5-Pro','Shy')
PAIRS=((0,1),(2,0),(2,1))
SPLIT='25esa'
GOLD=FILE.parent/'panel.npz'


def run():
    assert digest(FILE)==ITEM['sha256']
    hist={v['group'] for v in wd.load_inputs('train')}
    by=[];lab=[];languages=[];strings=[];overlaps=[];names=[];allcounts=Counter()
    rep=[];unknown=[];only=[];units=set();firsts=[]
    with FILE.open() as f:
        for idx,line in enumerate(f):
            row=json.loads(line)
            assert row['doc_id'] not in units
            units.add(row['doc_id'])
            language=row['doc_id'].split('_#_')[0]
            languages.append(language)
            code=language.split('_')[0].replace('-','')
            uid='25esa.'+hashlib.sha256(row['doc_id'].encode()).hexdigest()[:24]
            source=row['src_text']
            assert isinstance(source,str)
            group=wd.prompt_key(source)
            overlaps.append(group in hist)
            labels=[];people=[];trans=[]
            system={};pending={};unclear={}
            for name,recs in row['scores'].items():
                assert len(recs)==2
                cats=[];und=[];pure=[]
                for r in recs:
                    tags=[e['severity'].lower() for e in r['errors']]
                    assert set(tags)<={'minor','major','undecided'},set(tags)
                    und.append('undecided' in tags)
                    pure.append(set(tags)=={'undecided'})
                    allcounts.update(tags)
                    cats.append(2 if 'major' in tags else int(bool(tags)))
                system[name]=cats;pending[name]=und;unclear[name]=pure
            unknown.append([pending[name] for name in NAMES]);only.append([unclear[name] for name in NAMES])
            for name in NAMES:
                tar=row['tgt_text'][name]
                assert isinstance(tar,str)
                trans.append(hashlib.sha256(tar.encode()).hexdigest())
                labels.append(system[name])
                # Store only within-row equality matrices, not rater pseudonyms.
                people.append([r['annotator'] for r in row['scores'][name]])
                z=dict(lang=code,system=name,uid=uid,group=group,source=source,target=tar,doc=uid)
                rec=(labels[-1][0]==2,labels[-1][0]>0)
                firsts.append((z,tuple(map(int,rec)),'not_stored'))
            lab.append(labels)
            p=np.asarray(people,dtype=str).ravel()
            assert np.all(p!='')
            rep.append(p[:,None]==p[None])
            strings.append(np.equal.outer(trans,trans))
            by.append(system)
            names+=list(system)
    vocab=sorted(set(names))
    table=np.full((len(by),len(vocab),2),-1,dtype=np.int8)
    for j,item in enumerate(by):
        for k,v in item.items():table[j,vocab.index(k)]=v
    assert len(by)==2840 and len(units)==len(by)
    labels=np.array(lab,dtype=np.int8)
    np.savez_compressed(GOLD,y=labels,langs=np.array(languages),vocab=np.array(vocab),
         table=table,same_rater=np.array(rep),same_text=np.array(strings),prior=np.array(overlaps),unknown=np.array(unknown),only=np.array(only))
    wd.save(SPLIT,firsts)
    print('segments',len(by),'rows',len(firsts),'overlap',sum(overlaps),'systems',len(vocab),'counts',allcounts)
    print('tags and files',digest(GOLD),digest(wd.DATA/SPLIT/'inputs.jsonl.gz'))
    for i in range(len(NAMES)):
        print(NAMES[i],(labels[:,i]==2).mean(0),'rater overlap',np.mean(np.array(rep)[:,2*i,2*i+1]))


if __name__=='__main__':run()
