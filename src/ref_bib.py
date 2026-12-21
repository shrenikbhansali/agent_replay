"""Construct the manuscript bibliography from pinned public metadata."""
from ref_meta import *
from pathlib import Path
import re
import unicodedata
import html


def escape(s):
    return s.replace('é',r"{\'e}").replace('è',r"{\x60e}").replace('ç',r"{\c{c}}").replace('á',r"{\'a}").replace('ö',r'{\"o}').replace('–','--').replace('’',"'").replace('\\x60e','\\'+chr(96)+'e')


def entry(kind,key,data):
    clean={k:escape(str(v)) for k,v in data.items() if v}
    return '@'+kind+'{'+key+',\n'+',\n'.join('  '+k+' = {'+v+'}' for k,v in clean.items())+'\n}\n'


def curated():
    for key in ACL:
        text=(BASE/f'{key}.bib').read_text()
        text=re.sub(r'(@[a-zA-Z]+\{)[^,]+,',r'\g<1>'+key+',',text)
        text=re.sub(r'    editor = ".*?",\n','',text,flags=re.S)
        text=re.sub(r'    (address|publisher|month) = .*?,\n','',text)
        text=re.sub(r'    doi = .*?,\n','',text)
        if 'pages =' in text:text=re.sub(r'    url = .*?,\n','',text)
        yield escape(text).strip()+'\n'
    for key in ('sion','gill','hodges','rounds','active_model','optimall'):
        a=load(BASE/f'{key}.json')
        title=re.sub('<.*?>','',a['title'][0])
        auth=' and '.join(r['family']+', '+r.get('given','') for r in a['author'])
        pages={'gill':'59--79','rounds':'e152'}.get(key,a.get('page','').replace('-','--'))
        yield entry('article',key,dict(title='{'+title+'}',author=auth,year=a['published']['date-parts'][0][0],
               journal=a['container-title'][0],volume=a.get('volume'),number=a.get('issue','').replace('-','--'),pages=pages,doi=a['DOI']))
    proceedings=dict(kossen=(2021,139,'5753--5763'),zrnic=(2024,235,'62993--63010'))
    for key,aid in ARX.items():
        text=(BASE/f'{key}.bib').read_text()
        d=dict(re.findall(r'(\w+)=\{(.*)\}',text))
        assert d['eprint']==aid
        author=d['author'].replace('Team OLMo','{Team OLMo}')
        title=d['title'].replace('Lp-norms',r'$L_p$-norms')
        if key in proceedings:
            year,volume,pages=proceedings[key]
            yield entry('inproceedings',key,dict(title='{'+title+'}',author=author,
               booktitle='Proceedings of the International Conference on Machine Learning',series='Proceedings of Machine Learning Research',
               volume=volume,pages=pages,year=year))
        else:
            num=aid
            p=ROOT/f'refs/{aid}.txt'
            if p.exists():
                v=re.search('arXiv:'+re.escape(aid)+r'(v\d+)',p.read_text()[:3000])
                if v:num+=v[1]
            yield entry('article',key,dict(title='{'+title+'}',author=author,year=d['year'],journal='arXiv:'+num))
    yield entry('article','trybula',dict(title='Minimax estimation of the parameters of the multivariate hypergeometric distribution',
        author=r'Trybu{\l}a, S.',journal='Applicationes Mathematicae',year=1985,volume=18,number=4,pages='559--570'))
    yield entry('article','neyman',dict(
        title='On the two different aspects of the representative method: The method of stratified sampling and the method of purposive selection',
        author='Neyman, Jerzy',journal='Journal of the Royal Statistical Society',year=1934,volume=97,number=4,pages='558--625'))
    yield entry('article','lohr',dict(title='Multiple-frame surveys for a multiple-data-source world',author='Lohr, Sharon L.',
        journal='Survey Methodology',year=2021,volume=47,number=2,url='https://www150.statcan.gc.ca/n1/pub/12-001-x/2021002/article/00008-eng.htm'))


if __name__=='__main__':
    entries=list(curated())
    text='\n'.join(entries)
    print('entries',len(entries),'unicode',sorted(set(c for c in text if ord(c)>127)))
    assert len(entries)==text.count('@')
    (ROOT/'paper/references.bib').write_text(text,encoding='ascii')
