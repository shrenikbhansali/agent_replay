"""Metadata for the methods we actually discuss. Keep citations consistent with archived preprints."""
from cl_refs_meta import rm,ACL,ARX
from ref_bib import entry,escape,BASE,ROOT
import re,unicodedata

def refs():
    yield entry('inproceedings','anonrec',dict(author='Jara Uitto and Roger Wattenhofer',
          title='Ignorant vs. Anonymous Recommendations',booktitle='Algorithms -- ESA',year='2015',pages='1001--1012'))
    yield entry('inproceedings','pompref',dict(author='Craig Boutilier',title='A {POMDP} Formulation of Preference Elicitation Problems',
          booktitle='Proceedings of the Eighteenth National Conference on Artificial Intelligence',year='2002',pages='239--246'))
    yield entry('article','assignsense',dict(author='A. Volgenant',title='An addendum on sensitivity analysis of the optimal assignment',
          journal='European Journal of Operational Research',volume='169',year='2006',pages='338--339'))
    yield entry('article','cyclicchoice',dict(title='Estimating Semi-Parametric Panel Multinomial Choice Models Using Cyclic Monotonicity',
          author='Xiaoxia Shi and Matthew Shum and Wei Song',journal='Econometrica',volume='86',number='2',pages='737--761',year='2018'))
    yield entry('article','karpcycle',dict(author='Richard M. Karp',title='A characterization of the minimum cycle mean in a digraph',
          journal='Discrete Mathematics',year='1978',volume='23',number='3',pages='309--311'))
    yield entry('inproceedings','bcal',dict(author='Han Zhou and Xingchen Wan and Lev Proleev and Diana Mincu and Jilin Chen and Katherine Heller and Subhrajit Roy',
          title='Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering',
          booktitle='International Conference on Learning Representations',year='2024'))
    for k,code in ACL.items():
        s=(BASE/f'{k}.bib').read_text()
        assert code in s
        s=re.sub(r'(@[a-zA-Z]+\{)[^,]+,',r'\g<1>'+k+',',s)
        s=re.sub(r'    editor = ".*?",\n','',s,flags=re.S)
        s=re.sub(r'    (address|publisher|month|url|doi) = .*?,\n','',s)
        yield escape(s).strip()+'\n'
    for k,code in ARX.items():
        d=dict(re.findall(r'(\w+)=\{(.*)\}',(BASE/f'{k}.bib').read_text()))
        assert d['eprint']==code
        if k=='kairos':
            # PMLR 306, pp. 28584–28606 lists equal contributors in a different order than the preprint.
            yield entry('inproceedings',k,dict(title='{'+d['title']+'}',
              author='Fabre, Romain and Pilchen, Hippolyte and Talla, Franck Signe and Perez, Patrick and Grave, Edouard',
              booktitle='Proceedings of the 43rd International Conference on Machine Learning',
              year='2026',pages='28584--28606',volume='306',series='Proceedings of Machine Learning Research'))
            continue
        who=d['author']
        title=d['title']
        yield entry('article',k,dict(title='{'+title+'}',author=who,year=d['year'],journal='arXiv:'+code))
def fix(s):
    letters={'ğ':r'{\u{g}}','Ç':r'{\c C}','ü':r'{\"u}','Ü':r'{\"U}','í':r"{\'i}",'ū':r'{\=u}','ã':r'{\~a}','ó':r"{\'o}",'ł':r'{\l}',
       'ä':r'{\"a}','ő':r'{\H{o}}','Á':r"{\'A}",'ş':r'{\c s}','Ž':r'{\v Z}','ć':r"{\'c}",'Č':r'{\v C}', 'Ý':r"{\'Y}"}
    for a,b in letters.items():s=s.replace(a,b)
    return s
if __name__=='__main__':
    t=fix('\n'.join(refs()))
    print('non-ASCII',set(c for c in t if ord(c)>127))
    print('keys',t.count('@'))
    (ROOT/'paper/continual_refs.bib').write_text(t)
