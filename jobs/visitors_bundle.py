"""Make a local, portable reading copy. No network requests or scheduling."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile,ZIP_DEFLATED
import json,re
base=Path(__file__).resolve().parents[1]
dest=base/'visitors_review.zip'
notes="""# How Many Corrections Does a Forgetful Agent Need?

Private development copy, 16 December 2026. Open paper/visitors.pdf for the manuscript and demo/memory.html for an offline inspection of the simulated tool calls. The interactive example is a single demonstration from a larger paired experiment. Nothing is sent to an API.

## Reading the evidence

The initial results are for rank-eight attention adapters. The intended seven-projection replication is separate and still in progress. All experiments are controlled interventions on fictional customers. The strongest result supplies an exact list of unnamed preferences. The weaker access conditions, changing preferences, negative feedback-learning outcome and limits of the information claims are in the manuscript. This is a local reading package, not a complete training release.

Tables under results/cl are numeric summaries by seed and by method. In the visits folder the primary method is matching at stage shuffle. The second training group had random reassignment at each step. At stage familiar, a third group used stable assignments with the original schemas. At fresh, the third group used other schemas. Within a split the same two histories are evaluated across conditions. Repeated customer visits or display orders do not give independent trials. The code objective in codes/operating.csv is for a hypothetical uniform source. Realized conditional savings are the gain column of each model's mean.csv in codes.

## Code

Use Python 3 with NumPy and SciPy. The executables in src implement policies and the information diagnostics. To check the exact counting result from a writable extracted directory, run python3 src/cl_codes_test.py. This regenerates results/cl/visits/codes/cdf.csv. For a minimal interactive study use the self-contained HTML file. Other tables are frozen exports from the larger experiment in the shared research workspace. They are included for inspection without access to a GPU.

## Manuscript

The typeset PDF is ready to read. If rebuilding, use a full TeX Live installation with the ICML 2027 template and run bash paper/build.sh visitors. For the standalone copy the bibliography has been restricted to the cited entries. All proofs, figures and table text used by this draft are included. SHA256SUMS lists the digest of each file as packaged.
"""
c={'README.md':notes.encode()}
def collect(name):
    p=base/name
    assert p.is_file(),name
    c[name]=p.read_bytes()
for path in ['paper/visitors.pdf','paper/visitors.tex','paper/build.sh','paper/figures/visitors.pdf','paper/figures/visitors_changes.pdf',
              'paper/memory/call_protocol.tex','paper/memory/visits.tex','demo/memory.html','paper/icml2027.sty','paper/icml2027.bst',
              'paper/algorithmic.sty','paper/algorithm.sty','paper/fancyhdr.sty']:
    collect(path)
for p in sorted((base/'paper/visit').glob('*.tex')):collect(str(p.relative_to(base)))
for name in 'profile_memory roster_policy revisable_policy receipt_policy visit_codes feedforward cl_codes_test'.split():collect('src/'+name+'.py')
needed=set()
for line in (base/'paper/build/visitors.aux').read_text().splitlines():
    if line.startswith(r'\citation{'):needed.update(line.split('{',1)[1].split('}')[0].split(','))
assert len(needed)>15
for name in 'references rare_refs continual_refs memory_refs'.split():
    path='paper/'+name+'.bib'
    chunks=re.split(r'(?m)(?=^@\w+\{)',(base/path).read_text())
    chunks=[r for r in chunks if r.startswith('@')and r.split('{',1)[1].split(',',1)[0]in needed]
    c[path]=('\n'.join(chunks)+'\n').encode()
    for r in chunks:needed.remove(r.split('{',1)[1].split(',',1)[0])
assert not needed,needed
for m in ('olmo7','olmo1'):
    for directory,names in [('calls_'+m,'calls_mean calls_split paired_mean'),('visits/'+m,'total_mean total_splits effects_mean'),
          ('visits/codes/'+m,'mean split histograms'),('visits/receipts/'+m,'mean splits'),('visits/revisions/'+m,'mean split'),
          ('visits/responses_'+m,'scores_mean scores_split capacity_mean')]:
        for key in names.split():collect('results/cl/'+directory+'/'+key+'.csv')
for key in 'prior/prior codes/cdf codes/feedforward codes/operating codes/first_cost revisions/prior_mean revisions/service_mean'.split():
    collect('results/cl/visits/'+key+'.csv')
assert not any(b'/storage/ice' in a or b'/home/hice' in a for a in c.values())
c['SHA256SUMS']=''.join(sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(c.items())).encode()
path=dest.with_suffix('.tmp')
with ZipFile(path,'w',compression=ZIP_DEFLATED,compresslevel=6)as z:
    for k,v in sorted(c.items()):z.writestr(k,v)
with ZipFile(path)as z:
    assert z.testzip()is None
    assert all(z.read(k)==v for k,v in c.items())
path.replace(dest)
print(len(c),dest.name,dest.stat().st_size,sha256(dest.read_bytes()).hexdigest())

