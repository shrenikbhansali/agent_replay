"""Assemble the versioned audit archive. All inclusions are explicit."""
import json,sys,hashlib,gzip
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from rank2.bundle_audit import source_module
ROOT=Path(__file__).resolve().parents[1]
def main(dest):
    data={}
    def put(rel,b):
        assert not Path(rel).is_absolute() and '..' not in Path(rel).parts
        if rel.endswith('.gz'):s=gzip.decompress(b)
        elif rel.endswith('.pdf'):s=b''
        else:s=b
        for term in [b'/storage/ice',b'agent_replay',b'sbhansali',b'research-acl-',b'shrenik',b'/home/hice1']:
            assert term not in s.lower(),(rel,term)
        assert rel not in data or b==data[rel]
        data[rel]=b
    def include(pattern):
        a=list(ROOT.glob(pattern));assert a,pattern
        for p in a:
            assert p.is_file() and not p.is_symlink(),p
            put(p.relative_to(ROOT).as_posix(),p.read_bytes())
    for name in ('ten ten_exact ten_search grid_check release_check tiny short_table rotation_risk shape reader '
        'table_audit receipt verify_prefix verify_bands bundle_audit source_gsm verify_gpqa rubric5 '
        'test_shape test_table_audit test_rubric5 test_verify_gpqa test_verify_prefix test_verify_bands '
        'census census_field trajectory generator_test generator_curves generator_lock generator_plan '
        'generator_stage generator_screen verify_generator auc_gap cost_curve replay decision panel '
        'coverage cohort bank encode infer prefix_search histogram histogram_check sparse bands h7_grades '
        'acquire regrade structure transfer utility shape_study shape_collect shape_verify').split():
        include('rank2/'+name+'.py')
    for pat in ('rank2/replay.cpp rank2/practice2.json rank2/examples/* rank2/paper_refs.bib '
            'rank2/interpolation_prior.bib rank2/practice2.bib rank2/practice.bib '
            'paper/ranking-reports/*.tex paper/ranking-reports/*.py paper/ranking-reports/paper.pdf '
            'paper/ranking-reports/make.sh').split():include(pat)
    for item in 'blind_artifacts verify_gpqa ten practice practice2 rubric5 table_audit shape histogram majorization reporting_game identified stratum_audit generator_screen h7_grades'.split():
        include('rank2/'+item+'.md')
    for group in 'generators readers census receipts prefix rubric pickgap reporting shape decision inverse'.split():
        include('rank2/evidence/'+group+'/*')
    for name in 'gpqa_certificate gpqa_replay ace_inputs quant_inputs rb_inputs rbsource_inputs cohort labels generator_screen'.split():
        include('rank2/evidence/'+name+'.json')
    for pat in ['prereg/rank2_generators*','prereg/rank2_transfer.md','prereg/rank2_decision_v1.md']:
        include(pat)
    put('rank2/__init__.py',b'')
    put('rank2/rebuild_gsm.py',source_module())
    z=json.loads((ROOT/'.bench/rank2/8141291/gsm/manifest.json').read_text())
    put('rank2/evidence/gsm_inputs.json',json.dumps({k:z[k] for k in ['inputs','part','split']},indent=2).encode())
    put('README.md',(ROOT/'rank2/artifact.md').read_bytes())
    sample=(ROOT/'rank2/practice2.md').read_text().split(chr(96)*3+'python\n')[1].split(chr(96)*3)[0]
    sample=sample.replace('open("practice2.json")','open("rank2/practice2.json")')
    put('rank2/rubric3.py',sample.encode())
    put('SHA256SUMS',''.join(hashlib.sha256(b).hexdigest()+'  '+n+'\n' for n,b in sorted(data.items())).encode())
    with ZipFile(dest,'x',compression=ZIP_DEFLATED) as f:
        for n,b in sorted(data.items()):
            info=ZipInfo(n,date_time=(2026,12,31,0,0,0));info.external_attr=0o644<<16
            f.writestr(info,b,compress_type=ZIP_DEFLATED)
    print(dest,len(data),dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())
if __name__=='__main__':main(Path(sys.argv[1]))
