import json, os, shutil
from pathlib import Path
from huggingface_hub import hf_hub_download

ROOT = Path('/storage/ice1/7/0/sbhansali8/auto/research')
BIRD_DBS = ROOT / '.bench/oral/bird/dbs'
BIRD_DBS.mkdir(parents=True, exist_ok=True)
LOCAL20 = ROOT / 'external/cl-data/bird462/db'
db_meta = json.load(open(ROOT / 'external/cl-data/bird462/db.json'))
REV, REPO = db_meta['rev'], db_meta['repo']

for p in sorted(LOCAL20.glob('*.sqlite')):
    dst = BIRD_DBS / p.name
    if not dst.exists():
        os.symlink(p, dst)

sqlites = sorted([x for x in db_meta['tree'] if x['path'].endswith('.sqlite') and x['size'] < 25*1024**2], key=lambda x: x['size'])
for item in sqlites[:35]:
    fn = Path(item['path']).name
    dst = BIRD_DBS / fn
    if not dst.exists():
        p = hf_hub_download(REPO, repo_type='dataset', filename=item['path'], revision=REV)
        shutil.copy2(p, dst)
        sz_mb = item['size'] / 1e6
        print(f'Downloaded {fn} ({sz_mb:.1f} MB)', flush=True)
print('Total BIRD DBs:', len(list(BIRD_DBS.glob('*.sqlite'))), flush=True)
