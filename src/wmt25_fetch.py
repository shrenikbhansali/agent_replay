"""Download immutable WMT25 human annotations, verify published LFS digest."""
from stats_io import *
from model_fetch import CURL
from subprocess import run

ITEM=load(ROOT/'env/wmt25.json')
FILE=ROOT/'external/wmt25'/Path(ITEM['file']).name


if __name__=='__main__':
    FILE.parent.mkdir(parents=True,exist_ok=True)
    if not FILE.exists():
        url=f"https://media.githubusercontent.com/media/{ITEM['repo']}/{ITEM['commit']}/{ITEM['file']}"
        temp=FILE.with_suffix('.part')
        run(CURL+['--output',str(temp),url],check=True)
        assert temp.stat().st_size==ITEM['bytes'] and digest(temp)==ITEM['sha256']
        temp.replace(FILE)
    assert digest(FILE)==ITEM['sha256']
    print('verified',FILE,ITEM['sha256'])
