"""Public C2A data only. Verify against the authors' inventories at pinned revisions."""
import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1] / "external"
BENCH = '76e9806cbd77860265fab7c3473e94860c5014bb'
RUNS = '9fb1d84cd4f02140a400efe223c445b254869060'
URL = "https://huggingface.co/datasets/observeai/{repo}/resolve/{revision}/{path}"
CACHE = {}
S = requests.Session()


def fetch(repo, revision, path, checksum=None):
    if Path(path).is_absolute() or '..' in Path(path).parts:
        raise ValueError(path)
    dst = ROOT / repo / path
    if dst.is_file():
        if checksum is not None and hashlib.sha256(dst.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Local copy fails check: {dst}")
        return dst
    url = URL.format(repo=repo, revision=revision, path=path)
    for attempt in range(5):
        try:
            r = S.get(url,timeout=(15,90))
            r.raise_for_status()
            b = r.content
            if checksum is not None and hashlib.sha256(b).hexdigest() != checksum:
                raise ValueError(f"Remote copy fails check: {path}")
            dst.parent.mkdir(exist_ok=True,parents=True)
            with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as f:
                f.write(b)
            os.replace(f.name, dst)
            print(path,len(b),flush=True)
            return dst
        except requests.RequestException as e:
            if attempt==4: raise
            print(str(e).split('?')[0][:200],flush=True)
            time.sleep(2**(attempt+1))


INVENTORIES = {
    'c2a-bench': (BENCH, 'b0b72207838eaacb9d33a70f4f43db478f814033e5fd1b609e2e825a9e5242ca'),
    'c2a-bench-runs': (RUNS, 'd0cc0d68cc757949c229e482a0566ca6bc624f536de728410ab439ca895583d3')
}


def inventory(repo):
    if repo not in CACHE:
        rev,sha = INVENTORIES[repo]
        f = fetch(repo, rev, 'inventory.json', sha)
        CACHE[repo] = {r['path']:r['sha256'] for r in json.loads(f.read_text())['files']}
    return CACHE[repo]


def get(repo,path):
    dst=fetch(repo,INVENTORIES[repo][0],path,inventory(repo)[path])
    return dst


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--set',choices=['metadata','redwood','skyway','all'],default='metadata')
    args=parser.parse_args()
    for repo in INVENTORIES:
        # At the pinned runs commit the card changed after the inventory was built.
        # Pin this non-data file separately. All experiment inputs must pass the original digests.
        if repo == 'c2a-bench-runs':
            fetch(repo, RUNS, 'README.md', 'c9a7bc98a8b728c13166128fc3204353fd695280b562ef538c0e1c463342ae9c')
        else:
            get(repo,'README.md')
        if repo=='c2a-bench':
            for path in inventory(repo):
                if path.startswith("skyway-air/seed/") and path.split("/")[-1] in {"approvals.json","refunds.json","credits.json","reimbursements.json","bag_reports.json","bookings.json","flights.json"}:
                    get(repo,path)
                if re.fullmatch(r'(skyway-air|redwood-inference)/(stages/\d+/(rules|changes|test|facts)|task|train)\.json',path):
                    get(repo,path)
        else:
            for domain in ['redwood-inference','skyway-air']:
                table=get(repo,f'data/{domain}.jsonl')
                if args.set=='all' or domain.startswith(args.set):
                    for line in table.read_text().splitlines():
                        d=json.loads(line)
                        assert d['benchmark_revision']==BENCH
                        assert d['benchmark_inventory_sha256']==INVENTORIES['c2a-bench'][1]
                        for stage in range(6):
                            get(repo,f"{domain}/{d['id']}/stages/{stage}/results.json")


if __name__=='__main__':
    main()
