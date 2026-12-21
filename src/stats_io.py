"""Output helpers. Keep result rows, IDs, endpoints and source paths."""
import csv
from pathlib import Path
import json
import sys
import hashlib
import numpy as np
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[1]
AUTO=ROOT.parent/'autoresearch'
sys.path.insert(0,str(AUTO))
RES=ROOT/'results'
RUNS=ROOT/'runs'


def write(name,rows):
    rows=list(rows)
    if not rows:raise ValueError(f'No rows for {name}')
    with (RES/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)


def load(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_rows(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def group(rows,keys):
    grouped=defaultdict(list)
    for row in rows:grouped[tuple(row[k] for k in keys)].append(row)
    return grouped


def means(rows,keys,values):
    table=[]
    for key,subset in group(rows,keys).items():
        result=dict(zip(keys,key))
        result.update(n=len(subset))
        result.update({v:np.mean([float(s[v]) for s in subset]) for v in values})
        table.append(result)
    return table
