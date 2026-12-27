"""A file-based, sequential two-service audit. Python 3.10+ and NumPy."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import secrets
import numpy as np

if __package__:
    from .audit import COLUMNS, _read
    from .certify import Decision, known_labels, audit
else:
    from audit import COLUMNS, _read
    from certify import Decision, known_labels, audit


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def read_bank(file, slot, pure, cut):
    data = _read(file, COLUMNS)
    if len(data) != 2:
        raise ValueError("Exactly two services are required")
    names = sorted(data)
    keys = [(s, uid) for s in names for uid in sorted(data[s])]
    a = np.array([data[s][uid] for s, uid in keys], int)
    if pure:
        agreed = a[:, 0] == a[:, 2]
        if not np.all(a[agreed, 3:] == a[agreed, 0, None]):
            raise ValueError("Old outputs contradict pure selection")
        fixed = known_labels(a[:, 1:3])
    else:
        fixed = np.full(len(a), -1, int)
    split = len(data[names[0]])
    first, second = np.split(a[:, 3 if slot == "first" else 4], [split])
    d = Decision.allocation(first, second, fixed, direction=-1 if cut else 1)
    return d, keys, names


class Waiting(Exception):
    pass


def replay(file, folder, *, start=False, pure=False, cut=False, slot=None, seed=None, alpha=None):
    """Start a new plan or continue from the exact same bank and ordered batches."""
    plan = folder / "plan.json"
    identity = dict(
        bank=digest(file),
        numpy=np.__version__,
        runner=digest(Path(__file__)),
        library=digest(Path(__file__).with_name("certify.py")),
    )
    if start:
        alpha = 0.05 if alpha is None else alpha
        if not 0 < alpha < 1 or (seed is not None and seed < 0):
            raise ValueError("Specify 0 < risk < 1 and an independent nonnegative seed")
        slot = slot or "first"
        if slot not in ("first", "last"):
            raise ValueError("Invalid slot")
        d, keys, names = read_bank(file, slot, pure, cut)
        folder.mkdir(parents=True, exist_ok=False)
        cfg = dict(
            **identity,
            slot=slot,
            pure=pure,
            cut=cut,
            alpha=alpha,
            seed=secrets.randbits(128) if seed is None else seed,
        )
        create(plan, cfg)
    else:
        if slot is not None or cut or pure or seed is not None or alpha is not None:
            raise ValueError("Options are fixed in the initial plan")
        cfg = json.loads(plan.read_text())
        if any(cfg[k] != v for k, v in identity.items()):
            raise ValueError("The bank, implementation or NumPy version changed")
        d, keys, names = read_bank(file, cfg["slot"], cfg["pure"], cfg["cut"])
    # Store the next blank request only when all preceding files have been
    # checked. A receipt binds each completed batch to the previous prefix.
    hist = [digest(plan)]
    processed = 0

    def ask(ix):
        nonlocal processed
        number = len(hist)
        form = folder / f"calls_{number:04d}.csv"
        receipt = folder / f"check_{number:04d}.json"
        ordered = [keys[i] for i in ix]
        if not form.exists():
            if receipt.exists() or (folder / "result.json").exists():
                raise ValueError("Previously recorded calls are missing")
            with form.open("x", encoding="utf-8", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["service", "id", "new_grade"])
                for s, uid in ordered:
                    w.writerow([s, uid, ""])
        with form.open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            if next(reader, None) != ["service", "id", "new_grade"]:
                raise ValueError("Keep the three columns unchanged")
            rows = list(reader)
        if any(len(r) != 3 or r[2] not in ("", "0", "1") for r in rows):
            raise ValueError("Grades must be binary")
        if [(s, u) for s, u, _ in rows] != ordered:
            raise ValueError("Requested IDs or row order changed")
        manifest = dict(first=hist[0], previous=hist[-1], grades=digest(form), size=len(ix))
        if receipt.exists():
            if manifest != json.loads(receipt.read_text()):
                raise ValueError("A finished batch or plan changed")
        elif any(v == "" for _, _, v in rows):
            raise Waiting(str(form), len(ix))
        else:
            create(receipt, manifest)
        processed += len(ix)
        hist.append(digest(receipt))
        return np.array([int(v) for _, _, v in rows])

    try:
        out = audit(
            d, ask, method="screen" if cfg["pure"] else "direct", seed=cfg["seed"], alpha=cfg["alpha"]
        )
    except Waiting as w:
        return dict(
            state="pending",
            slot=cfg["slot"],
            requested=w.args[0],
            calls_in_batch=w.args[1],
            calls_checked=processed,
            total=len(keys),
            plan=hist[0],
        )
    if processed != out["calls"]:
        raise AssertionError("Incomplete ledger")
    answer = out["decision"]
    out.update(
        state="complete",
        direction="retain" if cfg["cut"] else "replace",
        slot=cfg["slot"],
        services=names,
        favored=None if answer == 0 else names[int(answer < 0)],
        prefix=hist[-1],
        plan=hist[0],
    )
    record = folder / "result.json"
    if record.exists():
        if out != json.loads(record.read_text()):
            raise ValueError("The recorded decision changed")
    else:
        create(record, out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--start", action="store_true")
    parser.add_argument("--pure", action="store_true", help="Reader must always select an input answer")
    parser.add_argument(
        "--cut", action="store_true", help="Decide which service keeps the original solver"
    )
    parser.add_argument("--slot", choices=["first", "last"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--alpha", type=float)
    args = parser.parse_args()
    print(json.dumps(replay(**vars(args)), indent=2))
