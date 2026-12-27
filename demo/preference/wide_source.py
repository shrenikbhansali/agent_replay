"""Checked public model headers, tokenizers and exact data files for the wide test.

Work with plain JSON, HTTP byte ranges and bounded ZIP metadata, never a model
object or downloaded Python. Verification of ranges does not imply that all
bytes in a checkpoint were downloaded. Full-file hashes come from the Hub.
"""

import argparse
import json
import os
import pickletools
import subprocess
import struct
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

from heads import digest, Directory, KEY

MANIFEST = "c773b07b55c035ec112a3b5dfd825585d46ce6df0300d6b3c6c48d5e582fe303"
PLAN = "5ebb7c1beb787b86c9eedf70b1f04c3a8234f5794fce5b550d21a07a4be06358"
SIZES = {"BF16": 2, "F16": 2, "F32": 4}
FAMILIES = {
    "olmo2": ("o21", "o27", "o213", "o232"),
    "olmo3": ("o3t", "o3tg", "o3ig"),
    "llama": ("ll8", "ll70", "ll405"),
}
FILES = tuple(k for x in FAMILIES.values() for k in x)
EXTRA = "o3i"
POLICIES = FILES + (EXTRA,)
TOKENS = {"olmo": 100256, "llama": 128000}
CANONICAL = {"olmo": "o27", "llama": "ll8"}
FOLDERS = {"o21": "olmo1", "o27": "olmo7", "o213": "olmo13"}


def space(tag):
    assert tag in POLICIES
    return "llama" if tag in FAMILIES["llama"] else "olmo"


@lru_cache(maxsize=1)
def manifest():
    p = Path(__file__).with_name("wide.json")
    if digest(p) != MANIFEST:
        raise ValueError("Unexpected release definition")
    m = json.loads(p.read_bytes())
    assert set(m) == set(POLICIES)
    for key, a in m.items():
        assert a["d"]["shape"] == a["s"]["shape"] and all(not a[t]["tied"] for t in "sd")
        assert a["s"]["shape"][0] >= TOKENS[space(key)]
        for r, x in a.items():
            assert x["repo"].startswith("allenai/") and x["repo"].count("/") == 1
            assert len(x["revision"]) == 40
            for k, v in x["artifacts"].items():
                assert "/" not in k if r != "data" else k.startswith("data/train-")
                assert ".." not in k and v["size"] > 0 and len(v["sha256"]) == 64
    assert m[EXTRA]["data"] == m["o3ig"]["data"]
    return m


def address(x, f, data=False):
    assert f in x["artifacts"]
    return (
        "https://huggingface.co/"
        + ("datasets/" if data else "")
        + x["repo"]
        + "/resolve/"
        + x["revision"]
        + "/"
        + f
    )


def curl(src):
    return [
        "curl",
        "-q",
        "--proto",
        "=https",
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--retry",
        "4",
        "--connect-timeout",
        "20",
        "--max-time",
        "300",
        src,
    ]


def write_record(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_file():
        if json.loads(p.read_bytes()) != obj:
            raise ValueError("Different earlier receipt " + str(p))
        return
    with tempfile.NamedTemporaryFile(dir=p.parent) as f:
        f.write(
            (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
        )
        f.flush()
        try:
            os.link(f.name, p)
        except FileExistsError:
            if json.loads(p.read_bytes()) != obj:
                raise


def complete_file(folder, x, file, fetch=False, data=False):
    d = x["artifacts"][file]
    p = folder / x["revision"] / file

    def verify(k):
        if k.stat().st_size != d["size"] or digest(k) != d["sha256"]:
            raise ValueError("Corrupt " + file)

    if not p.is_file():
        if not fetch:
            raise FileNotFoundError(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=p.parent) as f:
            subprocess.run(
                curl(address(x, file, data)) + ["--max-filesize", str(d["size"]), "--output", f.name],
                check=True,
            )
            verify(Path(f.name))
            try:
                os.link(f.name, p)
            except FileExistsError:
                verify(p)
    else:
        verify(p)
    return p


def local_shard(root, tag, role, x):
    if not root or tag not in FOLDERS:
        return None
    shard = x["shard"]
    f = root / (FOLDERS[tag] + role) / shard
    d = x["artifacts"][shard]
    if f.is_file() and f.stat().st_size == d["size"] and digest(f) == d["sha256"]:
        return f
    return None


class Range:
    def __init__(self, x, local=None):
        self.length = x["artifacts"][x["shard"]]["size"]
        self.url = address(x, x["shard"])
        self.local = local

    def __call__(self, i, j):
        if not (0 <= i < j <= self.length):
            raise ValueError((i, j, self.length))
        if self.local is not None:
            with self.local.open("rb") as f:
                f.seek(i)
                b = f.read(j - i)
        else:
            b = subprocess.check_output(
                curl(self.url) + ["--max-filesize", str(max(j - i, 65536)), "--range", f"{i}-{j-1}"]
            )
        if len(b) != j - i:
            raise ValueError("Bad range")
        return b


def parse_zip(x, read, head):
    """Parse only the metadata opcodes needed to find a contiguous PyTorch tensor."""
    n, d = x["shape"]
    length = read.length
    zdir = Directory(length, head, read(length - 65536, length))
    with ZipFile(zdir) as z:
        (pk,) = [t for t in z.infolist() if t.filename.endswith("/data.pkl")]
        if pk.file_size > 60000 or pk.compress_type != ZIP_STORED:
            raise ValueError("Nonstandard metadata")
        ops = [(op.name, v) for op, v, _ in pickletools.genops(z.read(pk))]
        if ops.count(("BINUNICODE", KEY)) != 1:
            raise ValueError("Expected one output matrix")
        i = ops.index(("BINUNICODE", KEY))
        entries = {}
        for k, (op, v) in enumerate(ops):
            if op in ("BINPUT", "LONG_BINPUT"):
                if v in entries:
                    raise ValueError("Repeated memo key")
                entries[v] = ops[k - 1]

        def resolve(t):
            if t[0] in ("BINGET", "LONG_BINGET"):
                return entries[t[1]]
            return t

        seq = [resolve(t) for t in ops[i : i + 32] if t[0] not in ("BINPUT", "LONG_BINPUT")]
        assert seq[:5] == [
            ("BINUNICODE", KEY),
            ("GLOBAL", "torch._utils _rebuild_tensor_v2"),
            ("MARK", None),
            ("MARK", None),
            ("BINUNICODE", "storage"),
        ]
        typ = seq[5]
        assert typ[0] == "GLOBAL"
        dtype = {
            "torch BFloat16Storage": "BF16",
            "torch HalfStorage": "F16",
            "torch FloatStorage": "F32",
        }[typ[1]]
        if seq[6][0] != "BINUNICODE" or not seq[6][1].isdecimal():
            raise ValueError("Storage key")
        if seq[8][1] != n * d:
            raise ValueError("Storage length")
        if [v for _, v in seq[9:18]] != [None, None, 0, n, d, None, d, 1, None] or seq[10][
            0
        ] != "BINPERSID":
            raise ValueError("Tensor shape, offset or stride")
        member = z.getinfo(pk.filename.rsplit("/", 1)[0] + "/data/" + seq[6][1])
        assert member.compress_type == ZIP_STORED and member.file_size == n * d * SIZES[dtype]
        offset = member.header_offset
        chunk = read(offset, offset + 256)
        a, b = struct.unpack_from("<HH", chunk, 26)
        assert chunk[:4] == b"PK\x03\x04" and chunk[30 : 30 + a].decode() == member.filename
        return dict(start=offset + 30 + a + b, crc=member.CRC, dtype=dtype)


def parse_header(x, read):
    h = read(0, 65536)
    if x["shard"].endswith(".bin"):
        z = parse_zip(x, read, h)
    elif x["shard"].endswith(".safetensors"):
        (size,) = struct.unpack_from("<Q", h)
        if size > 60000:
            raise ValueError("Unexpected safetensors header size")
        meta = json.loads(h[8 : 8 + size])[KEY]
        n, d = x["shape"]
        lo, hi = meta["data_offsets"]
        if meta["shape"] != [n, d] or hi - lo != n * d * SIZES[meta["dtype"]]:
            raise ValueError("Tensor shape/bytes")
        z = dict(start=8 + size + lo, crc=None, dtype=meta["dtype"])
    else:
        raise ValueError("Unknown format")
    z["shape"] = x["shape"]
    z["bytes"] = x["shape"][0] * x["shape"][1] * SIZES[z["dtype"]]
    if not (0 <= z["start"] < z["start"] + z["bytes"] <= read.length):
        raise ValueError("Bounds")
    z["head_sha256"] = sha256(h).hexdigest()
    return z


def validate_meta(cache, tag, role, fetch):
    x = manifest()[tag][role]
    folder = cache / "meta"
    cfg = json.loads(complete_file(folder, x, "config.json", fetch).read_bytes())
    assert [cfg["vocab_size"], cfg["hidden_size"]] == x["shape"] and cfg["tie_word_embeddings"] == False
    if "index" in x:
        idx = json.loads(complete_file(folder, x, x["index"], fetch).read_bytes())
        if idx["weight_map"][KEY] != x["shard"]:
            raise ValueError("Wrong index")
    return x


def view(cache, tag, role, fetch):
    x = validate_meta(cache, tag, role, fetch)
    p = cache / "headers" / (tag + "_" + role + ".json")
    if not p.exists():
        if not fetch:
            raise FileNotFoundError(p)
        z = parse_header(x, Range(x))
        write_record(p, z)
    return json.loads(p.read_bytes())


def inspect(cache, fetch=False, workers=3):
    def one(q):
        tag, r = q
        try:
            z = view(cache, tag, r, fetch)
            print(tag, r, z["dtype"], z["start"], z["bytes"], flush=True)
            return z
        except Exception as exc:
            print("failed", tag, r, repr(exc), flush=True)
            return None

    order = [(k, r) for k in POLICIES for r in "sd"]
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, order))
    if None in results:
        raise ValueError("Incomplete header verification")
    return {k: {r: t for (j, r), t in zip(order, results, strict=True) if j == k} for k in POLICIES}


HEADERS = "9116c79b0d729564c91435ca39ee84845572b299e272685ae1dd594e2c1b16c4"


def matrices(cache, tag, spool, local=None, fetch=False):
    """Read aligned rows from the last layer, checking all available integrity data."""
    import numpy as np

    if digest(cache / "headers.json") != HEADERS:
        raise ValueError("Unexpected header digest")
    valid = json.loads((cache / "headers.json").read_bytes())[tag]
    for role in "sd":
        x = validate_meta(cache, tag, role, fetch)
        info = valid[role]
        size = info["bytes"]
        path = spool / f"{tag}_{role}.matrix"
        receipt = path.with_suffix(".receipt.json")
        if receipt.is_file() and path.is_file():
            log = json.loads(receipt.read_bytes())
            if log["layout"] != info or digest(path) != log["sha256"]:
                raise ValueError("Cached matrix failed validation")
            continue
        local_file = local_shard(local, tag, role, x)
        if local_file is None and not fetch:
            raise FileNotFoundError(path)
        src = Range(x, local_file)
        if parse_header(x, src) != info:
            raise ValueError("Re-read header differs")
        spool.mkdir(parents=True, exist_ok=True)
        crc = 0
        part = 64 * 2**20
        h = sha256()
        with tempfile.NamedTemporaryFile(dir=spool) as tmp:
            for offset in range(0, size, part):
                b = src(info["start"] + offset, info["start"] + min(offset + part, size))
                crc = zlib.crc32(b, crc)
                h.update(b)
                tmp.write(b)
            if info["crc"] is not None and info["crc"] != crc:
                raise ValueError("CRC mismatch")
            tmp.flush()
            if tmp.tell() != size:
                raise ValueError("Matrix size mismatch")
            if path.exists():
                if digest(path) != h.hexdigest():
                    raise ValueError("Partial checkpoint")
            else:
                os.link(tmp.name, path)
            write_record(receipt, dict(layout=info, sha256=h.hexdigest()))
    out = []
    for r in "sd":
        info = valid[r]
        key = info["dtype"]
        mat = np.memmap(
            spool / f"{tag}_{r}.matrix",
            {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}[key],
            mode="r",
            shape=tuple(info["shape"]),
        )
        out.append((mat, key))
    return out


def cast(v, key):

    if key == "BF16":
        return (v.astype("<u4") << 16).view("<f4")
    return v.astype("<f4", copy=False)


def download(cache, tags):
    for key in tags:
        m = manifest()[key]["data"]
        for f in sorted(m["artifacts"]):
            print("Checking", key, f, flush=True)
            complete_file(cache / "parquet", m, f, True, True)
        print("Verified", key, m["rows"], flush=True)


def canonical(cache, group, fetch=False):
    tag = CANONICAL[group]
    return complete_file(cache / "meta", manifest()[tag]["d"], "tokenizer.json", fetch)


def tokenizer_check(cache, fetch=False):
    """Allow a different serialized merge notation. Reject different regular tokens."""

    def read(f, n):
        t = json.loads(f.read_bytes())
        b = t["model"]
        assert b["type"] == "BPE"
        ordinary = {j: k for k, j in b["vocab"].items() if j < n}
        assert sorted(ordinary) == list(range(n))
        for record in t["added_tokens"]:
            assert record["id"] >= n
        merge = [" ".join(u) if type(u) == list else u for u in b["merges"]]
        return {
            a: sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
            for a, v in dict(
                vocab=ordinary, merges=merge, normalizer=t["normalizer"], pre=t["pre_tokenizer"]
            ).items()
        }

    records = {}
    for family in TOKENS:
        expected = read(canonical(cache, family, fetch), TOKENS[family])
        files = {}
        for k in POLICIES:
            if space(k) != family:
                continue
            for t in "sd":
                x = manifest()[k][t]
                if "tokenizer.json" not in x["artifacts"]:
                    assert (k, t) == ("o232", "s")
                    continue
                m = x["artifacts"]["tokenizer.json"]["sha256"]
                if m not in files:
                    f = complete_file(cache / "meta", x, "tokenizer.json", fetch)
                    assert read(f, TOKENS[family]) == expected
                files.setdefault(m, []).append(k + "_" + t)
        records[family] = dict(files=files, features=expected, canonical=CANONICAL[family])
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--data", nargs="+", choices=FILES)
    p.add_argument("--tokens", action="store_true")
    a = p.parse_args()
    if a.data:
        if not a.fetch:
            p.error("Add --fetch for data preparation")
        download(a.cache, a.data)
        raise SystemExit
    if a.tokens:
        print(json.dumps(tokenizer_check(a.cache, a.fetch), sort_keys=True))
        raise SystemExit
    h = inspect(a.cache, a.fetch)
    write_record(a.cache / "headers.json", h)
