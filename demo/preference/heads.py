"""Retrieve only the published output projections with static shard parsing."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from pickletools import genops
import struct
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_STORED
import zlib

PINS = Path(__file__).with_name("tulu.json")
ROOT = "ea0e95ed64f0d6ea802a97591eee26f757c09af036b847682affec618118de46"
N, D = 32000, 5120
SIZE = N * D * 2
KEY = "lm_head.weight"


def models():
    data = PINS.read_bytes()
    if sha256(data).hexdigest() != ROOT:
        raise ValueError("Use the pinned model manifest")
    return json.loads(data)


def digest(f):
    h = sha256()
    with f.open("rb") as stream:
        for b in iter(lambda: stream.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def url(m, filename):
    if not m["repo"].startswith("allenai/") or "/" in filename:
        raise ValueError("URL outside manifest")
    return f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{filename}"


def segment(src, pos, end, include=True):
    if not src.startswith("https://huggingface.co/") or end <= pos or pos < 0:
        raise ValueError("Invalid request")
    args = [
        "curl",
        "-q",
        "-fsSL",
        "--proto",
        "=https",
        "--max-time",
        "180",
        "--retry",
        "3",
        "--max-filesize",
        str(max(65536, end - pos)),
    ]
    if include:
        args.extend(("--range", f"{pos}-{end-1}"))
    buf = subprocess.check_output([*args, src])
    if len(buf) != end - pos:
        raise ValueError(f"Expected {end-pos} bytes but received {len(buf)}")
    return buf


def small(cache, name, filename, fetch):
    m = models()[name]
    entry = m["files"][filename]
    if entry["bytes"] > 10**7:
        raise ValueError(filename)
    path = cache / "models" / name / filename
    if not path.is_file():
        if not fetch:
            raise FileNotFoundError(path)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        b = segment(url(m, filename), 0, entry["bytes"], False)
        if sha256(b).hexdigest() != entry["sha256"]:
            raise ValueError(name + " " + filename)
        with path.open("xb") as dst:
            dst.write(b)
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Incorrect {path}")
    return path


def inspect_metadata(cache, name, fetch):
    m = models()[name]
    shard = m["head"]
    tok = small(cache, name, "tokenizer.model", fetch)
    if digest(tok) != models()["base"]["files"]["tokenizer.model"]["sha256"]:
        raise ValueError("Incompatible tokenizer")
    cfg = json.loads(small(cache, name, "config.json", fetch).read_bytes())
    if (cfg["hidden_size"], cfg["vocab_size"], cfg["tie_word_embeddings"]) != (D, N, False):
        raise ValueError("Incompatible config")
    idx = next(k for k in m["files"] if k.endswith(".index.json"))
    if json.loads(small(cache, name, idx, fetch).read_bytes())["weight_map"][KEY] != shard:
        raise ValueError("Different tensor index")
    return url(m, shard), m["files"][shard]["bytes"]


class Directory(io.RawIOBase):
    """Only the first and last 64 KiB of the checkpoint archive are available."""

    def __init__(self, length, head, tail):
        self.length = length
        self.head = head
        self.tail = tail
        self.pos = 0

    def seekable(self):
        return True

    def seek(self, n, whence=0):
        x = n + (0, self.pos, self.length)[whence]
        if x < 0:
            raise ValueError(x)
        self.pos = x
        return x

    def tell(self):
        return self.pos

    def read(self, n=-1):
        i = self.pos
        end = self.length if n < 0 else min(i + n, self.length)
        if end <= i:
            return b""
        self.pos = end
        if end <= len(self.head):
            return self.head[i:end]
        offset = self.length - len(self.tail)
        if i >= offset:
            return self.tail[i - offset : end - offset]
        raise ValueError("Directory outside expected ranges")


def archive_pointer(length, head, tail, read_part):
    # Do not deserialize tensors. Parse this particular pickle protocol as
    # a bounded sequence of metadata tokens; reject all unfamiliar layouts.
    with ZipFile(Directory(length, head, tail)) as z:
        pk = next(t for t in z.infolist() if t.filename.endswith("/data.pkl"))
        if pk.file_size > 60000 or pk.compress_type != ZIP_STORED:
            raise ValueError("Unexpected index layout")
        ops = [(op.name, v) for op, v, _ in genops(z.read(pk))]
        i = ops.index(("BINUNICODE", KEY))

        def check(cond):
            if not cond:
                raise ValueError("Unexpected tensor layout")

        check(ops.count(("BINUNICODE", KEY)) == 1)
        lookup = {param: ops[k - 1] for k, (kind, param) in enumerate(ops) if kind == "BINPUT"}
        check(lookup[ops[i + 2][1]] == ("GLOBAL", "torch._utils _rebuild_tensor_v2"))
        check(lookup[ops[i + 6][1]] == ("GLOBAL", "torch BFloat16Storage"))
        check(ops[i + 7][0] == "BINUNICODE" and ops[i + 7][1].isdecimal())
        check(ops[i + 10] == ("BININT", N * D))
        check([a for _, a in ops[i + 13 : i + 22]] == [None, 0, N, D, None, ops[i + 18][1], D, 1, None])
        member = z.getinfo(pk.filename.rsplit("/", 1)[0] + "/data/" + ops[i + 7][1])
        check(member.compress_type == ZIP_STORED and member.file_size == SIZE)
        offset = member.header_offset
        chunk = read_part(offset, offset + 256)
        n, m = struct.unpack_from("<HH", chunk, 26)
        check(chunk[:4] == b"PK\x03\x04" and chunk[30 : 30 + n].decode() == member.filename)
        return offset + 30 + n + m, member.CRC


def pointer(src, n):
    def readpart(x, y):
        return segment(src, x, y)

    a = readpart(0, 65536)
    if src.endswith(".safetensors"):
        (size,) = struct.unpack_from("<Q", a)
        r = json.loads(a[8 : 8 + size])[KEY]
        i, j = r["data_offsets"]
        if size > 60000 or r["dtype"] != "BF16" or r["shape"] != [N, D] or j - i != SIZE:
            raise ValueError("Unsupported tensor")
        return 8 + size + i, None
    if not src.endswith(".bin"):
        raise ValueError(src)
    return archive_pointer(n, a, readpart(n - 65536, n), readpart)


def location(cache, name):
    p = cache / "heads" / (name + ".bf16")
    return p, p.with_suffix(".json")


def weights(cache, name, fetch):
    src, n = inspect_metadata(cache, name, fetch)
    p, card = location(cache, name)
    if not (p.is_file() and card.is_file()):
        if not fetch:
            raise FileNotFoundError(p)
        start, crc = pointer(src, n)
        if start < 0 or start + SIZE > n:
            raise ValueError("Outside file")
        p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=p.parent) as tmp:
            running = 0
            block = 32 * 2**20
            for i in range(start, start + SIZE, block):
                part = segment(src, i, min(i + block, start + SIZE))
                running = zlib.crc32(part, running)
                tmp.write(part)
            tmp.flush()
            if crc is not None and running != crc:
                raise ValueError("ZIP CRC mismatch")
            meta = dict(
                root=ROOT,
                key=KEY,
                start=start,
                bytes=SIZE,
                crc=crc,
                model=name,
                sha256=digest(Path(tmp.name)),
            )
            if p.exists():
                if digest(p) != meta["sha256"]:
                    raise ValueError(p)
            else:
                p.hardlink_to(tmp.name)
            card.write_text(json.dumps(meta, sort_keys=True) + "\n")
    m = json.loads(card.read_bytes())
    if m["root"] != ROOT or m["model"] != name or p.stat().st_size != SIZE or digest(p) != m["sha256"]:
        raise ValueError(f"Incorrect content {p.name}")
    return m


def run():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("cache", type=Path)
    a.add_argument("names", nargs="*")
    a.add_argument("--fetch", action="store_true", help="Explicit permission to fetch missing files")
    a.add_argument("--check", type=Path, help="Compare against these pinned byte slices")
    opts = a.parse_args()
    for name in opts.names or ["base", *[k for k in models() if k != "base"]]:
        info = weights(opts.cache, name, opts.fetch)
        if opts.check and json.loads(opts.check.read_bytes())["heads"][name] != info:
            raise ValueError("Weights differ for " + name)
        print(name, info["sha256"], info["start"], flush=True)


if __name__ == "__main__":
    run()
