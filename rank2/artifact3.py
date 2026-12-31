"""Build the frozen anonymous v3 CPU audit ZIP. No study modules are imported.

From the project root use python3 -B -m rank2.artifact3 NEW_ARCHIVE.zip.
Only named, pinned manuscript inputs and the two local package templates
are read. The builder itself stays in the research checkout.
"""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PAPER = "paper/ranking-systems/"
MARKER = "# BEGIN OFFLINE AUDIT\n"
REMOVE = frozenset(("job", "source_job", "forecast_job", "assessment_job"))
# This allowlist fixes v3 independently of any later changes on the branch.
SOURCES = """\
d1076b7e3a1894bb9e27ef7b816780e8f1e89e02e324410d60bcbfe8d825dcbd  rank2/evidence/identity_aux.json
dc2fc88499e2a5737393cb1270389c2c9abf67cf191e94d401429242655f2444  rank2/evidence/expansion_assessment.json
ea4c56fd62f4d1154100433c25d2ed361bf52340170ab0cda4df86bf01bc7c0f  rank2/evidence/coalition_assessment.json
941f980b2357d619e004a3864b0de8582f03f5c8a2df3326acd992a63a888f5c  rank2/evidence/expansion_replay.json
16365b14f270f636db473f0196c0d151a231f8b4c14ae8ae2c4d56e2e6d524fa  rank2/evidence/expansion_check.json
1f040ab36d6f619b7a5925ad23fb40c898a128847b6ccb565d075109791acabb  rank2/evidence/balanced.json
f2c39687ae0aa065d1b8680ae25bb2111418804a3f41c54217d7263d8d30738e  rank2/evidence/parser_stress.json
342fdd9f8daf1efa8d30bbf0fa6acd5ab5442a04037236169a4dbea40660cf17  rank2/evidence/round_primary.json
7dbf83c88e962df4d98823d2066297d05c1306726d8f16ed6b71142033f15f53  rank2/evidence/round_risk_primary.json
146832b40236c78a678e538be61cb584d1a21e1ea2818740b4641e8ad4ae0bb4  rank2/evidence/screen_assessment.json
7e87016e77c6121cb65ba7059a7fcb3012ff199f320d2f12147c8dbe9e187620  rank2/evidence/check_screen.json
5b033725096c8d3c182734e3aeb5c029ee783f06b8df86a521e7fdbebbf72370  rank2/evidence/helm_assessment.json
ea0699ec336e5728c1bf960c258385c14ebc652c3b8e927d36323e54280b2866  rank2/evidence/helm_agree.json
4ec84a84de0abe558f699e25262de369e1dd3af318b56c9789b627cd1e8a7680  rank2/evidence/helm_enc_ms24.json
5ed2593294db96200f0ba6961217376cd539f9ffafb2d1276a241ef2cc215ffe  rank2/evidence/helm_enc_o332.json
56b577173d75514407da2b2ab9ee7ab95b2dddbd42026643928177404242ce8e  rank2/evidence/helm_enc_q314.json
143d8132a8bc502278b2fbc0551bb3dce90def8993450d2eb27b58f1d780ee1b  rank2/evidence/nq_sensitivity.json
af98026671afa022ab9018e92339016a2c9f9564f135228699a7915a28f94343  rank2/evidence/ground_assessment.json
13552206ad4094225e29196c513d3ecaa0c86fae40f7ba652b22ff5e6ef0b7f0  rank2/evidence/check_ground.json
2f26433a882fe39fb499d2af2183fbca77da9269032c3162979a16b081fe983e  prereg/rank2_identity_aux.json
64ce068d9edb2bee0ccd8256afb82d6919129b8da92f6376267c9a0e673e096a  prereg/rank2_expansion_forecast.json
5794682bea6e8c7e863e548537b78764157feb4a7db6233b8ff70bf3d8ea7d4c  prereg/rank2_coalition_forecast.json
258970983ec3ce755722c872e4d10ceaa18644a29a6eae92fc726ab0dcab8167  rank2/fig_expansion.py
ad2c62428b44d375c0cc82d8fd14a9a498ca728a20c2963fac1ddfa400caaa9f  rank2/fig_design.py
a9f634b5e436d4d7c2ddbc96d5bb7d995c43a52e38e6f9ef29eacd8a1b66d64b  rank2/fig_information.py
9a421de34ac6befd7dd6c3ea79236ecd6e7b7c2bf90d3445890e4c4c4f63be10  rank2/game_audit.py
fa4e12c9e859658a4566269bc24df610eeada68a23656c953607bbc4dd607d73  rank2/sharp_game.py
da82ef4099585168fadd36583fee2c13dcc730765966117a122adca1c6819fdc  rank2/size_game.py
dde810dadca8d4ecda10b6897a4f31af182b2f34b1308fcbf03814b61ec01b1c  rank2/expansion_check.py
521e025f4d66df3521bd1ec6de283b77626914780fe46afc0f9b964a321f29f1  rank2/expansion_prior.bib
de39eb5e5d5514143e69e627f3f60f993fd2e5bf1461c8d56f16bf53293ee6a4  rank2/route_prior.bib
5a5697f1cc9f7635929338f00d8baa800bececb93dbb4276c5ca479d5aed2cb0  rank2/rbench_methods.bib
52a74fc25f9d85f3b610bb007dc4ef852f967287e26b2a284cabf302396914fd  rank2/helm_prior.bib
bc65e5170aea5084d05cde3b89acfd6aed42a732975ab29a0d255593519a7e65  rank2/rounds_prior.bib
59d8c036543a09d6e46583f5740f9466f250ec233ac127cfdd00ccd017576675  rank2/paper_refs.bib
ee30d9fbdbedc3b637268317a0af1dc2b43c9884a24f2f38f8421d83d7291ad9  rank2/external_screen.bib
a75698b0e4a5fe12172c0d4725b957892d572fbc084a1b0e073ca267833a3f26  rank2/design_use.bib
7e8fe44df090c90f75250e65b74ea565c869767f379b086f1d443781318ab378  rank2/mt_prior.bib
3b6e2d52de9009cc8d71b2520bfd5f468caf58de1a8bcbd919b39bd54c7cbc60  rank2/entrant_screen.bib
b2ca2ffd6d174da2bae67112ab2e21933905d4709638f7c7f641d3df60065d59  paper/ranking-systems/main.tex
41051d9ec9db74ac3b9c980509877012bb3c8e7dac3e4d85adfbb140f689e3e2  paper/ranking-systems/decision.tex
6163e49413fe9157ece7b4a737601364b9cfd5445a4809f74ddbf0aaf45279c0  paper/ranking-systems/expansion.tex
ef5c7411e1c490f03e259fae3f0000b7ab87b60a9b9b577c0a2a879759fb8e8c  paper/ranking-systems/groups.tex
a68665df6ced5035eb430974dae18ea490377d116249590415957e48e5a6ac88  paper/ranking-systems/information.tex
c9bd6873fb2514bf071a7b1cc422358746330e85dd86d06fb91d303397221600  paper/ranking-systems/discussion.tex
eeae77a6c79dc11a57e0a4c67221f90325d56c16a094775fec7fe8edda665ac0  paper/ranking-systems/protocol.tex
2b5b38e4f4974052a7e91ec9476eba645f0f128a2bcf2c49cefe1b02c531c65d  paper/ranking-systems/proofs.tex
0e674ce802af2d5f948ef498b8d25c9dade8e3859213552039329e24281dc822  paper/ranking-systems/checks.tex
47f4cf27f175551dc80fd87cca649cd4cb5f24367467997441cc6730942f93dd  paper/ranking-systems/systems.bib
68fcfded763fc414fb255cc2d935ad76da4a788f858bd6599854a8a2166b33de  paper/ranking-systems/make.sh
63788514c0449563aca07588d1eaa88c4ec7895c308eae806d892f69629b47a7  paper/ranking-systems/display.py
59a8b6956d11189f6e667f8a34d74a8f7d0a8a5176d37ada9b2348c861816563  paper/ranking-systems/audit.py
94f662185edde4735c0eb8e24cbce8647816dcfb281cd1148c424542b4a5295a  paper/ranking-systems/paper.pdf
"""
# Reference hashes for fresh outputs. A user's renderer may differ.
RENDERED = """\
d84e06fe3df0e00834f9d4022a677fafc88c9dfe50ab3bb476fead1cefe9946b  rank2/figures/expansion.pdf
19361fd8b0b6e4536d02a8f1542d969a24c12a221ace2b1eb3e89867e0628c31  rank2/figures/information.pdf
22b99d02922f1c20456fe4b314a1fdbea612f78920077245a8472c4f29f32ea2  rank2/figures/groups.pdf
5441017f2cec4e1895fe3a8c67193f45f5fb96f909fef2ef08ab2e522134aa87  paper/ranking-systems/build/expand.tex
c609da10727d31d8169718b32a86dc3b1fd4f958dadd44f29a8aaf94d8adc69d  paper/ranking-systems/build/screen.tex
b089b908af6cae34fbb54be94c418b15f3ed438f88fb96bc1e919aad76e4fb2b  paper/ranking-systems/build/sizes.tex
95d0486429c5ec33bc493b43f89d0e2f886f554df39070e02d5a435f43aaa348  paper/ranking-systems/build/grades.tex
eb3d992fa39365029b011727f7207f2db927219aad46dad791d497098ddf9fb5  paper/ranking-systems/build/direct.tex
"""


def pins(lines):
    result = {}
    for line in lines.splitlines():
        digest, name = line.split("  ")
        safe(name)
        if not re.fullmatch("[a-f0-9]{64}", digest) or name in result:
            raise ValueError("bad or duplicate input pin")
        result[name] = digest
    return result


def safe(name):
    path = PurePosixPath(name)
    if (not re.fullmatch(r"[A-Za-z0-9_.\-/]+", name) or path.is_absolute()
            or any(part.startswith(".") for part in name.split("/"))
            or str(path) != name):
        raise ValueError("invalid package path")


def read(name):
    safe(name)
    f = ROOT
    for part in name.split("/"):
        f = f / part
        if f.is_symlink():
            raise ValueError(f"refuse linked source {name}")
    if not f.is_file():
        raise FileNotFoundError(name)
    return f.read_bytes()


def digest(b):
    return sha256(b).hexdigest()


def encode(x):
    return (json.dumps(x, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode()


def check_text(name, data):
    t = data.decode("utf-8").lower()
    excluded = ("/storage/ice", "/home/", "/users/", "/scratch/", "/mnt/",
                "sbhansali", "shrenik", "research-acl-", "hice1", "agent_replay",
                ".bench/", ".git/", "slurm_job", "localhost", "file://",
                "begin private key", "bearer ", "hf_token=", "\x00")
    if any(s in t for s in excluded) or re.search(r"[\w.+\-]+@[\w.\-]+\.[a-z]+", t):
        raise ValueError(f"inspect possible private material in {name}")


def pdf_check(data):
    def run(cmd):
        return subprocess.run(cmd, input=data, stdout=subprocess.PIPE,
                              check=True, env={**os.environ, "LC_ALL": "C"}).stdout

    # pdfdetach needs the file path. Other probes use the pinned bytes on stdin.
    info = run(["pdfinfo", "-"])
    check_text("PDF metadata", info)
    if (re.search(rb"(?mi)^(?:Author|Subject|Keywords|Title):[ \t]*\S", info)
            or not re.search(rb"(?mi)^JavaScript:\s+no\b", info)
            or not re.search(rb"(?mi)^Encrypted:\s+no\b", info)
            or not re.search(rb"(?mi)^Pages:\s+15\b", info)
            or run(["pdfinfo", "-meta", "-"]).strip()
            or not run(["pdfdetach", "-list", str(ROOT/PAPER/"paper.pdf")]).startswith(b"0 embedded files")):
        raise ValueError("unexpected PDF metadata or embedded material")
    text = run(["pdftotext", "-raw", "-enc", "UTF-8", "-", "-"])
    check_text("PDF body", text)
    if b"Anonymous ACL submission" not in text or b"??" in text:
        raise ValueError("unexpected PDF text")


def sanitize(reports):
    """Remove scheduling fields recursively, updating links in dependency order.

    The original inputs remain immutable. Include the original and replacement
    hashes, and a dependency list, so one can distinguish both checksum domains.
    """
    names = {digest(b): key for key, b in reports.items()}
    if len(names) != len(reports):
        raise ValueError("non-unique report hash")
    active, outputs, changes = set(), {}, {}
    removed_ids = set()

    def visit(name):
        if name in outputs:
            return digest(outputs[name])
        if name in active:
            raise ValueError("digest cycle")
        active.add(name)
        links, fields = set(), []

        def convert(x):
            if isinstance(x, list):
                return [convert(v) for v in x]
            if isinstance(x, dict):
                result = {}
                for k, v in x.items():
                    if k in REMOVE:
                        if not isinstance(v, str) or not v.isdigit():
                            raise ValueError(f"unexpected scheduler field in {name}")
                        removed_ids.add(v)
                        fields.append(k)
                    else:
                        result[k] = convert(v)
                return result
            if isinstance(x, str) and x in names:
                links.add(names[x])
                return visit(names[x])
            return x

        data = encode(convert(json.loads(reports[name])))
        outputs[name] = data
        changes[name] = dict(removed_fields=sorted(fields), digest_links=sorted(links),
                             released_sha256=digest(data))
        active.remove(name)
        return digest(data)

    for key in sorted(reports):
        visit(key)
    for key, data in outputs.items():
        if any(('"' + x + '"').encode() in data for x in removed_ids):
            raise ValueError(f"scheduler identifier retained in {key}")
        if any(x.encode() in data for x in names):
            raise ValueError(f"unmapped package link in {key}")
    return outputs, changes


def content():
    source = pins(SOURCES)
    files = {}
    for name, expected in source.items():
        data = read(name)
        if digest(data) != expected:
            raise ValueError(f"v3 input changed: {name}")
        files[name] = data
    pdf_check(files[PAPER + "paper.pdf"])
    reports, edits = sanitize({k: v for k, v in files.items() if k.endswith(".json")})
    files.update(reports)

    # Only remove the research checkout's tool discovery. This copy uses the
    # caller's TeX programs and a caller-supplied local copy of the ACL styles.
    driver = PAPER + "make.sh"
    text = files[driver].decode()
    i, j = text.index("dep="), text.index("export OPENBLAS_")
    files[driver] = (text[:i] + 'styles="$ACL_DIR"\n' + text[j:]).encode()
    files["PROVENANCE.json"] = encode(dict(
        source_sha256=source, report_edits=edits, reference_sha256=pins(RENDERED),
        adapted_driver=driver, release="v3"))
    files["README.md"] = read("rank2/artifact3.md")
    shell = read("rank2/test_artifact3.sh").decode()
    if shell.count(MARKER) != 1:
        raise ValueError("missing release entry point")
    files["check.sh"] = ("#!/usr/bin/env bash\n" + shell.split(MARKER)[1]).encode()
    files["rank2/__init__.py"] = b""
    for name, data in files.items():
        safe(name)
        if name != PAPER + "paper.pdf":
            check_text(name, data)
    files["SHA256SUMS"] = "".join(f"{digest(b)}  {n}\n" for n, b in sorted(files.items())).encode()
    return files


def build(dest):
    """Create a new archive without temp paths or ambient files."""
    files = content()
    buffer = BytesIO()
    with ZipFile(buffer, "w") as z:
        for name, data in sorted(files.items()):
            info = ZipInfo(name, date_time=(2026, 12, 31, 0, 0, 0))
            info.create_system = 3
            mode = 0o755 if name.endswith(".sh") else 0o644
            info.external_attr = (0o100000 | mode) << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    payload = buffer.getvalue()
    with ZipFile(BytesIO(payload)) as z:
        if z.namelist() != sorted(files) or any(z.read(k) != b for k, b in files.items()):
            raise ValueError("ZIP round trip failed")
    with Path(dest).open("xb") as out:
        out.write(payload)
    print("v3", len(files), "entries", len(payload), "bytes", digest(payload))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 -B -m rank2.artifact3 NEW_ARCHIVE.zip")
    build(sys.argv[1])
