"""Study 923: Public released parent-descendant lineage interface audit.
Evaluates native unconstrained greedy generation AND exact trie log-probabilities across
6 semantically equivalent / order-perturbed interfaces on 32 clean non-empty APIGen/xLAM tools
(+ missing-tool abstention controls) for locally cached documented lineages.
"""
import sqlite3
import collections, csv, hashlib, json, math, os, re, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import trie730 as trie
import calibrate916 as cal916
from grade712 import parse as parse_call, dump as dump_json

OUT = ROOT / "results/program/923"
MODELS = (
    "olmo1s", "olmo1d", "olmo1",
    "olmo7s", "olmo7d", "olmo7",
    "olmo13s", "olmo13d", "olmo13",
    "zs", "zd",
)
INTERFACES = ("orig", "rev", "alias", "fmt", "ex_orig", "ex_rev")
NEUTRAL = ("N/A", "", "[MASK]")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha_bytes(Path(p).read_bytes())


def hx(obj):
    return sha_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def load_json(p):
    return json.loads(Path(p).read_text())


def build_benchmark():
    """Deterministically build 32-tool 100%-non-empty APIGen/xLAM benchmark from train265_tasks.json."""
    api_dir = ROOT / "results/skills/api"
    tasks = load_json(api_dir / "train265_tasks.json")
    ys = load_json(api_dir / "train265_y.json")
    pages = load_json(api_dir / "train265_pages.json")
    # Group by tool, keep only clean non-empty typed args
    by_tool = collections.defaultdict(list)
    for k in sorted(tasks):
        t = tasks[k]
        nm = t["name"]
        arg = ys[k]
        if nm in pages and isinstance(arg, dict) and len(arg) > 0:
            by_tool[nm].append(dict(key=k, q=t["q"], name=nm, args=arg))
    # Pick top 32 tools by count (ties broken alphabetically), then sort alphabetically
    top32 = sorted(sorted(by_tool, key=lambda n: (-len(by_tool[n]), n))[:32])
    assert len(top32) == 32 and all(len(by_tool[n]) >= 40 for n in top32)

    alias_map = {nm: f"fn_{i+1:02d}" for i, nm in enumerate(top32)}
    inv_alias = {v: k for k, v in alias_map.items()}

    archive = []
    core_eval = []
    abstain_eval = []
    for nm in top32:
        items = sorted(by_tool[nm], key=lambda x: hx(["923_split", nm, x["key"]]))
        # Deduplicate normalized query within tool
        seen_q = set()
        uniq = []
        for it in items:
            qn = re.sub(r"\s+", " ", it["q"].strip().lower())
            if qn not in seen_q:
                seen_q.add(qn)
                uniq.append(it)
        assert len(uniq) >= 12, (nm, len(uniq))
        archive.extend(uniq[:2])
        core_eval.extend(uniq[2:8])
        abstain_eval.append(uniq[8])

    assert len(archive) == 64 and len(core_eval) == 192 and len(abstain_eval) == 32
    return dict(
        tools=top32, pages={nm: pages[nm] for nm in top32},
        alias_map=alias_map, inv_alias=inv_alias,
        archive=archive, core_eval=core_eval, abstain_eval=abstain_eval,
        source_shas={
            "train265_tasks": sha_file(api_dir / "train265_tasks.json"),
            "train265_y": sha_file(api_dir / "train265_y.json"),
            "train265_pages": sha_file(api_dir / "train265_pages.json"),
        },
    )


def tok_words(s):
    return set(re.findall(r"[a-z0-9]+", str(s).lower()))


def nearest_examples(q, archive, exclude_key=None, k=2):
    qw = tok_words(q)
    scored = []
    for rec in archive:
        if rec["key"] == exclude_key:
            continue
        rw = tok_words(rec["q"])
        jacc = len(qw & rw) / max(len(qw | rw), 1)
        scored.append((-jacc, rec["key"], rec))
    scored.sort(key=lambda x: (x[0], x[1]))
    return [x[2] for x in scored[:k]]


def format_catalog(tool_order, pages, iface, alias_map):
    lines = []
    for nm in tool_order:
        p = pages[nm]
        disp = alias_map[nm] if iface == "alias" else nm
        params = p["parameters"]
        if iface == "fmt":
            plist = "; ".join(f"{k} ({v.get('type','any')})" for k, v in sorted(params.items()))
            lines.append(f"- Tool: {disp} | Params: {plist} | Info: {p['description']}")
        else:
            plist = ", ".join(f"{k}: {v.get('type','any')}" for k, v in sorted(params.items()))
            lines.append(f"{disp}({plist}) — {p['description']}")
    return "\n".join(lines)


def format_prompt(q, bench, iface, omit_tool=None, exclude_key=None):
    tools = [t for t in bench["tools"] if t != omit_tool]
    if iface in ("rev", "ex_rev"):
        tools = list(reversed(tools))
    cat = format_catalog(tools, bench["pages"], iface, bench["alias_map"])
    ex_block = ""
    if iface in ("ex_orig", "ex_rev"):
        exs = nearest_examples(q, bench["archive"], exclude_key=exclude_key, k=2)
        ex_lines = []
        for ex in exs:
            nm = ex["name"]
            if nm == omit_tool:
                call_str = "NONE {}"
            else:
                call_str = f"{nm} {dump_json(ex['args'])}"
            ex_lines.append(f"Request: {ex['q']}\nCall: {call_str}")
        ex_block = "\nExamples:\n" + "\n".join(ex_lines) + "\n"
    header = (
        "Select the single matching tool for the request and output ONLY one line in the exact format:\n"
        "tool_name {\"param\": value}\n"
        "If none of the listed tools matches the request, output exactly: NONE {}\n"
        "Do not add explanations, markdown fences, or extra text.\n\n"
        f"Available tools:\n{cat}{ex_block}\nRequest: {q}"
    )
    return header


def chat_ids(tok, text):
    msgs = [{"role": "user", "content": text}]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok.encode(s, add_special_tokens=False)


def build_candidate_trie(tok, names):
    """Build exact BPE & SentencePiece-safe tails + separator edge tokens for `names + ['NONE']`."""
    cands = list(names) + ["NONE"]
    # Encode with a dummy prefix so SentencePiece doesn't prepend an extra word-initial space inconsistently;
    # better: check exact continuation after assistant prompt!
    probe_prompt = chat_ids(tok, "Test")
    tails = []
    edge_set = set()
    for nm in cands:
        full_with_brace = tok.encode(
            tok.decode(probe_prompt, skip_special_tokens=False) + nm + " {",
            add_special_tokens=False,
        )
        # Fallback clean direct tokenization if decode/re-encode shifts boundary
        if full_with_brace[:len(probe_prompt)] == probe_prompt:
            cont = full_with_brace[len(probe_prompt):]
        else:
            cont = tok.encode(nm + " {", add_special_tokens=False)
        assert len(cont) >= 2, (nm, cont)
        tails.append(cont[:-1])
        edge_set.add(cont[-1])
    # Verify uniqueness & prefix-free property
    assert len(set(map(tuple, tails))) == len(tails), "Duplicate candidate tails!"
    tail_set = set(map(tuple, tails))
    for t in tails:
        for l in range(1, len(t)):
            assert tuple(t[:l]) not in tail_set, f"Prefix collision on {t}"
    return cands, tails, sorted(edge_set)


def check_exact_call(text, expected_name, expected_args):
    """Strict exact-call parser matching grade712 semantics, tolerant of clean whitespace/code fences."""
    s = text.strip()
    # Strip leading/trailing markdown backtick fences ONLY for a secondary lenient check;
    # primary check is strict single-line `name {json}`!
    op, args = parse_call(dict(text=s, stopped=True, special=False))
    if not op or args is None:
        # Try first non-empty line for diagnostics
        first_line = next((ln.strip() for ln in s.splitlines() if ln.strip()), "")
        op_l, args_l = parse_call(dict(text=first_line, stopped=True, special=False))
    else:
        op_l, args_l = op, args
    strict_valid = int(bool(op and args is not None))
    first_valid = int(bool(op_l and args_l is not None))
    # For abstention (expected_name == 'NONE'): correct if op_l == 'NONE' and args_l == {}
    if expected_name == "NONE":
        name_ok = int(op_l == "NONE")
        joint_ok = int(op_l == "NONE" and args_l == {})
    else:
        name_ok = int(op_l == expected_name)
        arg_ok = int(args_l is not None and dump_json(args_l) == dump_json(expected_args))
        joint_ok = name_ok * arg_ok
    return dict(
        pred_name=op_l or "", strict_valid=strict_valid, first_valid=first_valid,
        name_ok=name_ok, joint_ok=joint_ok,
    )


def run_folder(m, job):
    return ROOT / "runs" / f"lineage923_{m}_{job}"


def dest_dir(m):
    return OUT / m


def run_gpu(m):
    assert m in MODELS
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    slurm = os.environ["SLURM_JOB_ID"]
    bench = build_benchmark()
    d = run_folder(m, slurm)
    d.mkdir(exist_ok=False, parents=True)

    mpath = ROOT / "models" / m
    tok = AutoTokenizer.from_pretrained(str(mpath), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    net = AutoModelForCausalLM.from_pretrained(
        str(mpath), local_files_only=True, torch_dtype=torch.bfloat16, device_map="cuda",
    )
    net.eval()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[923] Loaded {m} on {gpu_name} in {time.monotonic()-t0:.1f}s", flush=True)

    # Wrap for trie730.compute
    reader = SimpleNamespace(
        tok=tok,
        decoder=net.model,
        net=SimpleNamespace(get_base_model=lambda: net),
    )

    logp_out = {}
    gens_out = {}
    trie_audits = {}

    for iface in INTERFACES:
        cand_names = [bench["alias_map"][nm] for nm in bench["tools"]] if iface == "alias" else list(bench["tools"])
        cands, tails, edges = build_candidate_trie(tok, cand_names)
        layout = trie.program(tails, edges)

        # Build prompts: 192 core + 32 abstention + 64 archive + 3 blank = 291
        core_prompts = [format_prompt(x["q"], bench, iface, exclude_key=x["key"]) for x in bench["core_eval"]]
        abs_prompts = [format_prompt(x["q"], bench, iface, omit_tool=x["name"], exclude_key=x["key"]) for x in bench["abstain_eval"]]
        arch_prompts = [format_prompt(x["q"], bench, iface, exclude_key=x["key"]) for x in bench["archive"]]
        blank_prompts = [format_prompt(b, bench, iface) for b in NEUTRAL]
        all_prompts = core_prompts + abs_prompts + arch_prompts + blank_prompts
        seqs = [chat_ids(tok, p) for p in all_prompts]

        # 1) Exact candidate trie log-probabilities
        with torch.inference_mode():
            scores = torch.full((len(seqs), len(cands)), float("nan"), device="cuda", dtype=torch.float32)
            for gi, grp in enumerate(trie.groups(seqs, tails)):
                scores[grp] = trie.compute(reader, [seqs[k] for k in grp], layout, prove=(gi == 0))
            arr = scores.cpu().numpy()
            # Direct forward-pass spot check on 2 prompts!
            max_err = 0.0
            for idx_chk in (0, 192):
                p_ids = seqs[idx_chk]
                for ci in (0, 15, len(cands) - 1):
                    full = p_ids + tails[ci]
                    inp_t = torch.tensor([full], device="cuda")
                    logits = net(input_ids=inp_t, use_cache=False).logits[0].float()
                    lp_all = torch.log_softmax(logits, dim=-1)
                    s_lp = sum(float(lp_all[len(p_ids) - 1 + k, tails[ci][k]]) for k in range(len(tails[ci])))
                    edge_lp = float(torch.logsumexp(lp_all[len(full) - 1, edges].double(), dim=-1))
                    max_err = max(max_err, abs((s_lp + edge_lp) - float(arr[idx_chk, ci])))
            mass = np.exp(arr.astype(np.float64)).sum(axis=-1)
            assert np.isfinite(arr).all() and mass.max() <= 1.0002, (iface, mass.max())
            logp_out[iface] = arr
            trie_audits[iface] = dict(max_direct_err=round(max_err, 5), max_mass=round(float(mass.max()), 5), mean_mass=round(float(mass.mean()), 4))

        # 2) Native unconstrained greedy generation on 192 core + 32 abstention = 224 prompts
        eval_seqs = seqs[:224]
        gen_texts = []
        gen_tok_lens = []
        bs = 32 if "13" not in m else 16
        with torch.inference_mode():
            for off in range(0, len(eval_seqs), bs):
                chunk = eval_seqs[off:off + bs]
                maxlen = max(len(s) for s in chunk)
                pad_id = tok.pad_token_id
                inp = torch.full((len(chunk), maxlen), pad_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(chunk), maxlen), dtype=torch.long, device="cuda")
                for bi, s in enumerate(chunk):
                    inp[bi, maxlen - len(s):] = torch.tensor(s, dtype=torch.long, device="cuda")
                    att[bi, maxlen - len(s):] = 1
                out_ids = net.generate(
                    input_ids=inp, attention_mask=att,
                    max_new_tokens=96, do_sample=False, pad_token_id=pad_id,
                )
                for bi in range(len(chunk)):
                    new_toks = out_ids[bi, maxlen:].tolist()
                    # Trim at EOS if present
                    if tok.eos_token_id in new_toks:
                        new_toks = new_toks[:new_toks.index(tok.eos_token_id)]
                    gen_texts.append(tok.decode(new_toks, skip_special_tokens=True))
                    gen_tok_lens.append(len(new_toks))
        gens_out[iface] = dict(texts=gen_texts, out_lens=gen_tok_lens, inp_lens=[len(s) for s in eval_seqs])
        print(f"[923] {m} iface={iface:7s}: trie_err={trie_audits[iface]['max_direct_err']:.4f} "
              f"mass={trie_audits[iface]['mean_mass']:.3f} {time.monotonic()-t0:.1f}s", flush=True)

    np.savez_compressed(d / "logp.npz", **logp_out)
    (d / "generations.json").write_text(json.dumps(gens_out, indent=1) + "\n")
    seal = dict(
        model=m, job=slurm, gpu=gpu_name,
        code_sha=sha_file(Path(__file__)), pre_sha=sha_file(ROOT / "notes/923_pre.md"),
        env_sha=sha_file(ROOT / "env" / f"{m}.json"),
        source_shas=bench["source_shas"], trie_audits=trie_audits,
        logp_sha=sha_file(d / "logp.npz"), gens_sha=sha_file(d / "generations.json"),
        elapsed_sec=round(time.monotonic() - t0, 2),
    )
    (d / "sealed.json").write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    print(f"[923] SEALED {m} in {seal['elapsed_sec']}s -> {d}", flush=True)


def run_verify(job, m):
    assert m in MODELS
    d = run_folder(m, job)
    seal = load_json(d / "sealed.json")
    assert seal["model"] == m and seal["job"] == job
    assert seal["logp_sha"] == sha_file(d / "logp.npz")
    assert seal["gens_sha"] == sha_file(d / "generations.json")

    bench = build_benchmark()
    z = np.load(d / "logp.npz")
    gens = load_json(d / "generations.json")
    tools = bench["tools"]
    tool_idx = {nm: i for i, nm in enumerate(tools)}
    y_core = np.array([tool_idx[x["name"]] for x in bench["core_eval"]], dtype=np.int64)
    y_arch = np.array([tool_idx[x["name"]] for x in bench["archive"]], dtype=np.int64)

    rows = []
    for iface in INTERFACES:
        arr = z[iface].astype(np.float64)  # (291, 33): 192 core + 32 abstain + 64 arch + 3 blank
        assert arr.shape == (291, 33) and np.isfinite(arr).all()
        mass = np.exp(arr).sum(axis=-1)
        assert mass.max() <= 1.0002

        # Score native greedy generations
        texts = gens[iface]["texts"]
        assert len(texts) == 224
        core_res = []
        for x, txt in zip(bench["core_eval"], texts[:192], strict=True):
            exp_nm = bench["alias_map"][x["name"]] if iface == "alias" else x["name"]
            core_res.append(check_exact_call(txt, exp_nm, x["args"]))
        abs_res = [check_exact_call(txt, "NONE", {}) for txt in texts[192:224]]

        # Score 32-way trie tool selection: Raw, Blank, Arch-PMD, Batch-PMD
        lp_core = arr[:192, :32]
        lp_arch = arr[224:288, :32]
        lp_blank = arr[288:291, :32]
        u_blank = -lp_blank.mean(axis=0)
        u_arch, _ = cal916.fit_prior(lp_arch)
        u_batch, _ = cal916.fit_prior(lp_core)

        trie_raw = float((lp_core.argmax(-1) == y_core).mean())
        trie_blank = float(((lp_core + u_blank[None, :]).argmax(-1) == y_core).mean())
        trie_arch = float(((lp_core + u_arch[None, :]).argmax(-1) == y_core).mean())
        trie_batch = float(((lp_core + u_batch[None, :]).argmax(-1) == y_core).mean())
        # Abstention via 33-way trie: argmax == 32 (NONE)
        trie_abs_raw = float((arr[192:224].argmax(-1) == 32).mean())

        rec = dict(
            model=m, iface=iface,
            native_joint=round(100.0 * float(np.mean([r["joint_ok"] for r in core_res])), 2),
            native_name=round(100.0 * float(np.mean([r["name_ok"] for r in core_res])), 2),
            native_valid=round(100.0 * float(np.mean([r["first_valid"] for r in core_res])), 2),
            native_strict=round(100.0 * float(np.mean([r["strict_valid"] for r in core_res])), 2),
            abstain_native=round(100.0 * float(np.mean([r["name_ok"] for r in abs_res])), 2),
            trie_raw=round(100.0 * trie_raw, 2),
            trie_blank=round(100.0 * trie_blank, 2),
            trie_arch=round(100.0 * trie_arch, 2),
            trie_batch=round(100.0 * trie_batch, 2),
            trie_abstain=round(100.0 * trie_abs_raw, 2),
            mean_mass=round(float(mass[:192].mean()), 4),
            mean_out_toks=round(float(np.mean(gens[iface]["out_lens"])), 1),
        )
        rows.append(rec)
        print(f"[923-v] {m:7s} {iface:7s}: nat_joint={rec['native_joint']:5.1f} nat_name={rec['native_name']:5.1f} "
              f"valid={rec['native_valid']:5.1f} abs={rec['abstain_native']:5.1f} | "
              f"trie raw={rec['trie_raw']:5.1f} blank={rec['trie_blank']:5.1f} arch={rec['trie_arch']:5.1f} batch={rec['trie_batch']:5.1f}",
              flush=True)

    out_d = dest_dir(m)
    out_d.mkdir(exist_ok=False, parents=True)
    p_csv = out_d / "metrics.csv"
    with p_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    cert = dict(
        model=m, gpu=job, cpu=os.environ["SLURM_JOB_ID"],
        sealed=sha_file(d / "sealed.json"), metrics=sha_file(p_csv),
        trie_audits=seal["trie_audits"],
    )
    (out_d / "checked.json").write_text(json.dumps(cert, indent=2, sort_keys=True) + "\n")
    print(f"[923-v] CERTIFIED {m} -> {out_d}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    mode, *rest = sys.argv[1:]
    if mode == "eval":
        run_gpu(*rest)
    elif mode == "verify":
        run_verify(*rest)
    else:
        raise SystemExit("Usage: eval MODEL | verify GPU_JOB MODEL")
