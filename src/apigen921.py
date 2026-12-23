"""Studies 921-APIGen & 922-APIGen: 100%-non-empty multi-parameter continual learning,
verified self-training (factorial T/I/C/U + 2-wave T2/U2 + 1-attempt stream), and
DIRECT GPU crossed selector/executor decomposition V(00), V(10), V(01), V(11)
on 32 clean APIGen/xLAM tools (train265_tasks.json, ZERO empty {} calls, ZERO overlap with 265 confirm).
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
import weights879 as w879
import schoollm as core
from couple833 import t, gen
from grade712 import parse as parse_call, dump as dump_json

OUT = ROOT / "results/program/921_apigen"
VIEWS = ("D", "F", "R", "L")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha_bytes(Path(p).read_bytes())


def hx(obj):
    return sha_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def load_json(p):
    return json.loads(Path(p).read_text())


def build_apigen_stream():
    """32 clean 100%-non-empty tools from train265_tasks.json -> 4 releases x 8 tools.
    Per tool (40 unique queries):
      - 8 continual teaching (2 archived/tool -> 64-record balanced archive)
      - 12 Wave-1 practice (384 total)
      - 12 Wave-2 practice (384 total)
      - 8 held-out dev eval (256 total, stratified by payload novelty vs teaching + practice!)
    """
    api_dir = ROOT / "results/skills/api"
    tasks = load_json(api_dir / "train265_tasks.json")
    ys = load_json(api_dir / "train265_y.json")
    pages = load_json(api_dir / "train265_pages.json")
    by_tool = collections.defaultdict(list)
    for k in sorted(tasks):
        tk = tasks[k]
        nm = tk["name"]
        arg = ys[k]
        if nm in pages and isinstance(arg, dict) and len(arg) > 0:
            by_tool[nm].append(dict(key=k, q=tk["q"], action=nm, args=arg, call=f"{nm} {dump_json(arg)}"))
    top32 = sorted(sorted(by_tool, key=lambda n: (-len(by_tool[n]), n))[:32])
    # Assign into 4 continual releases (8 tools each) deterministically
    rel_order = sorted(top32, key=lambda n: hx(["apigen921_rel", n]))
    releases = [sorted(rel_order[8 * i:8 * (i + 1)]) for i in range(4)]
    stage_of = {nm: i for i, grp in enumerate(releases) for nm in grp}
    # Pair tools within each earlier release (stages 0,1,2 -> 24 earlier tools -> 12 pairs!)
    pairs_by_stage = {}
    sign_X1 = {}
    for st in range(3):
        grp = releases[st]
        pairs_by_stage[st] = [(grp[2 * p], grp[2 * p + 1]) for p in range(4)]
        for p, (a_nm, b_nm) in enumerate(pairs_by_stage[st]):
            s_a = 1 if int(hx(["apigen921_sign", st, p])[-1], 16) % 2 else -1
            sign_X1[a_nm] = s_a
            sign_X1[b_nm] = -s_a
    for nm in releases[3]:
        sign_X1[nm] = 0

    teach, archive, wave1, wave2, dev_eval = [], [], [], [], []
    for nm in top32:
        items = sorted(by_tool[nm], key=lambda x: hx(["apigen921_item", nm, x["key"]]))
        seen_q = set()
        uniq = []
        for it in items:
            qn = re.sub(r"\s+", " ", it["q"].strip().lower())
            if qn not in seen_q:
                seen_q.add(qn)
                it["at"] = stage_of[nm]
                uniq.append(it)
        assert len(uniq) >= 40, (nm, len(uniq))
        teach.extend(uniq[:8])
        archive.extend(uniq[:2])
        wave1.extend(uniq[8:20])
        wave2.extend(uniq[20:32])
        dev_eval.extend(uniq[32:40])

    assert len(teach) == 256 and len(archive) == 64 and len(wave1) == 384 and len(wave2) == 384 and len(dev_eval) == 256
    teach_calls = {x["call"] for x in teach}
    prac_calls = {x["call"] for x in (wave1 + wave2)}
    all_seen_calls = teach_calls | prac_calls
    for x in dev_eval:
        x["novel_strict"] = int(x["call"] not in all_seen_calls)
        x["novel_teach"] = int(x["call"] not in teach_calls)

    return dict(
        tools=sorted(top32), releases=releases, stage_of=stage_of,
        pages={nm: pages[nm] for nm in top32}, sign_X1=sign_X1,
        teach=teach, archive=archive, wave1=wave1, wave2=wave2, dev_eval=dev_eval,
        n_novel_strict=sum(x["novel_strict"] for x in dev_eval),
        n_novel_teach=sum(x["novel_teach"] for x in dev_eval),
    )


def tok_words(s):
    return set(re.findall(r"[a-z0-9]+", str(s).lower()))


def render_prompt(q, stage, view, bench, exclude_key=None):
    avail_tools = sorted(nm for st in range(stage + 1) for nm in bench["releases"][st])
    avail_arch = [x for x in bench["archive"] if x["at"] <= stage and x["key"] != exclude_key]
    parts = [
        "Respond with ONLY one tool call in the exact format: tool_name {\"param\": value}\n"
        "No explanations or extra text."
    ]
    if view in ("F", "L"):
        lines = []
        for nm in avail_tools:
            pg = bench["pages"][nm]
            pl = ", ".join(f"{k}:{v.get('type','any')}" for k, v in sorted(pg["parameters"].items()))
            lines.append(f"{nm}({pl})")
        parts.append("Available tools:\n" + "\n".join(lines))
    if view in ("R", "L"):
        qw = tok_words(q)
        scored = []
        for rec in avail_arch:
            rw = tok_words(rec["q"])
            jacc = len(qw & rw) / max(len(qw | rw), 1)
            scored.append((-jacc, rec["key"], rec))
        scored.sort(key=lambda z: (z[0], z[1]))
        exs = [z[2] for z in scored[:2]]
        ex_txt = "\n".join(f"Request: {e['q']}\nCall: {e['call']}" for e in exs)
        parts.append("Examples:\n" + ex_txt)
    parts.append(f"Request: {q}")
    return "\n\n".join(parts)


def grade_text(text, truth_item):
    s = text.strip()
    op, args = parse_call(dict(text=s, stopped=True, special=False))
    if not op or args is None:
        first_ln = next((ln.strip() for ln in s.splitlines() if ln.strip()), "")
        op, args = parse_call(dict(text=first_ln, stopped=True, special=False))
    name_ok = int(op == truth_item["action"])
    arg_ok = int(args is not None and dump_json(args) == dump_json(truth_item["args"]))
    return dict(method=name_ok, arguments=arg_ok, valid=int(bool(op and args is not None)), joint=name_ok * arg_ok)


def train_steps(r, step_lessons, lr):
    """Exact AdamW cosine LoRA update using schoollm pack/stepsizes + per-record weights.
    `step_lessons`: list of batches; each batch is list of (key, prompt_str, target_str, weight_float).
    """
    import torch
    uniq = {}
    for batch in step_lessons:
        for k, pr, tg, _ in batch:
            if k not in uniq:
                uniq[k] = (k, pr, tg)
    tok_items = core.tokenize(r.tok, list(uniq.values()))
    table = {x[0]: x for x in tok_items}

    r.opt = None
    r.opt = torch.optim.AdamW(r.params, lr=lr, weight_decay=0.01, fused=True)
    r.net.train()
    n_steps = len(step_lessons)
    losses = []
    for j, batch in enumerate(step_lessons):
        rows, eff = [], {}
        mass = 0.0
        for bi, (k, _, _, w) in enumerate(batch):
            uid = f"{j}_{bi}"
            _, p_ids, r_ids = table[k]
            rows.append((uid, p_ids, r_ids))
            eff[uid] = w / len(r_ids)
            mass += w
        assert mass > 0
        cur_lr = core.adjust(j, n_steps, lr)
        for h in r.opt.param_groups:
            h["lr"] = cur_lr
        r.opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for mb in core.stepsizes(sorted(rows, key=lambda x: len(x[1]) + len(x[2])), tokens=3584):
            ids, target, owners, pos = core.pack(r.tok, mb)
            h_out = r.decoder(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
            logits = r.net.get_base_model().lm_head(h_out[owners, pos])
            vals = torch.tensor([eff[u] for u, _, _ in mb], device=ids.device, dtype=torch.float32)
            l_tok = torch.nn.functional.cross_entropy(logits.float(), target, reduction="none")
            loss = (l_tok * vals[owners]).sum() / mass
            loss.backward()
            tot_loss += float(loss.detach())
            del h_out, logits, loss
        torch.nn.utils.clip_grad_norm_(r.params, 1.0, error_if_nonfinite=True)
        r.opt.step()
        losses.append(tot_loss)
    r.opt.zero_grad(set_to_none=True)
    r.net.eval()
    return dict(steps=n_steps, mean_loss=round(float(np.mean(losses)), 4), end_loss=round(float(losses[-1]), 4))


def generate_batch(r, prompts, prefixes=None, max_new=96, bs=64):
    """Fast batched left-padded greedy generation, optionally conditioned on per-prompt canonical prefix!
    When `prefixes` is provided, tokenizes `chat(p) + prefix` as ONE string to avoid BPE boundary splits!
    """
    import torch
    tok = r.tok
    old_side = tok.padding_side
    tok.padding_side = "left"
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id
    seqs = []
    for i, p in enumerate(prompts):
        chat_s = gen.chat(tok, p)
        if prefixes is not None and prefixes[i]:
            base = tok.encode(chat_s + prefixes[i], add_special_tokens=False)
        else:
            base = tok.encode(chat_s, add_special_tokens=False)
        seqs.append(base)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    texts = [""] * len(seqs)
    with torch.inference_mode():
        for off in range(0, len(order), bs):
            idxs = order[off:off + bs]
            chunk = [seqs[u] for u in idxs]
            ml = max(len(s) for s in chunk)
            inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device="cuda")
            att = torch.zeros((len(chunk), ml), dtype=torch.long, device="cuda")
            for bi, s in enumerate(chunk):
                inp[bi, ml - len(s):] = torch.tensor(s, dtype=torch.long, device="cuda")
                att[bi, ml - len(s):] = 1
            out = r.net.generate(input_ids=inp, attention_mask=att, max_new_tokens=max_new, do_sample=False, use_cache=True, pad_token_id=pad_id, eos_token_id=eos_id)
            for bi, u in enumerate(idxs):
                nt = out[bi, ml:].tolist()
                if eos_id in nt:
                    nt = nt[:nt.index(eos_id)]
                txt = tok.decode(nt, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                texts[u] = (prefixes[u] + txt) if (prefixes is not None and prefixes[u]) else txt
    tok.padding_side = old_side
    return texts


def score_trie_32(r, prompts, tools):
    """Exact 32-way candidate trie log-probabilities on all `prompts`."""
    import torch
    tok = r.tok
    probe = tok.encode(gen.chat(tok, "Test"), add_special_tokens=False)
    tails, edges = [], set()
    for nm in tools:
        full = tok.encode(tok.decode(probe, skip_special_tokens=False) + nm + " {", add_special_tokens=False)
        cont = full[len(probe):] if full[:len(probe)] == probe else tok.encode(nm + " {", add_special_tokens=False)
        tails.append(cont[:-1])
        edges.add(cont[-1])
    edges = sorted(edges)
    layout = trie.program(tails, edges)
    seqs = [tok.encode(gen.chat(tok, p), add_special_tokens=False) for p in prompts]
    with torch.inference_mode():
        sc = torch.full((len(seqs), len(tools)), float("nan"), device="cuda", dtype=torch.float32)
        for gi, grp in enumerate(trie.groups(seqs, tails)):
            sc[grp] = trie.compute(r, [seqs[k] for k in grp], layout, prove=(gi == 0))
        arr = sc.cpu().numpy()
    assert np.isfinite(arr).all() and np.exp(arr.astype(np.float64)).sum(-1).max() <= 1.0002
    return arr


def run_folder(m, seed, arm, job):
    return ROOT / "runs" / f"apigen921_{m}_{seed}_{arm}_{job}"


def dest_dir(m, seed, arm):
    return OUT / m / str(seed) / arm


def run_gpu(m, seed, arm):
    """Complete end-to-end 4-release continual parent + Wave-1/2 factorial self-training (T, I, C, U, T2, U2) +
    DIRECT GPU crossed selector/executor evaluation V(00), V(10), V(01), V(11) on 100%-non-empty APIGen!
    """
    import torch
    t0 = time.monotonic()
    slurm = os.environ["SLURM_JOB_ID"]
    assert m in ("olmo1", "olmo7") and arm in ("B", "X1", "Y1")
    seed_i = int(seed)
    bench = build_apigen_stream()
    tools = bench["tools"]
    tool_idx = {nm: i for i, nm in enumerate(tools)}

    d = run_folder(m, seed_i, arm, slurm)
    d.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    lr = 1e-4
    r = t.actor(m, d, seed_i, lr)

    # 1) Train 4 continual releases (matched-batch 4/4/4/4 displays per step!)
    # Each release i introduces 8 tools x 8 records = 64 incoming records (2 presentations each -> 16 steps of 4 records = 8 prompts/display? Use 8 records/step x 2 presentations = 16 prompts/step!)
    # For stages i >= 1, include 4 incoming + 4 archived earlier records per step (exact 4/4/4/4 batch balance!)
    stage_stats = []
    for st in range(4):
        inc = [x for x in bench["teach"] if x["at"] == st]
        arch_old = [x for x in bench["archive"] if x["at"] < st]
        # Repeat incoming twice (128 record slots) + balanced old archive slots
        rng_st = np.random.default_rng(seed_i * 10 + st)
        inc_pool = list(inc) * 2
        rng_st.shuffle(inc_pool)
        steps = []
        if st == 0:
            # 16 steps of 8 incoming records (4 together DL, 4 apart FR)
            for off in range(0, len(inc_pool), 8):
                chunk = inc_pool[off:off + 8]
                batch = []
                for idx_c, x in enumerate(chunk):
                    vws = ("D", "L") if idx_c < 4 else ("F", "R")
                    for vw in vws:
                        pr = render_prompt(x["q"], st, vw, bench, exclude_key=x["key"])
                        batch.append((f"st{st}_{x['key']}_{vw}", pr, x["call"], 1.0))
                steps.append(batch)
        else:
            # 32 steps of 4 incoming + 4 earlier archived records (exact 4/4/4/4 displays per step!)
            # Pair earlier tools with opposite signs: B alternates; X1/Y1 holds assigned sign!
            pair_units = []
            for ps in range(st):
                grp = bench["releases"][ps]
                for p in range(4):
                    a_nm, b_nm = grp[2 * p], grp[2 * p + 1]
                    a_recs = [x for x in arch_old if x["action"] == a_nm]
                    b_recs = [x for x in arch_old if x["action"] == b_nm]
                    for rk in range(2):
                        pair_units.append((a_recs[rk], b_recs[rk]))
            n_steps_st = len(inc_pool) // 4  # 32 steps
            old_cycle = []
            while len(old_cycle) < n_steps_st * 2:
                cp = list(pair_units)
                rng_st.shuffle(cp)
                old_cycle.extend(cp)
            occ = collections.Counter()
            for step_i in range(n_steps_st):
                batch = []
                # 4 incoming (2 DL, 2 FR)
                for idx_c, x in enumerate(inc_pool[4 * step_i:4 * (step_i + 1)]):
                    vws = ("D", "L") if idx_c < 2 else ("F", "R")
                    for vw in vws:
                        pr = render_prompt(x["q"], st, vw, bench, exclude_key=x["key"])
                        batch.append((f"st{st}_{x['key']}_{vw}", pr, x["call"], 1.0))
                # 2 pairs = 4 earlier records (always opposite signs within each pair!)
                for a_x, b_x in old_cycle[2 * step_i:2 * (step_i + 1)]:
                    if arm == "B":
                        s_a = 1 if occ[a_x["key"]] % 2 == 0 else -1
                    else:
                        s_a = bench["sign_X1"][a_x["action"]] * (1 if arm == "X1" else -1)
                    occ[a_x["key"]] += 1
                    for rec_x, s_val in ((a_x, s_a), (b_x, -s_a)):
                        vws = ("D", "L") if s_val == 1 else ("F", "R")
                        for vw in vws:
                            pr = render_prompt(rec_x["q"], st, vw, bench, exclude_key=rec_x["key"])
                            batch.append((f"st{st}_{rec_x['key']}_{vw}", pr, rec_x["call"], 1.0))
                steps.append(batch)
        st_info = train_steps(r, steps, lr)
        stage_stats.append(dict(stage=st, **st_info))
        print(f"[921-apigen] parent {m} s={seed_i} {arm} stage={st} {st_info} {time.monotonic()-t0:.1f}s", flush=True)

    p_parent = d / "parent.safetensors"
    parent_sha = core.save(r, p_parent)

    # Pre-render 256 dev x 4 views + 64 archive x 4 views prompts (stage=3)
    dev_prompts = [render_prompt(x["q"], 3, vw, bench, exclude_key=x["key"]) for x in bench["dev_eval"] for vw in VIEWS]
    arch_prompts = [render_prompt(x["q"], 3, vw, bench, exclude_key=x["key"]) for x in bench["archive"] for vw in VIEWS]
    w1_prompts = [render_prompt(x["q"], 3, vw, bench, exclude_key=x["key"]) for x in bench["wave1"] for vw in VIEWS]
    w2_prompts = [render_prompt(x["q"], 3, vw, bench, exclude_key=x["key"]) for x in bench["wave2"] for vw in VIEWS]

    def eval_checkpoint(tag_name):
        dlp = score_trie_32(r, dev_prompts, tools).reshape(256, 4, 32)
        alp = score_trie_32(r, arch_prompts, tools).reshape(64, 4, 32)
        raw_texts = generate_batch(r, dev_prompts, max_new=96, bs=64)
        return dlp, alp, raw_texts

    def collect_wave(wave_items, wave_prompts):
        texts = generate_batch(r, wave_prompts, max_new=96, bs=64)
        accept, targets = {}, {}
        n_cov, n_acc = 0, 0
        for i, x in enumerate(wave_items):
            bits = [grade_text(texts[4 * i + vi], x)["joint"] for vi in range(4)]
            accept[x["key"]] = bits
            if sum(bits) > 0:
                targets[x["key"]] = x["call"]
                n_cov += 1
                n_acc += sum(bits)
        return dict(accept=accept, action=targets, covered=n_cov, accepted=n_acc, total=4 * len(wave_items))

    def build_st_batches(wave_items, exp, rule, salt):
        by_k = {x["key"]: x for x in wave_items}
        seq = sorted(exp["action"], key=lambda k: hx(["apigen_st", salt, k]))
        blocks = [seq[i:i + 4] for i in range(0, len(seq), 4)]
        batches = []
        for chunk in blocks:
            y = np.array([exp["accept"][k] for k in chunk], dtype=float)
            w = w879.allocation(y)[rule]  # (len(chunk), 4)
            batch = []
            for ci, k in enumerate(chunk):
                x = by_k[k]
                for vi, vw in enumerate(VIEWS):
                    wt_v = float(w[ci, vi])
                    if wt_v > 0:
                        pr = render_prompt(x["q"], 3, vw, bench, exclude_key=x["key"])
                        batch.append((f"st_{salt}_{k}_{vw}", pr, exp["action"][k], wt_v))
            if batch:
                batches.append(batch)
        return batches

    # Evaluate Parent 0 & collect Wave 1
    dev_lp, ar_lp, raw_gens = {}, {}, {}
    dev_lp["0"], ar_lp["0"], raw_gens["0"] = eval_checkpoint("0")
    exp_w1 = collect_wave(bench["wave1"], w1_prompts)
    print(f"[921-apigen] W1 cov={exp_w1['covered']}/384 acc={exp_w1['accepted']}/1536 {time.monotonic()-t0:.1f}s", flush=True)

    # Cloned Wave-1 updates: T, I, C, U + Wave-2 T2, U2
    adapters = {"0": p_parent}
    st_bills = {}
    for rule in ("T", "I", "C", "U"):
        core.loadweights(r, p_parent)
        batches1 = build_st_batches(bench["wave1"], exp_w1, rule, f"{seed_i}_{arm}_w1")
        st_bills[f"{rule}1"] = train_steps(r, batches1, lr)
        dev_lp[f"{rule}1"], ar_lp[f"{rule}1"], raw_gens[f"{rule}1"] = eval_checkpoint(f"{rule}1")
        if rule in ("T", "U"):
            exp_w2 = collect_wave(bench["wave2"], w2_prompts)
            batches2 = build_st_batches(bench["wave2"], exp_w2, rule, f"{seed_i}_{arm}_w2")
            st_bills[f"{rule}2"] = dict(w2_cov=exp_w2["covered"], w2_acc=exp_w2["accepted"], **train_steps(r, batches2, lr))
            p_w2 = d / f"{rule}2.safetensors"
            core.save(r, p_w2)
            adapters[f"{rule}2"] = p_w2
            dev_lp[f"{rule}2"], ar_lp[f"{rule}2"], raw_gens[f"{rule}2"] = eval_checkpoint(f"{rule}2")
            print(f"[921-apigen] {rule}2 done W2_cov={exp_w2['covered']}/384 {time.monotonic()-t0:.1f}s", flush=True)

    # Direct GPU Crossed Executor Oracle-Prefix Decoding on ALL 256 x 4 = 1,024 dev prompts for 0, T2, U2!
    # Prefix ends cleanly at `action` so OLMo's BPE token ' {"' is never split!
    oracle_prefixes = [x["action"] for x in bench["dev_eval"] for _ in VIEWS]
    cross_gens = {}
    for exec_tg in ("0", "T2", "U2"):
        core.loadweights(r, adapters[exec_tg])
        r.net.eval()
        cross_gens[exec_tg] = generate_batch(r, dev_prompts, prefixes=oracle_prefixes, max_new=96, bs=64)
        print(f"[922-apigen] decoded 1024 oracle prefixes on exec={exec_tg} {time.monotonic()-t0:.1f}s", flush=True)

    npz_d = {}
    for tg in dev_lp:
        npz_d[f"dev_{tg}"] = dev_lp[tg].astype(np.float32)
        npz_d[f"arch_{tg}"] = ar_lp[tg].astype(np.float32)
    np.savez_compressed(d / "logp.npz", **npz_d)
    (d / "outputs.json").write_text(json.dumps(dict(exp_w1=exp_w1, raw=raw_gens, cross=cross_gens), separators=(",", ":")) + "\n")
    seal = dict(
        model=m, seed=seed_i, arm=arm, job=slurm, gpu=torch.cuda.get_device_name(0),
        code_sha=sha_file(Path(__file__)), pre_sha=sha_file(ROOT / "notes/921_apigen_pre.md"),
        parent_sha=parent_sha, stage_stats=stage_stats, st_bills=st_bills,
        logp_sha=sha_file(d / "logp.npz"), out_sha=sha_file(d / "outputs.json"),
        elapsed_sec=round(time.monotonic() - t0, 2),
    )
    (d / "sealed.json").write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    print(f"[921-apigen] SEALED {m} s={seed_i} {arm} in {seal['elapsed_sec']}s", flush=True)


def run_verify(job, m, seed, arm):
    seed_i = int(seed)
    d = run_folder(m, seed_i, arm, job)
    seal = load_json(d / "sealed.json")
    assert seal["job"] == job and seal["logp_sha"] == sha_file(d / "logp.npz") and seal["out_sha"] == sha_file(d / "outputs.json")
    bench = build_apigen_stream()
    tools = bench["tools"]
    tool_idx = {nm: i for i, nm in enumerate(tools)}
    y_true = np.array([tool_idx[x["action"]] for x in bench["dev_eval"]], dtype=np.int64)
    novel_strict = np.array([bool(x["novel_strict"]) for x in bench["dev_eval"]], dtype=bool)
    novel_teach = np.array([bool(x["novel_teach"]) for x in bench["dev_eval"]], dtype=bool)
    seen_m = ~novel_strict

    z = np.load(d / "logp.npz")
    out = load_json(d / "outputs.json")
    exp_w1 = out["exp_w1"]
    v_signs = np.array([1.0, -1.0, -1.0, 1.0])
    # W1 pre-update forecast signs
    dose_tool = collections.defaultdict(float)
    movable = 0
    for x in bench["wave1"]:
        D, F, R, L = exp_w1["accept"][x["key"]]
        n = D + F + R + L
        if D * L != F * R:
            movable += 1
        dose_tool[x["action"]] += (D * L - F * R) / max(n, 1)
    q_w1_sign = np.sign([dose_tool[x["action"]] for x in bench["dev_eval"]])
    q_assign_sign = np.array([bench["sign_X1"][x["action"]] * (1 if arm == "X1" else (-1 if arm == "Y1" else 0)) for x in bench["dev_eval"]])

    tags = ["0", "T1", "I1", "C1", "U1", "T2", "U2"]
    j_raw = {}
    tag_sum = {}
    for tg in tags:
        txts = out["raw"][tg]
        jm = np.zeros((256, 4), dtype=float)
        for i, x in enumerate(bench["dev_eval"]):
            for vi in range(4):
                jm[i, vi] = grade_text(txts[4 * i + vi], x)["joint"]
        j_raw[tg] = jm
        h_v = (jm @ v_signs) / 2.0
        tag_sum[tg] = dict(
            all=round(100.0 * float(jm.mean()), 2),
            D=round(100.0 * float(jm[:, 0].mean()), 2),
            F=round(100.0 * float(jm[:, 1].mean()), 2),
            R=round(100.0 * float(jm[:, 2].mean()), 2),
            L=round(100.0 * float(jm[:, 3].mean()), 2),
            assigned_gap=round(100.0 * float((h_v[q_assign_sign != 0] * q_assign_sign[q_assign_sign != 0]).mean()), 2) if (q_assign_sign != 0).any() else 0.0,
        )

    diff_TI = j_raw["T1"] - j_raw["I1"]
    nz = (q_w1_sign != 0)
    contrasts = dict(
        movable_records=movable,
        nonzero_tools=sum(1 for v in dose_tool.values() if abs(v) > 1e-12),
        I_minus_T_all=round(100.0 * float((-diff_TI).mean()), 3),
        U_minus_T_all=round(100.0 * float((j_raw["U1"] - j_raw["T1"]).mean()), 3),
        aligned_T_minus_I=round(100.0 * float((q_w1_sign[nz] * (diff_TI[nz] @ v_signs) / 2.0).mean()), 3) if nz.any() else 0.0,
    )

    # Direct GPU crossed selector/executor decomposition V(00), V(10), V(01), V(11) on 100%-NON-EMPTY calls!
    E_gpu, S_sel = {}, {}
    for tg in ("0", "T2", "U2"):
        txts = out["cross"][tg]
        em = np.zeros((256, 4), dtype=float)
        for i, x in enumerate(bench["dev_eval"]):
            for vi in range(4):
                em[i, vi] = grade_text(txts[4 * i + vi], x)["joint"]
        E_gpu[tg] = em
        dlp = z[f"dev_{tg}"].astype(np.float64)
        alp = z[f"arch_{tg}"].astype(np.float64)
        u_ap = np.stack([cal916.fit_prior(alp[:, vi, :])[0] for vi in range(4)], axis=0)
        S_sel[tg, "raw_name"] = (dlp.argmax(-1) == y_true[:, None]).astype(float)
        S_sel[tg, "arch_prior"] = ((dlp + u_ap[None, :, :]).argmax(-1) == y_true[:, None]).astype(float)

    cross_sum = {}
    for tg in ("T2", "U2"):
        for sr in ("raw_name", "arch_prior"):
            for vw_nm, vw_sl in (("all", slice(0, 4)), ("D", slice(0, 1))):
                for sub_nm, mask in (("all_nonempty", np.ones(256, dtype=bool)), ("strict_novel", novel_strict), ("seen_nonempty", seen_m)):
                    if not mask.any():
                        continue
                    v00 = 100.0 * float((S_sel["0", sr] * E_gpu["0"])[mask, vw_sl].mean())
                    v10 = 100.0 * float((S_sel[tg, sr] * E_gpu["0"])[mask, vw_sl].mean())
                    v01 = 100.0 * float((S_sel["0", sr] * E_gpu[tg])[mask, vw_sl].mean())
                    v11 = 100.0 * float((S_sel[tg, sr] * E_gpu[tg])[mask, vw_sl].mean())
                    cross_sum[f"{tg}_{sr}_{vw_nm}_{sub_nm}"] = dict(
                        n=int(mask.sum()), v00=round(v00, 2), v10=round(v10, 2), v01=round(v01, 2), v11=round(v11, 2),
                        gain=round(v11 - v00, 2),
                        sel=round(0.5 * ((v10 - v00) + (v11 - v01)), 2),
                        exec=round(0.5 * ((v01 - v00) + (v11 - v10)), 2),
                        inter=round(v11 - v10 - v01 + v00, 2),
                    )

    out_d = dest_dir(m, seed_i, arm)
    out_d.mkdir(exist_ok=False, parents=True)
    p_sum = out_d / "summary.json"
    p_sum.write_text(json.dumps(dict(
        model=m, seed=seed_i, arm=arm,
        n_novel_strict=int(novel_strict.sum()), n_novel_teach=int(novel_teach.sum()),
        tags=tag_sum, contrasts=contrasts, cross=cross_sum,
    ), indent=2, sort_keys=True) + "\n")
    (out_d / "checked.json").write_text(json.dumps(dict(
        gpu=job, cpu=os.environ["SLURM_JOB_ID"],
        sealed=sha_file(d / "sealed.json"), summary=sha_file(p_sum),
    ), indent=2, sort_keys=True) + "\n")
    print(f"[921-apigen-v] CERTIFIED {m} s={seed_i} {arm} (novel={int(novel_strict.sum())}/256): contrasts={contrasts}", flush=True)
    for sub in ("all_nonempty", "strict_novel"):
        if f"U2_arch_prior_D_{sub}" in cross_sum:
            c = cross_sum[f"U2_arch_prior_D_{sub}"]
            print(f"  U2 arch D {sub:13s} (n={c['n']:3d}): 00={c['v00']} 01={c['v01']} 11={c['v11']} | gain={c['gain']:+.2f} sel={c['sel']:+.2f} exec={c['exec']:+.2f}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    mode, *rest = sys.argv[1:]
    if mode == "run":
        run_gpu(*rest)
    elif mode == "verify":
        run_verify(*rest)
    else:
        raise SystemExit("Usage: run MODEL SEED ARM | verify GPU_JOB MODEL SEED ARM")
