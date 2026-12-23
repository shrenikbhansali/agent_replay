"""Study 935: Independent external ToolACE benchmark for public released lineages (SFT->DPO->RLVR)
with per-query unseen tool rosters, randomized/reversed/pos_first/pos_last/alias perturbations,
exact per-query K-way candidate scoring, and Position-Slot Prior Matching (Slot-PMD) on unseen menus.
"""
import collections, csv, hashlib, json, math, os, re, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import calibrate916 as cal916

OUT = ROOT / "results/program/935"
IFACES = ("rand", "rev", "pos_first", "pos_last", "alias")


def hx(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_toolace_bench():
    """Extract 320 clean single-call ToolACE items with >= 4 distinct tools (64 archive + 256 eval)."""
    src_p = ROOT / "external/cl-data/toolace/data.json"
    raw = json.loads(src_p.read_text())
    items = []
    seen_q = set()
    for idx, row in enumerate(raw):
        convs = row.get("conversations", [])
        usr = [c["value"] for c in convs if c.get("from") == "user"]
        asst = [c["value"] for c in convs if c.get("from") == "assistant"]
        if not usr or not asst:
            continue
        m = re.match(r"^\[([A-Za-z0-9_.\- ]+)\((.*)\)\]$", asst[0].strip())
        if not m or "), " in asst[0]:
            continue
        gold_name = m.group(1).strip()
        gold_args = m.group(2).strip()
        sys_txt = row.get("system", "")
        s_i, e_i = sys_txt.find("[{"), sys_txt.rfind("}]")
        if s_i == -1 or e_i == -1:
            continue
        try:
            tlist = json.loads(sys_txt[s_i:e_i + 2])
        except Exception:
            continue
        if not isinstance(tlist, list) or len(tlist) < 4 or len(tlist) > 8:
            continue
        names = [str(t.get("name", "")).strip() for t in tlist]
        if len(set(names)) != len(names) or gold_name not in names:
            continue
        # Keep compact prompts (< 2400 chars for tools) and unique user queries
        q = usr[0].strip()
        qn = re.sub(r"\s+", " ", q.lower())
        if qn in seen_q or len(q) > 600 or len(json.dumps(tlist)) > 3500:
            continue
        seen_q.add(qn)
        items.append(dict(
            key=f"ta_{idx:05d}", q=q, gold_name=gold_name, gold_args=gold_args,
            nonempty=int(len(gold_args) > 0), tools=tlist,
        ))
    items.sort(key=lambda x: hx(["toolace935", x["key"]]))
    assert len(items) >= 320, len(items)
    selected = items[:320]
    arch = selected[:64]
    ev = selected[64:320]
    return dict(archive=arch, eval_items=ev, source_sha=sha_file(src_p), total_eligible=len(items))


def render_item(item, iface):
    """Render item under `iface` and return (prompt_str, ordered_cand_names, gold_idx)."""
    tlist = list(item["tools"])
    # Base randomized order (independent of dataset author's original position-0 bias!)
    rand_order = sorted(range(len(tlist)), key=lambda i: hx(["ta935_ord", item["key"], tlist[i]["name"]]))
    if iface == "rand":
        ord_idx = rand_order
    elif iface == "rev":
        ord_idx = list(reversed(rand_order))
    elif iface == "pos_first":
        g_i = next(i for i in rand_order if tlist[i]["name"] == item["gold_name"])
        ord_idx = [g_i] + [i for i in rand_order if i != g_i]
    elif iface == "pos_last":
        g_i = next(i for i in rand_order if tlist[i]["name"] == item["gold_name"])
        ord_idx = [i for i in rand_order if i != g_i] + [g_i]
    elif iface == "alias":
        ord_idx = rand_order
    else:
        raise ValueError(iface)

    ordered = [tlist[i] for i in ord_idx]
    if iface == "alias":
        cand_names = [f"fn_{k+1:02d}" for k in range(len(ordered))]
    else:
        cand_names = [t["name"] for t in ordered]
    gold_idx = next(k for k, t in enumerate(ordered) if t["name"] == item["gold_name"])

    lines = []
    for nm, t in zip(cand_names, ordered):
        desc = str(t.get("description", "")).strip().replace("\n", " ")[:180]
        params = t.get("parameters", {})
        if isinstance(params, dict) and "properties" in params and isinstance(params["properties"], dict):
            pstr = ", ".join(sorted(params["properties"].keys()))
        else:
            pstr = ""
        lines.append(f"- {nm}({pstr}): {desc}")

    prompt = (
        "Select the single best tool for the user's request and respond with ONLY: tool_name(args)\n"
        "Available tools:\n" + "\n".join(lines) + f"\n\nUser request: {item['q']}"
    )
    return prompt, cand_names, gold_idx


def score_candidates_exact(net, tok, prompt, cand_names):
    """Exact conditional log-prob of each candidate tool name + '(' via single batched forward pass."""
    import torch
    chat = tok.apply_chat_template([dict(role="user", content=prompt)], tokenize=False, add_generation_prompt=True)
    p_ids = tok.encode(chat, add_special_tokens=False)
    seqs, cont_lens = [], []
    for nm in cand_names:
        c_ids = tok.encode(nm + "(", add_special_tokens=False)
        seqs.append(p_ids + c_ids)
        cont_lens.append(len(c_ids))
    ml = max(len(s) for s in seqs)
    pad_id = tok.pad_token_id
    inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device="cuda")
    att = torch.zeros((len(seqs), ml), dtype=torch.long, device="cuda")
    for bi, s in enumerate(seqs):
        inp[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
        att[bi, :len(s)] = 1
    with torch.inference_mode():
        logits = net(input_ids=inp, attention_mask=att, use_cache=False).logits
        lp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
    scores = []
    p_len = len(p_ids)
    for bi, cl in enumerate(cont_lens):
        # Sum log-probs of tokens at positions p_len .. p_len + cl - 1
        pos = torch.arange(p_len - 1, p_len - 1 + cl, device="cuda")
        tgt = inp[bi, p_len:p_len + cl]
        scores.append(float(lp[bi, pos, tgt].sum().item()))
    return scores


def run_eval(m):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    slurm = os.environ["SLURM_JOB_ID"]
    bench = build_toolace_bench()
    d = ROOT / "runs" / f"toolace935_{m}_{slurm}"
    d.mkdir(exist_ok=False, parents=True)

    mpath = ROOT / "models" / m
    tok = AutoTokenizer.from_pretrained(str(mpath), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    net = AutoModelForCausalLM.from_pretrained(
        str(mpath), local_files_only=True, dtype=torch.bfloat16, device_map="cuda",
    )
    net.eval()
    print(f"[935] Loaded {m} on {torch.cuda.get_device_name(0)} in {time.monotonic()-t0:.1f}s", flush=True)

    all_items = bench["archive"] + bench["eval_items"]  # 64 + 256 = 320
    results = {}
    for ifc in IFACES:
        scores_list, gold_list, k_list, cands_list, prompts = [], [], [], [], []
        for it in all_items:
            pr, cands, g_idx = render_item(it, ifc)
            sc = score_candidates_exact(net, tok, pr, cands)
            scores_list.append(sc)
            gold_list.append(g_idx)
            k_list.append(len(cands))
            cands_list.append(cands)
            prompts.append(pr)

        # Native greedy generation on the 256 eval items!
        ev_prompts = prompts[64:]
        seqs = [tok.encode(tok.apply_chat_template([dict(role="user", content=p)], tokenize=False, add_generation_prompt=True), add_special_tokens=False) for p in ev_prompts]
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        gens = [""] * len(seqs)
        with torch.inference_mode():
            for off in range(0, len(order), 32):
                idxs = order[off:off + 32]
                chunk = [seqs[u] for u in idxs]
                ml = max(len(s) for s in chunk)
                inp = torch.full((len(chunk), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(chunk), ml), dtype=torch.long, device="cuda")
                for bi, s in enumerate(chunk):
                    inp[bi, ml - len(s):] = torch.tensor(s, dtype=torch.long, device="cuda")
                    att[bi, ml - len(s):] = 1
                out = net.generate(input_ids=inp, attention_mask=att, max_new_tokens=64, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi, u in enumerate(idxs):
                    nt = out[bi, ml:].tolist()
                    if tok.eos_token_id in nt:
                        nt = nt[:nt.index(tok.eos_token_id)]
                    gens[u] = tok.decode(nt, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        results[ifc] = dict(scores=scores_list, golds=gold_list, ks=k_list, cands=cands_list[64:], gens=gens)
        print(f"[935] {m} iface={ifc:9s} done {time.monotonic()-t0:.1f}s", flush=True)

    (d / "data.json").write_text(json.dumps(results, separators=(",", ":")) + "\n")
    seal = dict(
        model=m, job=slurm, gpu=torch.cuda.get_device_name(0),
        code_sha=sha_file(Path(__file__)), pre_sha=sha_file(ROOT / "notes/935_pre.md"),
        data_sha=sha_file(d / "data.json"), source_sha=bench["source_sha"],
        elapsed_sec=round(time.monotonic() - t0, 2),
    )
    (d / "sealed.json").write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    print(f"[935] SEALED {m} in {seal['elapsed_sec']}s", flush=True)


def fit_slot_pmd(arch_scores):
    """Fit 3-bin relative position-slot offset (first, middle, last) on unlabeled archive menus of variable K!
    Matches uniform expected probability mass per slot bin across the 64 archive menus via damped Newton/L-BFGS.
    """
    # Map each item's K tools to 3 relative bins: 0 (first), 2 (last), 1 (middle 1..K-2)
    # Target probability mass for bin b on item i is (count of slots in bin b) / K_i!
    u = np.zeros(3, dtype=np.float64)
    bins_list = []
    target = np.zeros(3, dtype=np.float64)
    for sc in arch_scores:
        K = len(sc)
        b_idx = np.array([0 if j == 0 else (2 if j == K - 1 else 1) for j in range(K)], dtype=np.int64)
        bins_list.append((np.array(sc, dtype=np.float64), b_idx))
        for b in range(3):
            target[b] += float(np.sum(b_idx == b)) / K

    for _ in range(100):
        pred = np.zeros(3, dtype=np.float64)
        H = np.zeros((3, 3), dtype=np.float64)
        for sc, b_idx in bins_list:
            z = sc + u[b_idx]
            z -= z.max()
            p = np.exp(z)
            p /= p.sum()
            pb = np.array([p[b_idx == b].sum() for b in range(3)])
            pred += pb
            H += np.diag(pb) - np.outer(pb, pb)
        g = pred - target
        if np.max(np.abs(g)) < 1e-8:
            break
        # Project zero-mean Newton step
        A = np.zeros((4, 4))
        A[:3, :3] = H + 1e-6 * np.eye(3)
        A[:3, 3] = 1.0
        A[3, :3] = 1.0
        rhs = np.zeros(4)
        rhs[:3] = -g
        step = np.linalg.solve(A, rhs)[:3]
        step -= step.mean()
        u += 0.5 * step
        u -= u.mean()
    return u


def run_verify(job, m):
    d = ROOT / "runs" / f"toolace935_{m}_{job}"
    seal = json.loads((d / "sealed.json").read_text())
    assert seal["job"] == job and seal["data_sha"] == sha_file(d / "data.json")
    data = json.loads((d / "data.json").read_text())

    rows = []
    for ifc in IFACES:
        blk = data[ifc]
        ar_sc = blk["scores"][:64]
        ev_sc = blk["scores"][64:]
        ev_g = blk["golds"][64:]
        ev_cands = blk["cands"]
        ev_gens = blk["gens"]

        u_slot = fit_slot_pmd(ar_sc)
        raw_ok, slot_ok, nat_ok, nat_valid = [], [], [], []
        first_pick_rate, last_pick_rate = [], []
        for sc, g, cands, txt in zip(ev_sc, ev_g, ev_cands, ev_gens):
            sc_a = np.array(sc, dtype=np.float64)
            K = len(sc_a)
            p_raw = int(np.argmax(sc_a))
            raw_ok.append(int(p_raw == g))
            first_pick_rate.append(int(p_raw == 0))
            last_pick_rate.append(int(p_raw == K - 1))

            b_idx = np.array([0 if j == 0 else (2 if j == K - 1 else 1) for j in range(K)], dtype=np.int64)
            p_slot = int(np.argmax(sc_a + u_slot[b_idx]))
            slot_ok.append(int(p_slot == g))

            # Native parser: extract tool name before '('
            s_clean = txt.strip().lstrip("[")
            m_call = re.match(r"^([A-Za-z0-9_.\- ]+?)\s*\(", s_clean)
            pred_nm = m_call.group(1).strip() if m_call else ""
            nat_valid.append(int(pred_nm in cands))
            nat_ok.append(int(pred_nm == cands[g]))

        row = dict(
            model=m, iface=ifc,
            cand_raw=round(100.0 * float(np.mean(raw_ok)), 2),
            cand_slot_pmd=round(100.0 * float(np.mean(slot_ok)), 2),
            native_name=round(100.0 * float(np.mean(nat_ok)), 2),
            native_valid=round(100.0 * float(np.mean(nat_valid)), 2),
            pick_first_pct=round(100.0 * float(np.mean(first_pick_rate)), 2),
            pick_last_pct=round(100.0 * float(np.mean(last_pick_rate)), 2),
            slot_u=[round(float(v), 3) for v in u_slot],
        )
        rows.append(row)

    out_d = OUT / m
    out_d.mkdir(exist_ok=False, parents=True)
    p_csv = out_d / "metrics.csv"
    with p_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out_d / "checked.json").write_text(json.dumps(dict(
        model=m, gpu=job, cpu=os.environ["SLURM_JOB_ID"],
        sealed=sha_file(d / "sealed.json"), metrics=sha_file(p_csv),
    ), indent=2, sort_keys=True) + "\n")
    print(f"[935-v] CERTIFIED ToolACE {m}:", flush=True)
    for r in rows:
        print(f"  {r['iface']:9s} | cand_raw={r['cand_raw']:5.2f} slot_pmd={r['cand_slot_pmd']:5.2f} | nat_n={r['native_name']:5.2f} | p_first={r['pick_first_pct']:5.1f}% p_last={r['pick_last_pct']:5.1f}% u={r['slot_u']}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cmd, *rest = sys.argv[1:]
    if cmd == "eval":
        run_eval(*rest)
    elif cmd == "verify":
        run_verify(*rest)
    else:
        raise SystemExit("Usage: eval MODEL | verify GPU_JOB MODEL")
