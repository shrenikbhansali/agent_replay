"""Study 929: Adaptation mechanism test — LoRA r=8 vs LoRA r=64 vs Full-Parameter Fine-Tuning
on the exact matched-batch 4-release STE continual schedule (couple833 X1/Y1).
"""
import sqlite3
import collections, hashlib, json, math, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import couple833 as base833
import serve834 as s834
import trie730 as trie
import input913 as in913
import probe916 as p916
import calibrate916 as cal916
import grade712 as syntax
import schoollm as core
from couple833 import hx, sha, load, t, gen, panel, design, VIEWS, code

OUT = ROOT / "results/program/929"
MODES = {
    "lora8":    dict(kind="lora", rank=8,  lr=1e-4),
    "lora64":   dict(kind="lora", rank=64, lr=1e-4),
    "full_2e5": dict(kind="full", rank=0,  lr=2e-5),
    "full_5e5": dict(kind="full", rank=0,  lr=5e-5),
}


class FullAdapter:
    """Thin wrapper matching PeftModel interface for full-parameter fine-tuning."""
    def __init__(self, base):
        self.base = base

    def get_base_model(self):
        return self.base

    def train(self, mode=True):
        self.base.train(mode)
        return self

    def eval(self):
        self.base.eval()
        return self

    def generate(self, *a, **kw):
        return self.base.generate(*a, **kw)

    def named_parameters(self):
        return self.base.named_parameters()

    def parameters(self):
        return self.base.parameters()

    def __call__(self, *a, **kw):
        return self.base(*a, **kw)


def build_actor(m, mode, seed_i, d):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lmcore import Reader, seed_all

    cfg = MODES[mode]
    if cfg["kind"] == "lora":
        from home519 import choices as home_choices
        r = Reader(m, seed_i, d, labels=home_choices(m), target="full", rank=cfg["rank"], lr=cfg["lr"])
        r.reset()
        r.net.eval()
        return r, cfg["lr"], False

    # Full-parameter fine-tuning with exact FP32 master weights + BF16 autocast
    t0 = time.monotonic()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    seed_all(seed_i)
    mpath = ROOT / "models" / m
    tok = AutoTokenizer.from_pretrained(str(mpath), local_files_only=True, trust_remote_code=False)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        str(mpath), local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, use_safetensors=True, attn_implementation="sdpa"
    ).to("cuda")
    base.config.use_cache = False
    for p in base.parameters():
        p.requires_grad_(True)
    params = [p for p in base.parameters() if p.requires_grad]
    n_tun = sum(p.numel() for p in params)
    print(f"[929] Full-FT {m} on {torch.cuda.get_device_name(0)} loaded in {time.monotonic()-t0:.1f}s ({n_tun:,} FP32 params)", flush=True)
    r = SimpleNamespace(
        name=m, seed=seed_i, output=d, lr=cfg["lr"], tok=tok,
        net=FullAdapter(base), decoder=base.model, params=params, opt=None,
    )
    return r, cfg["lr"], True


def learn_full_autocast(r, rows, steps, lr):
    """Exact replica of practice535.learn with BF16 autocast over FP32 master weights."""
    import torch
    if not steps:
        return []
    r.opt = None
    r.opt = torch.optim.AdamW(r.params, lr=lr, weight_decay=0.01, fused=True)
    r.net.train()
    log = []
    for j, keys in enumerate(steps):
        items = [rows[k] for k in keys]
        out_toks = sum(len(x[2]) for x in items)
        cur_lr = core.adjust(j, len(steps), lr)
        for h in r.opt.param_groups:
            h["lr"] = cur_lr
        r.opt.zero_grad(set_to_none=True)
        total = 0.0
        for grp in core.stepsizes(sorted(items, key=lambda x: len(x[1]) + len(x[2])), tokens=3584):
            ids, target, bi, bj = core.pack(r.tok, grp)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = r.decoder(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
                z = r.net.get_base_model().lm_head(y[bi, bj])
                loss = torch.nn.functional.cross_entropy(z.float(), target, reduction="sum")
            (loss / out_toks).backward()
            total += float(loss.detach())
            del y, z, loss
        grad = float(torch.nn.utils.clip_grad_norm_(r.params, 1.0, error_if_nonfinite=True))
        assert math.isfinite(grad)
        r.opt.step()
        log.append(dict(loss=float(total / out_toks), lr=cur_lr, grad=grad))
    r.opt.zero_grad(set_to_none=True)
    r.opt = None
    torch.cuda.empty_cache()
    return log


def run_folder(m, mode, seed, arm, job):
    return ROOT / "runs" / f"adapt929_{m}_{mode}_{seed}_{arm}_{job}"


def dest_dir(m, mode, seed, arm):
    return OUT / m / mode / str(seed) / arm


def run_train(m, mode, seed, arm):
    import torch
    t0 = time.monotonic()
    slurm = os.environ["SLURM_JOB_ID"]
    assert m in ("olmo1", "olmo7") and mode in MODES and arm in ("X1", "Y1")
    if m == "olmo7":
        assert mode in ("lora8", "lora64"), "Full-FT reserved for olmo1 on single H200"
    seed_i = int(seed)
    d = run_folder(m, mode, seed_i, arm, slurm)
    d.mkdir(exist_ok=False, parents=True)

    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    r, lr, is_full = build_actor(m, mode, seed_i, d)
    tr = panel.FixedSize(r.tok)
    a = s834.config(m, "0", arm)
    a.seed = seed_i
    a.lr = lr

    # Record initial parameter L2 norm
    init_norm = math.sqrt(sum(float(p.detach().float().pow(2).sum().item()) for p in r.params))
    stage_bills = []
    for i in range(4):
        idx, table = base833.cache(tr, i)
        rows_i = base833.dispatch(i, arm)
        steps_i = [[code(k, h) for k, h in g] for g in rows_i]
        if is_full:
            trace = learn_full_autocast(r, table, steps_i, lr)
        else:
            r.opt = None
            r.opt = torch.optim.AdamW(r.params, lr=lr, weight_decay=0.01, fused=True)
            r.net.train()
            trace = t.learn(r, table, steps_i, a)
            r.opt.zero_grad(set_to_none=True)
            r.net.eval()
        stage_bills.append(dict(stage=i, steps=len(steps_i), loss_end=round(float(trace[-1]["loss"]), 4)))
        print(f"[929] trained {m} {mode} s={seed_i} {arm} stage={i} loss={trace[-1]['loss']:.4f} {time.monotonic()-t0:.1f}s", flush=True)

    # Compute parameter fingerprint (compact SHA of sample stats + final norm) without dumping 3GB weights!
    fin_norm = math.sqrt(sum(float(p.detach().float().pow(2).sum().item()) for p in r.params))
    sig_vec = [round(float(p.detach().float().mean().item()), 8) for p in r.params[:32]]
    param_digest = hx(dict(n_params=sum(p.numel() for p in r.params), init_norm=round(init_norm, 6), fin_norm=round(fin_norm, 6), sig=sig_vec))

    # Convert Full-FT weights to BF16 for exact trie & greedy eval matching LoRA base dtype!
    if is_full:
        r.net.get_base_model().to(torch.bfloat16)
        r.net.eval()
        torch.cuda.empty_cache()

    # 1) Exact 50-way trie log-probabilities on all 3,200 dev + 412 archive/blank prompts
    seq_dev, tails, grp_dev, meta_dev = in913.inputs(tr, m, "A")
    seq_ar, tails_ar, grp_ar, meta_ar = p916.arch_inputs(tr, m, "A")
    assert tails == tails_ar
    layout = trie.program(tails, meta_dev["edges"])
    with torch.inference_mode():
        dev_sc = torch.full((len(seq_dev), 50), float("nan"), device="cuda", dtype=torch.float32)
        for gi, b in enumerate(grp_dev):
            dev_sc[b] = trie.compute(r, [seq_dev[k] for k in b], layout, prove=(gi == 0))
        ar_sc = torch.full((len(seq_ar), 50), float("nan"), device="cuda", dtype=torch.float32)
        for gi, b in enumerate(grp_ar):
            ar_sc[b] = trie.compute(r, [seq_ar[k] for k in b], layout, prove=False)
        dev_lp = dev_sc.cpu().numpy().reshape(800, 4, 50)
        ar_lp = ar_sc.cpu().numpy()[:400].reshape(100, 4, 50)
        bl_lp = ar_sc.cpu().numpy()[400:].reshape(3, 4, 50)
    assert np.isfinite(dev_lp).all() and np.isfinite(ar_lp).all()
    print(f"[929] scored trie {m} {mode} s={seed_i} {arm} {time.monotonic()-t0:.1f}s", flush=True)

    # 2) Free greedy generation on all 800 x 4 = 3,200 dev prompts
    msgs_all, routes_all = s834.src.questions(a, 3)
    out_gen = gen.greedy(r, msgs_all, cap=160, budget=32768)
    decoded = {}
    for k_m, msg in msgs_all.items():
        x_g = out_gen[k_m]
        ans = gen.check(tr, msg, x_g, 160)
        stop = (x_g["seq"][-1] == tr.eos_token_id)
        interior = x_g["seq"][:-1] if stop else x_g["seq"]
        plain = tr.decode(interior, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        decoded[k_m] = dict(text=plain, inputs=x_g["tokens"], outputs=len(x_g["seq"]),
                            digest=x_g["digest"], stopped=stop, special=(plain != ans))
    tr.check()

    np.savez_compressed(d / "logp.npz", dev=dev_lp, arch=ar_lp, blank=bl_lp)
    (d / "calls.json").write_text(json.dumps(dict(proposals=decoded, routes=routes_all), separators=(",", ":")) + "\n")
    seal = dict(
        model=m, mode=mode, seed=seed_i, arm=arm, job=slurm,
        gpu=torch.cuda.get_device_name(0),
        trainable_params=sum(p.numel() for p in r.params),
        param_digest=param_digest, init_norm=round(init_norm, 4), fin_norm=round(fin_norm, 4),
        code_sha=sha(Path(__file__)), pre_sha=sha(ROOT / "notes/929_pre.md"),
        logp_sha=sha(d / "logp.npz"), calls_sha=sha(d / "calls.json"),
        stage_bills=stage_bills, elapsed_sec=round(time.monotonic() - t0, 2),
    )
    (d / "sealed.json").write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    print(f"[929] SEALED {m} {mode} s={seed_i} {arm} in {seal['elapsed_sec']}s", flush=True)


def run_verify(job, m, mode, seed, arm):
    seed_i = int(seed)
    d = run_folder(m, mode, seed_i, arm, job)
    seal = load(d / "sealed.json")
    assert (seal["model"], seal["mode"], seal["seed"], seal["arm"], seal["job"]) == (m, mode, seed_i, arm, job)
    assert seal["logp_sha"] == sha(d / "logp.npz") and seal["calls_sha"] == sha(d / "calls.json")

    z = np.load(d / "logp.npz")
    dev_lp = z["dev"].astype(np.float64)    # (800, 4, 50)
    ar_lp = z["arch"].astype(np.float64)    # (100, 4, 50)
    bl_lp = z["blank"].astype(np.float64)   # (3, 4, 50)
    assert np.isfinite(dev_lp).all() and np.exp(dev_lp).sum(-1).max() <= 1.0002

    names = p916.src.menus.src.old.state(3)[0]
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    truth_map = syntax.tape()
    keys = sorted(truth_map)
    y_true = np.array([name_to_idx[truth_map[k]["action"]] for k in keys], dtype=np.int64)
    policies = design.assignments(arm)
    api_signs = np.array([policies[hx(nm)]["sign"] if hx(nm) in policies else 0 for nm in names], dtype=int)
    q_signs = api_signs[y_true]
    v_signs = np.array([1, -1, -1, 1])
    fam_mask = (q_signs[:, None] * v_signs[None, :]) > 0
    conf_mask = (q_signs[:, None] * v_signs[None, :]) < 0

    raw_d = load(d / "calls.json")
    props, routes = raw_d["proposals"], raw_d["routes"]
    joint = np.zeros((800, 4), dtype=float)
    meth = np.zeros((800, 4), dtype=float)
    for i, k in enumerate(keys):
        for vi, vw in enumerate(VIEWS):
            _, sc = syntax.check(props[routes[k][vw]], truth_map[k])
            joint[i, vi] = sc["joint"]
            meth[i, vi] = sc["method"]

    jf, jc = float(joint[fam_mask].mean()), float(joint[conf_mask].mean())
    mf, mc = float(meth[fam_mask].mean()), float(meth[conf_mask].mean())
    jd_fam = float(joint[q_signs == 1, 0].mean())
    jd_conf = float(joint[q_signs == -1, 0].mean())

    pred_raw = dev_lp.argmax(-1)
    u_arch = np.stack([cal916.fit_prior(ar_lp[:, vi, :])[0] for vi in range(4)], axis=0)
    pred_arch = (dev_lp + u_arch[None, :, :]).argmax(-1)
    u_blank = -bl_lp.mean(axis=0)
    pred_blank = (dev_lp + u_blank[None, :, :]).argmax(-1)

    def tstat(pred):
        ok = (pred == y_true[:, None]).astype(float)
        return (round(100.0 * float(ok[fam_mask].mean() - ok[conf_mask].mean()), 2),
                round(100.0 * float(ok.mean()), 2))

    # Signed interaction offset (nats)
    c_lp = dev_lp - dev_lp.mean(axis=-1, keepdims=True)
    paired_idx = np.where(api_signs != 0)[0]
    u_int = (-u_arch * v_signs[:, None]).mean(axis=0)
    signed_prior_offset = float(np.mean(u_int[paired_idx] * api_signs[paired_idx]))

    # 5-fold out-of-fold additive R^2 on the interaction contrast tensor delta_q = (c_D - c_F - c_R + c_L)/4
    delta_q = (c_lp * v_signs[None, :, None]).mean(axis=1)  # (800, 50)
    fold = np.arange(800) % 5
    preds_oof = np.zeros_like(delta_q)
    for f in range(5):
        mu_f = delta_q[fold != f].mean(axis=0)
        preds_oof[fold == f] = mu_f[None, :]
    r2_oof = 1.0 - float(np.sum((delta_q - preds_oof) ** 2) / max(np.sum((delta_q - delta_q.mean()) ** 2), 1e-12))

    # Top-2 hard-negative pairwise discrimination (familiar vs conflicting, restricted to same-sign hard rivals!)
    # Use Arch-PMD-adjusted mean log-scores to find top-2 hardest rivals per tool among same-sign tools
    adj_lp = dev_lp + u_arch[None, :, :]
    adj_mean = adj_lp.mean(axis=1)  # (800, 50)
    hn_fam, hn_conf = [], []
    for c_i in paired_idx:
        rows_c = np.where(y_true == c_i)[0]
        same_sign = [j for j in paired_idx if j != c_i and api_signs[j] == api_signs[c_i]]
        # Top-2 highest mean off-target scores among same-sign rivals
        rivals = sorted(same_sign, key=lambda j: -float(adj_mean[rows_c, j].mean()))[:2]
        for vi in range(4):
            is_fam = (api_signs[c_i] * v_signs[vi]) > 0
            for rv in rivals:
                win = (dev_lp[rows_c, vi, c_i] > dev_lp[rows_c, vi, rv]).astype(float)
                (hn_fam if is_fam else hn_conf).extend(win.tolist())

    tr_r = tstat(pred_raw)
    tr_a = tstat(pred_arch)
    tr_b = tstat(pred_blank)
    rec = dict(
        model=m, mode=mode, seed=seed_i, arm=arm,
        trainable_params=seal["trainable_params"],
        joint_fam=round(100.0 * jf, 2), joint_conf=round(100.0 * jc, 2),
        joint_gap=round(100.0 * (jf - jc), 2), joint_all=round(100.0 * float(joint.mean()), 2),
        joint_D_gap=round(100.0 * (jd_fam - jd_conf), 2),
        meth_gap=round(100.0 * (mf - mc), 2),
        trie_raw_gap=tr_r[0], trie_raw_all=tr_r[1],
        trie_arch_gap=tr_a[0], trie_arch_all=tr_a[1],
        trie_blank_gap=tr_b[0], trie_blank_all=tr_b[1],
        signed_prior_offset=round(signed_prior_offset, 4),
        additive_r2_oof=round(100.0 * r2_oof, 2),
        hard_neg_fam=round(100.0 * float(np.mean(hn_fam)), 2),
        hard_neg_conf=round(100.0 * float(np.mean(hn_conf)), 2),
        hard_neg_gap=round(100.0 * float(np.mean(hn_fam) - np.mean(hn_conf)), 2),
    )
    out_d = dest_dir(m, mode, seed_i, arm)
    out_d.mkdir(exist_ok=False, parents=True)
    p_sum = out_d / "summary.json"
    p_sum.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    (out_d / "checked.json").write_text(json.dumps(dict(
        gpu=job, cpu=os.environ["SLURM_JOB_ID"],
        sealed=sha(d / "sealed.json"), summary=sha(p_sum),
    ), indent=2, sort_keys=True) + "\n")
    print(f"[929-v] CERTIFIED {m} {mode:8s} s={seed_i} {arm}: joint_gap={rec['joint_gap']:+5.2f} (D:{rec['joint_D_gap']:+5.2f}) | "
          f"trie_raw={tr_r[0]:+5.2f} arch={tr_a[0]:+5.2f} (all={tr_a[1]:.2f}) | "
          f"off={signed_prior_offset:+.3f} R2={rec['additive_r2_oof']:.1f}% HN={rec['hard_neg_fam']:.2f}/{rec['hard_neg_conf']:.2f}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cmd, *rest = sys.argv[1:]
    if cmd == "train":
        run_train(*rest)
    elif cmd == "verify":
        run_verify(*rest)
    elif cmd == "pair":
        # Run X1 and Y1 sequentially for one (m, mode, seed)
        m, mode, seed = rest
        for arm in ("X1", "Y1"):
            run_train(m, mode, seed, arm)
    elif cmd == "verify_pair":
        job, m, mode, seed = rest
        for arm in ("X1", "Y1"):
            run_verify(job, m, mode, seed, arm)
    else:
        raise SystemExit("Usage: train|verify|pair|verify_pair ...")
