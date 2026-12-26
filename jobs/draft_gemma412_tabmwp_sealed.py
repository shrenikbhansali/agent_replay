#!/usr/bin/env python3
"""Draft Gemma 4 12B on TabMWP sealed_test using the verified .bench/ax1158 transformers-5.15 overlay."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / ".bench/ax1158"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    sys.path.insert(0, str(REPO / "src"))
    import exp1319_e91_tabmwp_v2 as e91

    e91._guard_sealed("sealed_test", allow_sealed=True)
    e91.WORK_DIR.mkdir(parents=True, exist_ok=True)
    out_p = e91.WORK_DIR / "draft_gemma412_sealed_test.json"
    if out_p.exists():
        d = e91.load_json(out_p)
        print(f"[E9.1v2 draft gemma412] Already exists {out_p} n={len(d)} acc={100*np.mean([x['ok'] for x in d]):.2f}%", flush=True)
        return

    with tempfile.TemporaryDirectory() as tmp:
        lines = (PKG / "SHA256SUMS").read_text().splitlines()
        assert len(lines) == 8
        for line in lines:
            digest, fn = line.split()
            assert Path(fn).name == fn and _sha(PKG / fn) == digest
            with zipfile.ZipFile(PKG / fn) as z:
                z.extractall(tmp)
        sys.path.insert(0, tmp)

        import torch
        from transformers import AutoTokenizer, Gemma4UnifiedForConditionalGeneration

        torch.backends.cuda.enable_cudnn_sdp(False)
        t0 = time.time()
        items = e91._load_split_items("sealed_test", allow_sealed=True)
        mpath = e91.model_path("gemma412")
        tok = AutoTokenizer.from_pretrained(str(mpath), local_files_only=True, trust_remote_code=False)
        assert tok.convert_tokens_to_ids("<turn|>") == 106
        tok.eos_token = "<turn|>"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
            str(mpath),
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            use_safetensors=True,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
        model.eval()

        prompts = [
            tok.apply_chat_template(
                e91._render_unaided(it),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for it in items
        ]
        gens = []
        bs = 16
        with torch.no_grad():
            for s in range(0, len(prompts), bs):
                enc = tok(
                    prompts[s : s + bs],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1280,
                    add_special_tokens=False,
                ).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out = model.generate(
                    **enc,
                    max_new_tokens=256,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                for bi in range(out.shape[0]):
                    gens.append(tok.decode(out[bi, in_l:], skip_special_tokens=True).strip())
                if (s // bs) % 15 == 0:
                    print(f"  [E9.1v2 draft gemma412/sealed_test] {min(s+bs, len(prompts))}/{len(prompts)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

        rows = [
            {
                "id": it["id"],
                "text": g,
                "pred_num": e91.parse_number(g),
                "ok": bool(e91.num_matches(g, it["gold"])),
                "char_len": len(g),
            }
            for it, g in zip(items, gens)
        ]
        e91.save_json(out_p, rows, privacy_check=False, overwrite=True)
        print(f"[E9.1v2 draft] DONE gemma412/sealed_test n={len(rows)} acc={100*np.mean([x['ok'] for x in rows]):.2f}% wall={(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
