"""Stage 5 (GPU): train an identical small GPT on one arm's tokens.

GPT-2 architecture via HF GPT2LMHeadModel (so lm-evaluation-harness loads it directly), SDPA/flash attention,
bf16 autocast, torch.compile, fused AdamW, cosine LR. The data loader walks non-overlapping seq_len windows of
train.bin in a seeded random order: every model sees exactly `train.tokens` tokens, each at most once.
Checkpoints every `ckpt_every` steps and resumes automatically.

  CUDA_VISIBLE_DEVICES=0 python -m ptdq.train --config configs/default.yaml --arm a1_langid --seed 0
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .common import cli, write_json

MODELS = {
    "125m": dict(n_layer=12, n_head=12, n_embd=768),
    "350m": dict(n_layer=24, n_head=16, n_embd=1024),
    "tiny": dict(n_layer=4, n_head=4, n_embd=256),   # smoke tests
}


def main():
    def extra(ap):
        ap.add_argument("--arm", required=True)
        ap.add_argument("--seed", type=int, default=0)
        ap.add_argument("--max-steps", type=int, default=None, help="stop early (smoke test)")

    cfg, P, args = cli("Stage 5: train one arm", extra)
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

    tr = cfg["train"]
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"

    data_dir = P.arms / args.arm
    meta = json.loads((data_dir / "meta.json").read_text())
    if not meta["complete"]:
        print(f"[train] WARNING: arm {args.arm} is short of the token budget ({meta['train_tokens']:,} tokens)")
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    L, mb = tr["seq_len"], tr["micro_batch"]
    accum = max(1, tr["batch_tokens"] // (L * mb))
    n_chunks = (len(train_data) - 1) // L
    total_steps = min(tr["tokens"], len(train_data) - 1) // (L * mb * accum)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    order = np.random.default_rng(1000 + args.seed).permutation(n_chunks)

    out = P.runs / f"{args.arm}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    mcfg = GPT2Config(vocab_size=50304, attn_implementation="sdpa", n_positions=L, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
                      bos_token_id=50256, eos_token_id=50256, **MODELS[tr["model"]])
    model = GPT2LMHeadModel(mcfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters()) - model.transformer.wpe.weight.numel()
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tr["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=tr["lr"], betas=(0.9, 0.95), eps=1e-8, fused=True)
    step = 0
    ck = out / "ckpt.pt"
    if ck.exists():
        s = torch.load(ck, map_location=dev)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        step = s["step"]
        print(f"[train] resumed from step {step}")
    cmodel = torch.compile(model)

    def lr_at(i):
        if i < tr["warmup_steps"]:
            return tr["lr"] * (i + 1) / tr["warmup_steps"]
        r = (i - tr["warmup_steps"]) / max(1, total_steps - tr["warmup_steps"])
        return tr["min_lr"] + 0.5 * (1 + math.cos(math.pi * min(r, 1.0))) * (tr["lr"] - tr["min_lr"])

    def batch(chunk_ids, data):
        x = np.stack([data[c * L:c * L + L + 1] for c in chunk_ids]).astype(np.int64)
        t = torch.from_numpy(x).pin_memory().to(dev, non_blocking=True)
        return t[:, :-1], t[:, 1:]

    @torch.no_grad()
    def evaluate(n_batches=20):
        cmodel.eval()
        nv = (len(val_data) - 1) // L
        ids = np.arange(nv)[: n_batches * mb]
        losses = []
        for i in range(0, len(ids), mb):
            x, y = batch(ids[i:i + mb], val_data)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = cmodel(input_ids=x).logits
            losses.append(torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)),
                                                            y.reshape(-1)).item())
        cmodel.train()
        return float(np.mean(losses))

    log = open(out / "log.jsonl", "a")
    print(f"[train] {args.arm} seed={args.seed} model={tr['model']} ({n_params/1e6:.0f}M params) "
          f"steps={total_steps} accum={accum} batch={L*mb*accum:,} tok  train.bin={len(train_data):,} tok")
    t0, tok_seen = time.time(), 0
    cmodel.train()
    while step < total_steps:
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        base = step * accum * mb
        loss_acc = 0.0
        for a in range(accum):
            x, y = batch(order[base + a * mb: base + (a + 1) * mb], train_data)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = cmodel(input_ids=x).logits
                loss = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1))
            (loss / accum).backward()
            loss_acc += loss.item() / accum
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tok_seen += L * mb * accum
        rec = {"step": step, "loss": round(loss_acc, 4), "lr": lr, "gnorm": round(gn, 3)}
        if step % 10 == 0 or step == total_steps:
            torch.cuda.synchronize()
            el = time.time() - t0
            rec["tok_per_s"] = int(tok_seen / el)
            eta = (total_steps - step) * el / max(tok_seen // (L * mb * accum), 1)
            print(f"[train] {args.arm} step {step}/{total_steps} loss {loss_acc:.3f} lr {lr:.2e} "
                  f"{rec['tok_per_s']/1e3:.0f}k tok/s eta {eta/3600:.1f}h", flush=True)
        if step % tr["ckpt_every"] == 0 or step == total_steps:
            rec["val_loss"] = round(evaluate(), 4)
            print(f"[train] {args.arm} step {step} val_loss {rec['val_loss']:.4f}", flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, ck)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    hf = out / "hf"
    model.save_pretrained(hf, safe_serialization=True)
    GPT2TokenizerFast.from_pretrained("openai-community/gpt2").save_pretrained(hf)
    write_json(out / "done.json", {"arm": args.arm, "seed": args.seed, "steps": step,
                                   "tokens": step * L * mb * accum, "final_val_loss": evaluate(),
                                   "params": n_params, "hours": round((time.time() - t0) / 3600, 2)})
    ck.unlink(missing_ok=True)  # optimizer state is 1.5 GB/run and disk is small; the HF export is kept
    print(f"[train] done -> {hf}")


if __name__ == "__main__":
    main()
