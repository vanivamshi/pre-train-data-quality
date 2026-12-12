"""Stage 3b (GPU): FineWeb-Edu-style educational-quality classifier (Penedo et al. 2024).

FineWeb-Edu annotated 450k web pages with Llama-3-70B "educational value" scores (0-5) and trained a regression
head on a frozen Snowflake-arctic-embed-m encoder. We reproduce that recipe:

  train : embed `n_train` annotated pages with the frozen encoder on GPU (CLS token, bf16), then fit an MLP
          regression head (MSE) on the embeddings. Reports val MSE and binary F1 at score >= 3.
  score : Ray Data, one GPU actor per device: encoder + head over every doc that survived dedup.
"""
from __future__ import annotations

import shutil
import time

import numpy as np

from .common import Paths, cli, write_json


def _load_encoder(name: str, device: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    enc = AutoModel.from_pretrained(name, torch_dtype=torch.bfloat16, add_pooling_layer=False).to(device).eval()
    return tok, enc


def _embed(texts, tok, enc, max_len, bs, device):
    import torch

    out = []
    # sort by length so batches pad little; restore order after
    order = np.argsort([len(t) for t in texts])
    with torch.inference_mode():
        for i in range(0, len(texts), bs):
            chunk = [texts[j] for j in order[i:i + bs]]
            b = tok(chunk, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
            h = enc(**b).last_hidden_state[:, 0]
            out.append(h.float().cpu().numpy())
    emb = np.concatenate(out) if out else np.zeros((0, enc.config.hidden_size), dtype=np.float32)
    res = np.empty_like(emb)
    res[order] = emb
    return res


def _head(dim):
    import torch.nn as nn

    return nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))


def train(cfg: dict, P: Paths) -> None:
    import torch
    from datasets import load_dataset
    from sklearn.metrics import f1_score

    q = cfg["quality"]["edu"]
    t0 = time.time()
    ds = load_dataset(q["annotations"], split="train").shuffle(seed=cfg["seed"])
    ds = ds.select(range(min(q["n_train"], len(ds))))
    texts, y = list(ds["text"]), np.array([float(s) for s in ds["score"]], dtype=np.float32)
    print(f"[edu] {len(texts):,} annotated docs; score dist {np.bincount(y.astype(int), minlength=6)}")

    # embed on all GPUs in parallel (two halves) via Ray
    import ray

    ray.init(ignore_reinit_error=True, include_dashboard=False)
    n_gpu = max(1, int(ray.cluster_resources().get("GPU", 0)))

    @ray.remote(num_gpus=1)
    def embed_part(part):
        tok, enc = _load_encoder(q["base_model"], "cuda")
        return _embed(part, tok, enc, q["max_len"], q["batch_size"], "cuda")

    parts = np.array_split(np.arange(len(texts)), n_gpu)
    X = np.concatenate(ray.get([embed_part.remote([texts[i] for i in p]) for p in parts]))
    print(f"[edu] embedded {X.shape} on {n_gpu} GPU(s) ({time.time()-t0:.0f}s)")

    n_val = len(X) // 10
    Xt, yt = torch.tensor(X[n_val:]).cuda(), torch.tensor(y[n_val:]).cuda()
    Xv, yv = torch.tensor(X[:n_val]).cuda(), y[:n_val]
    head = _head(X.shape[1]).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.01)
    best, best_state = 1e9, None
    for ep in range(20):
        head.train()
        perm = torch.randperm(len(Xt), device="cuda")
        for i in range(0, len(Xt), 512):
            idx = perm[i:i + 512]
            loss = torch.nn.functional.mse_loss(head(Xt[idx]).squeeze(-1), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            pv = head(Xv).squeeze(-1).cpu().numpy()
        mse = float(((pv - yv) ** 2).mean())
        if mse < best:
            best, best_state = mse, {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    with torch.no_grad():
        pv = head(Xv).squeeze(-1).cpu().numpy()
    from scipy.stats import spearmanr

    f1 = f1_score(yv >= 3, pv >= 3) if (yv >= 3).any() else float("nan")
    rho = float(spearmanr(yv, pv).statistic)
    out = P.models / f"quality_edu_head_{P.data.name}.pt"
    torch.save({"state": head.state_dict(), "dim": X.shape[1], "base_model": q["base_model"]}, out)
    write_json(P.quality / "edu_train.json", {"n": len(X), "val_mse": best, "val_f1_at_3": f1, "val_spearman": rho,
                                              "seconds": round(time.time() - t0, 1), "model": str(out)})
    print(f"[edu] val MSE {best:.3f}, F1(score>=3) {f1:.3f}, Spearman {rho:.3f}; saved {out}")


def deduped_ids(P: Paths) -> set:
    import pyarrow.parquet as pq

    t = pq.read_table(P.dedup / "dedup.parquet")
    m = ~(t["exact_dup"].to_numpy() | t["fuzzy_dup"].to_numpy())
    return set(t["doc_id"].filter(m).to_pylist())


class EduScorer:
    """GPU actor. Scores only docs that survived dedup (the keep-set is loaded once per actor)."""

    def __init__(self, cfg: dict, head_path: str):
        import torch

        self.keep = deduped_ids(Paths(cfg))

        q = cfg["quality"]["edu"]
        self.q = q
        self.tok, self.enc = _load_encoder(q["base_model"], "cuda")
        ck = torch.load(head_path, map_location="cuda")
        self.head = _head(ck["dim"]).cuda().eval()
        self.head.load_state_dict(ck["state"])

    def __call__(self, batch: dict) -> dict:
        import torch

        m = np.array([d in self.keep for d in batch["doc_id"]], dtype=bool)
        batch = {"doc_id": batch["doc_id"][m], "text": batch["text"][m]}
        X = _embed(list(batch["text"]), self.tok, self.enc, self.q["max_len"], self.q["batch_size"], "cuda")
        with torch.no_grad():
            s = self.head(torch.tensor(X).cuda()).squeeze(-1).float().cpu().numpy()
        return {"doc_id": batch["doc_id"], "score_edu": s.astype(np.float32)}


def score(cfg: dict, P: Paths) -> None:
    import ray

    head = P.models / f"quality_edu_head_{P.data.name}.pt"
    ray.init(ignore_reinit_error=True, include_dashboard=False)
    n_gpu = max(1, int(ray.cluster_resources().get("GPU", 0)))
    n_keep = len(deduped_ids(P))
    t0 = time.time()
    files = [str(f) for f in sorted(P.shards.glob("*.parquet"))]
    ds = ray.data.read_parquet(files, columns=["doc_id", "text", "heur_pass"]).filter(expr="heur_pass")
    ds = ds.map_batches(EduScorer, fn_constructor_args=(cfg, str(head)), batch_size=4096, num_gpus=1,
                        concurrency=n_gpu, batch_format="numpy")
    out = P.quality / "score_edu"
    shutil.rmtree(out, ignore_errors=True)
    ds.write_parquet(str(out))
    print(f"[edu] scored {n_keep:,} docs on {n_gpu} GPU(s) -> {out} ({time.time()-t0:.0f}s)")


def main():
    cfg, P, args = cli("Stage 3b: FineWeb-Edu style classifier (GPU)",
                       lambda ap: ap.add_argument("cmd", choices=["train", "score"]))
    {"train": train, "score": score}[args.cmd](cfg, P)


if __name__ == "__main__":
    main()
