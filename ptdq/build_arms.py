"""Stage 4: build the token sets for each ablation arm (identical token budgets).

Arm selections (all over the same crawl files):
  baseline          English (lang score >= 0.65) docs, raw WET text, uniform sample (u < baseline_sample_frac)
  heuristics        + Gopher / C4 / FineWeb filters (cleaned text)
  dedup             + exact and MinHash-LSH dedup
  quality_fasttext  + top keep_frac by DCLM-style fastText score
  quality_edu       + top keep_frac by FineWeb-Edu-style classifier score

Shards are visited in one shared random order; each arm is filled until it has val_tokens + tokens, so every
model sees exactly `train.tokens` unique tokens (one epoch, no repetition). Output (GPT-2 BPE, uint16, docs
separated by <|endoftext|>):  {arms_dir}/{arm}/train.bin, val.bin, meta.json
"""
from __future__ import annotations

import random
import shutil
import time
from collections import defaultdict

import numpy as np

from .common import Paths, cli, write_json


def selections(cfg: dict, P: Paths, wanted: set[str]) -> tuple[dict, dict]:
    """Return {select_name: {shard_id: set(doc_ids)} or None (=use row predicate)}, plus info."""
    import pyarrow.parquet as pq

    sel, info = {}, {}
    if wanted & {"dedup", "quality_fasttext", "quality_edu"}:
        d = pq.read_table(P.dedup / "dedup.parquet")
        keep = d.filter(~(d["exact_dup"].to_numpy() | d["fuzzy_dup"].to_numpy()))["doc_id"].to_numpy(
            zero_copy_only=False)
        dedup_ids = set(keep.tolist())
        if "dedup" in wanted:
            sel["dedup"] = dedup_ids
        for name, col, sub in (("quality_fasttext", "score_ft", "score_ft"), ("quality_edu", "score_edu",
                                                                                "score_edu")):
            if name not in wanted:
                continue
            s = pq.read_table(P.quality / sub).to_pandas()
            s = s[s.doc_id.isin(dedup_ids)]
            thr = float(np.quantile(s[col].to_numpy(), 1 - cfg["quality"]["keep_frac"]))
            sel[name] = set(s.doc_id[s[col] >= thr])
            info[name] = {"threshold": thr, "pool_docs": int(len(s)), "kept_docs": len(sel[name])}
    # group by shard id (doc_id = "SSSSS-RRRRRR")
    grouped = {}
    for name, ids in sel.items():
        g = defaultdict(list)
        for x in ids:
            g[x[:5]].append(x)
        grouped[name] = g
    return grouped, info


def tokenize_shard(shard_path: str, jobs: dict, tokenizer: str, out_dir: str) -> dict:
    """jobs: {arm_name: (select, doc_ids or None)} -> writes {out_dir}/{arm}/parts/{shard}.npy"""
    import pyarrow.parquet as pq
    import tiktoken

    enc = tiktoken.get_encoding(tokenizer)
    eot = enc.eot_token
    t = pq.read_table(shard_path, columns=["doc_id", "heur_pass", "text", "text_raw"])
    doc_id = t["doc_id"].to_pylist()
    res = {}
    for arm, (select, ids) in jobs.items():
        if select == "baseline":
            texts = [x for x in t["text_raw"].to_pylist() if x is not None]
        elif select == "heuristics":
            texts = [x for x, h in zip(t["text"].to_pylist(), t["heur_pass"].to_pylist()) if h]
        else:
            ids = set(ids)
            texts = [x for x, d in zip(t["text"].to_pylist(), doc_id) if d in ids]
        toks = enc.encode_ordinary_batch(texts, num_threads=1)
        arr = np.fromiter((tok for doc in toks for tok in (*doc, eot)), dtype=np.uint16,
                          count=sum(len(d) + 1 for d in toks))
        shard = shard_path.rsplit("/", 1)[-1].replace(".parquet", "")
        np.save(f"{out_dir}/{arm}/parts/{shard}.npy", arr)
        res[arm] = {"tokens": int(len(arr)), "docs": len(texts)}
    return res


def main():
    cfg, P, args = cli("Stage 4: build per-arm token sets",
                       lambda ap: ap.add_argument("--arms", nargs="*", default=None, help="subset of arm names"))
    import ray

    arms = [a for a in cfg["arms"] if args.arms is None or a["name"] in args.arms]
    tr = cfg["train"]
    need = tr["tokens"] + tr["val_tokens"]
    sel, info = selections(cfg, P, {a["select"] for a in arms})
    for a in arms:
        d = P.arms / a["name"]
        shutil.rmtree(d, ignore_errors=True)
        (d / "parts").mkdir(parents=True)

    shards = sorted(P.shards.glob("*.parquet"))
    random.Random(cfg["seed"]).shuffle(shards)
    ray.init(ignore_reinit_error=True, include_dashboard=False)
    remote = ray.remote(num_cpus=1)(tokenize_shard)
    have = {a["name"]: 0 for a in arms}
    docs = {a["name"]: 0 for a in arms}
    used = {a["name"]: [] for a in arms}
    pending, it, t0 = {}, iter(shards), time.time()
    max_inflight = int(ray.cluster_resources()["CPU"])

    def submit():
        for sp in it:
            open_arms = {a["name"]: (a["select"], sel[a["select"]].get(sp.stem, []) if a["select"] in sel else None)
                         for a in arms if have[a["name"]] < need}
            if not open_arms:
                return
            pending[remote.remote(str(sp), open_arms, cfg["tokenizer"], str(P.arms))] = sp.stem
            if len(pending) >= max_inflight:
                return

    submit()
    while pending:
        done, _ = ray.wait(list(pending), num_returns=1)
        stem = pending.pop(done[0])
        for arm, r in ray.get(done[0]).items():
            if have[arm] >= need:       # overshoot from in-flight tasks: discard
                (P.arms / arm / "parts" / f"{stem}.npy").unlink(missing_ok=True)
                continue
            have[arm] += r["tokens"]
            docs[arm] += r["docs"]
            used[arm].append(stem)
        submit()
    print(f"[arms] tokenized in {time.time()-t0:.0f}s: " + ", ".join(f"{k}={v/1e9:.2f}B" for k, v in have.items()))

    short = {k: v for k, v in have.items() if v < need}
    for a in arms:
        name = a["name"]
        d = P.arms / name
        if name in short:
            print(f"[arms] WARNING {name}: only {have[name]/1e9:.3f}B tokens available, need {need/1e9:.3f}B. "
                  f"Increase download.n_files, lower train.tokens, or raise quality.keep_frac.")
        # concatenate in completion order: first val_tokens -> val.bin, next `tokens` -> train.bin
        val = np.memmap(d / "val.bin", dtype=np.uint16, mode="w+", shape=(tr["val_tokens"],))
        n_train = min(tr["tokens"], max(have[name] - tr["val_tokens"], 0))
        train = np.memmap(d / "train.bin", dtype=np.uint16, mode="w+", shape=(max(n_train, 1),))
        vpos = tpos = 0
        for stem in used[name]:
            p = d / "parts" / f"{stem}.npy"
            x = np.load(p)
            if vpos < tr["val_tokens"]:
                k = min(len(x), tr["val_tokens"] - vpos)
                val[vpos:vpos + k] = x[:k]
                vpos += k
                x = x[k:]
            if tpos < n_train and len(x):
                k = min(len(x), n_train - tpos)
                train[tpos:tpos + k] = x[:k]
                tpos += k
            p.unlink()
        val.flush()
        train.flush()
        (d / "parts").rmdir()
        meta = {"arm": name, "select": a["select"], "train_tokens": int(tpos), "val_tokens": int(vpos),
                "docs_tokenized": docs[name], "shards_used": len(used[name]), "complete": name not in short,
                **info.get(a["select"], {})}
        write_json(d / "meta.json", meta)
        print(f"[arms] {name}: train={tpos/1e9:.3f}B val={vpos/1e6:.1f}M from {len(used[name])} shards")


if __name__ == "__main__":
    main()
