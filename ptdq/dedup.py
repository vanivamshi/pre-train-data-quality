"""Stage 2: global exact + MinHash-LSH fuzzy dedup over all heuristic-passing docs.

Input : shards/*.parquet (doc_id, heur_pass, ehash) and sigs/*.npy
Output: dedup/dedup.parquet  doc_id, exact_dup, fuzzy_dup, cluster  (one row per heuristic-passing doc)
        dedup/clusters_examples.jsonl  a few large duplicate clusters for the write-up
        dedup/summary.json
The earliest doc (lowest shard/row index) of each exact-hash group / LSH connected component is kept.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .common import cli, write_json
from .minhash import clusters, keep_first_per_cluster, lsh_edges


def main():
    cfg, P, _ = cli("Stage 2: exact + MinHash-LSH dedup")
    t0 = time.time()
    shard_files = sorted(P.shards.glob("*.parquet"))
    ids, ehash, sigs = [], [], []
    for f in shard_files:
        t = pq.read_table(f, columns=["doc_id", "heur_pass", "ehash"], filters=[("heur_pass", "==", True)])
        s = np.load(P.sigs / f.name.replace(".parquet", ".npy"))
        assert len(s) == t.num_rows, f"signature/row mismatch in {f.name}"
        ids.append(t["doc_id"].to_numpy(zero_copy_only=False))
        ehash.append(t["ehash"].to_numpy())
        sigs.append(s)
    ids, ehash, sigs = np.concatenate(ids), np.concatenate(ehash), np.concatenate(sigs)
    n = len(ids)
    print(f"[dedup] loaded {n:,} heuristic-passing docs from {len(shard_files)} shards ({time.time()-t0:.0f}s)")

    # exact: keep the first occurrence of each normalized-text hash
    _, first = np.unique(ehash, return_index=True)
    exact_keep = np.zeros(n, dtype=bool)
    exact_keep[first] = True
    print(f"[dedup] exact: removed {(~exact_keep).sum():,} ({(~exact_keep).mean():.2%})")

    # fuzzy: LSH over exact-unique docs
    m = cfg["minhash"]
    sub = np.flatnonzero(exact_keep)
    edges = lsh_edges(sigs[sub], m["bands"], m["rows"])
    labels = clusters(len(sub), edges)
    fkeep = keep_first_per_cluster(labels)
    fuzzy_dup = np.zeros(n, dtype=bool)
    fuzzy_dup[sub[~fkeep]] = True
    cluster = np.full(n, -1, dtype=np.int64)
    cluster[sub] = labels
    print(f"[dedup] fuzzy: {len(edges):,} candidate edges, removed {fuzzy_dup.sum():,} "
          f"({fuzzy_dup.sum()/max(len(sub),1):.2%} of exact-unique) ({time.time()-t0:.0f}s)")

    pq.write_table(pa.table({"doc_id": ids, "exact_dup": ~exact_keep, "fuzzy_dup": fuzzy_dup, "cluster": cluster}),
                   P.dedup / "dedup.parquet", compression="zstd")

    # examples: a few of the largest clusters (url + snippet of up to 3 members)
    sizes = np.bincount(labels)
    big = np.argsort(-sizes)[:8]
    want = {}
    for c in big:
        if sizes[c] < 2:
            continue
        for j in sub[labels == c][:3]:
            want[ids[j]] = int(sizes[c])
    rows = []
    for f in shard_files:
        t = pq.read_table(f, columns=["doc_id", "url", "text"], filters=[("heur_pass", "==", True)])
        for d, u, x in zip(*(t[c].to_pylist() for c in ("doc_id", "url", "text"))):
            if d in want:
                rows.append({"cluster_size": want[d], "doc_id": d, "url": u, "text": (x or "")[:600]})
        if len(rows) >= len(want):
            break
    with open(P.dedup / "clusters_examples.jsonl", "w") as fh:
        for r in sorted(rows, key=lambda r: -r["cluster_size"]):
            fh.write(json.dumps(r) + "\n")
    write_json(P.dedup / "summary.json", {
        "heur_pass_docs": int(n), "exact_dups": int((~exact_keep).sum()), "fuzzy_dups": int(fuzzy_dup.sum()),
        "lsh_edges": int(len(edges)), "largest_cluster": int(sizes.max()) if len(sizes) else 0,
        "bands": m["bands"], "rows": m["rows"], "num_perm": m["num_perm"], "seconds": round(time.time() - t0, 1),
    })
    print(f"[dedup] done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
