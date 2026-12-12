"""Stage 1 (Ray Data, one task per crawl file): download -> extract text -> language ID -> heuristic filters ->
exact hash + MinHash signature -> token counts.  Writes, per crawl file i:

  shards/i.parquet   one row per English doc: url, lang_score, u (uniform [0,1) per doc), n_tok_raw,
                     heur_pass, reason, text (filtered text, iff heur_pass), text_raw (iff u < baseline frac),
                     n_tok, ehash
  sigs/i.npy         (n_heur_pass, num_perm) uint32 MinHash signatures, row order = heur_pass rows
  stats/i.json       funnel counts for this file
  examples/i.jsonl   a few rejected docs per rule (for the write-up)

Raw files are streamed through tmp_dir and deleted, so disk use stays ~ the size of the outputs.
Re-running skips files whose stats json already exists (resumable).
"""
from __future__ import annotations

import gzip
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .common import Paths, cli, download, lid_model_path, one_line, write_json

CC = "https://data.commoncrawl.org/"
EX_PER_REASON = 3


def file_list(cfg: dict, paths: Paths) -> list[str]:
    d = cfg["download"]
    kind = "wet" if d["source"] == "wet" else "warc"
    lst = paths.data / f"{d['crawl']}.{kind}.paths"
    if not lst.exists():
        gz = paths.tmp / f"{d['crawl']}.{kind}.paths.gz"
        download(f"{CC}crawl-data/{d['crawl']}/{kind}.paths.gz", gz)
        lst.write_text(gzip.open(gz, "rt").read())
        gz.unlink()
    allp = lst.read_text().split()
    rng = random.Random(cfg["seed"])
    return sorted(rng.sample(allp, min(d["n_files"], len(allp))))  # random files across all segments


def iter_docs(path: Path, source: str):
    """Yield (url, text) from a WET file or, for source=warc, trafilatura-extracted HTML responses."""
    from warcio.archiveiterator import ArchiveIterator

    with open(path, "rb") as f:
        for rec in ArchiveIterator(f):
            if source == "wet":
                if rec.rec_type != "conversion":
                    continue
                url = rec.rec_headers.get_header("WARC-Target-URI")
                yield url, rec.content_stream().read().decode("utf-8", "replace")
            else:
                if rec.rec_type != "response":
                    continue
                ctype = (rec.http_headers.get_header("Content-Type") or "") if rec.http_headers else ""
                if "html" not in ctype:
                    continue
                import trafilatura

                html = rec.content_stream().read()
                try:
                    txt = trafilatura.extract(html, favor_precision=True, include_comments=False,
                                              include_tables=False, deduplicate=False)
                except Exception:  # noqa: BLE001
                    txt = None
                yield rec.rec_headers.get_header("WARC-Target-URI"), txt or ""


class FileProcessor:
    """Ray Data callable class: loads fastText LID + tokenizer once per actor."""

    def __init__(self, cfg: dict):
        import fasttext
        import tiktoken

        from .minhash import MinHasher

        fasttext.FastText.eprint = lambda *a, **k: None
        self.cfg = cfg
        self.paths = Paths(cfg)
        self.lid = fasttext.load_model(str(lid_model_path(self.paths, cfg)))
        self.enc = tiktoken.get_encoding(cfg["tokenizer"])
        m = cfg["minhash"]
        self.mh = MinHasher(m["num_perm"], m["ngram"], seed=cfg["seed"])

    def __call__(self, row: dict) -> dict:
        i, rel = row["idx"], row["path"]
        P = self.paths
        stats_p = P.stats / f"{i:05d}.json"
        if stats_p.exists():
            return {"idx": i, "stats": stats_p.read_text()}
        t0 = time.time()
        local = P.tmp / f"{i:05d}.{Path(rel).name}"
        try:
            download(CC + rel, local, retries=self.cfg["download"]["max_retries"])
        except RuntimeError as e:  # persistent 503s: skip now, a re-run retries this file
            return {"idx": i, "stats": json.dumps({"failed": str(e)})}
        t_dl = time.time() - t0
        try:
            stats = self._process(i, rel, local)
        finally:
            local.unlink(missing_ok=True)
        stats["sec_download"] = round(t_dl, 1)
        stats["sec_total"] = round(time.time() - t0, 1)
        write_json(stats_p, stats)
        return {"idx": i, "stats": json.dumps(stats)}

    def _process(self, i: int, rel: str, local: Path) -> dict:
        import pyarrow as pa
        import pyarrow.parquet as pq

        from .minhash import exact_hash
        from .text_filters import apply_filters

        cfg, P = self.cfg, self.paths
        lang, thr = cfg["langid"]["lang"], cfg["langid"]["threshold"]
        base_frac = cfg["baseline_sample_frac"]
        rng = np.random.default_rng(cfg["seed"] * 100_003 + i)
        rows, sigs, examples, raws = [], [], [], []
        reasons, ex_count = Counter(), Counter()
        n_rec = n_chars_all = 0
        for url, text in iter_docs(local, cfg["download"]["source"]):
            n_rec += 1
            n_chars_all += len(text)
            if not text.strip():
                reasons["empty"] += 1
                continue
            labels, probs = self.lid.predict(one_line(text)[:20000], k=1)
            l, p = labels[0].replace("__label__", ""), float(probs[0])
            if l != lang or p < thr:
                reasons["langid"] += 1
                if ex_count["langid"] < EX_PER_REASON and rng.random() < 0.01:
                    ex_count["langid"] += 1
                    examples.append({"reason": f"langid:{l}:{p:.2f}", "url": url, "text": text[:1500]})
                continue
            kept, reason = apply_filters(text, cfg)
            u = float(rng.random())
            if reason:
                reasons[reason] += 1
                if ex_count[reason] < EX_PER_REASON and rng.random() < 0.05:
                    ex_count[reason] += 1
                    examples.append({"reason": reason, "url": url, "text": text[:1500]})
            rows.append({
                "doc_id": f"{i:05d}-{n_rec:06d}", "url": url, "lang_score": p, "u": u,
                "heur_pass": reason is None, "reason": reason or "",
                "text": kept, "text_raw": text if u < base_frac else None,
            })
            raws.append(text)
            if kept is not None:
                sigs.append(self.mh.signature(kept))
        # token counts (batched for speed)
        raw_tok = self.enc.encode_ordinary_batch(raws, num_threads=1)
        kept_tok = self.enc.encode_ordinary_batch([r["text"] or "" for r in rows], num_threads=1)
        for r, a, b in zip(rows, raw_tok, kept_tok):
            r["n_tok_raw"] = len(a)
            r["n_tok"] = len(b)
            r["ehash"] = exact_hash(r["text"]) if r["text"] is not None else 0
        del raws, raw_tok, kept_tok
        tbl = pa.Table.from_pylist(rows, schema=SCHEMA) if rows else SCHEMA.empty_table()
        pq.write_table(tbl, P.shards / f"{i:05d}.parquet", compression="zstd", compression_level=6)
        np.save(P.sigs / f"{i:05d}.npy", np.stack(sigs) if sigs else
                np.zeros((0, cfg["minhash"]["num_perm"]), dtype=np.uint32))
        with open(P.examples / f"{i:05d}.jsonl", "w") as f:
            for e in examples:
                f.write(json.dumps(e) + "\n")
        n_en = len(rows)
        return {
            "idx": i, "path": rel, "records": n_rec, "chars_all": n_chars_all,
            "english": n_en, "heur_pass": sum(r["heur_pass"] for r in rows),
            "reasons": dict(reasons),
            "tok_english": int(sum(r["n_tok_raw"] for r in rows)),
            "tok_heur_pass": int(sum(r["n_tok"] for r in rows if r["heur_pass"])),
        }


def _schema():
    import pyarrow as pa

    return pa.schema([
        ("doc_id", pa.string()), ("url", pa.string()), ("lang_score", pa.float32()), ("u", pa.float32()),
        ("heur_pass", pa.bool_()), ("reason", pa.string()), ("text", pa.string()), ("text_raw", pa.string()),
        ("n_tok_raw", pa.int32()), ("n_tok", pa.int32()), ("ehash", pa.int64()),
    ])


SCHEMA = _schema()


def main():
    cfg, P, args = cli("Stage 1: download + langid + heuristics + MinHash signatures (Ray Data)",
                       lambda ap: ap.add_argument("--limit", type=int, default=None))
    import ray

    P.tmp.mkdir(parents=True, exist_ok=True)
    files = file_list(cfg, P)
    if args.limit:
        files = files[: args.limit]
    lid_model_path(P, cfg)  # fetch once before fanning out
    ray.init(ignore_reinit_error=True, include_dashboard=False)
    cpus = int(ray.cluster_resources()["CPU"])  # respects the container's cgroup quota (27 here, not nproc)
    conc = min(cfg["download"]["concurrency"], len(files), cpus)
    print(f"[extract] {len(files)} files from {cfg['download']['crawl']} with {conc} workers -> {P.data}")
    ds = ray.data.from_items([{"idx": i, "path": p} for i, p in enumerate(files)], override_num_blocks=len(files))
    ds = ds.map(FileProcessor, fn_constructor_args=(cfg,), concurrency=conc, num_cpus=1)
    t0, done, failed = time.time(), 0, 0
    tot = Counter()
    for row in ds.iter_rows():
        s = json.loads(row["stats"])
        done += 1
        if "failed" in s:
            failed += 1
            print(f"[extract] WARN {s['failed'][:200]}", flush=True)
            continue
        tot.update({k: s[k] for k in ("records", "english", "heur_pass", "tok_heur_pass")})
        if done % 10 == 0 or done == len(files):
            el = time.time() - t0
            print(f"[extract] {done}/{len(files)} files  {el/60:.1f} min  records={tot['records']:,} "
                  f"en={tot['english']:,} heur_pass={tot['heur_pass']:,} tok={tot['tok_heur_pass']/1e9:.2f}B",
                  flush=True)
    print(f"[extract] done ({failed} files failed to download; re-run to retry them)")


if __name__ == "__main__":
    main()
