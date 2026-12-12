"""Stage 3a: DCLM-style fastText quality classifier (Li et al. 2024, "DataComp-LM").

Positives : OpenHermes-2.5 conversations + ELI5 question/answer pairs (instruction-like, well-written text)
Negatives : random English Common Crawl docs from *our own* stage-1 output (language-ID only, unfiltered)
Model     : fastText supervised, word bigrams. Score = P(__label__hq).

  python -m ptdq.quality_fasttext --config ... train   # build data + train -> models/quality_fasttext.bin
  python -m ptdq.quality_fasttext --config ... score   # Ray Data: score every heuristic-passing doc
"""
from __future__ import annotations

import random
import shutil
import re
import time

import numpy as np

from .common import Paths, cli, one_line, write_json

_TOK = re.compile(r"\w+|[^\w\s]")


def prep(text: str, max_chars: int = 10000) -> str:
    """fastText input: lowercased, one line, punctuation split off (DCLM preprocessing, approximately)."""
    return " ".join(_TOK.findall(one_line(text[:max_chars]).lower()))


def positives(cfg: dict) -> list[str]:
    from datasets import load_dataset

    q = cfg["quality"]["fasttext"]
    rng = random.Random(cfg["seed"])
    out = []
    oh = load_dataset("teknium/OpenHermes-2.5", split="train", streaming=True).shuffle(seed=cfg["seed"],
                                                                                         buffer_size=50_000)
    for r in oh:
        conv = r["conversations"]
        out.append("\n".join(t["value"] for t in conv if t["from"] in ("human", "gpt")))
        if len(out) >= q["n_pos_openhermes"]:
            break
    eli = load_dataset("sentence-transformers/eli5", split="train")
    idx = rng.sample(range(len(eli)), min(q["n_pos_eli5"], len(eli)))
    out += [eli[i]["question"] + "\n" + eli[i]["answer"] for i in idx]
    return out


def negatives(cfg: dict, P: Paths) -> list[str]:
    import pyarrow.parquet as pq

    n = cfg["quality"]["fasttext"]["n_neg"]
    files = sorted(P.shards.glob("*.parquet"))
    random.Random(cfg["seed"]).shuffle(files)
    out = []
    for f in files:
        t = pq.read_table(f, columns=["text_raw"]).column(0).drop_null().to_pylist()
        out += t
        if len(out) >= n:
            break
    random.Random(cfg["seed"]).shuffle(out)
    return out[:n]


def train(cfg: dict, P: Paths) -> None:
    import fasttext

    q = cfg["quality"]["fasttext"]
    t0 = time.time()
    pos, neg = positives(cfg), negatives(cfg, P)
    print(f"[fasttext] {len(pos):,} positives, {len(neg):,} negatives ({time.time()-t0:.0f}s)")
    data = [f"__label__hq {prep(x)}" for x in pos] + [f"__label__cc {prep(x)}" for x in neg]
    random.Random(cfg["seed"]).shuffle(data)
    n_val = max(1000, len(data) // 20)
    work = P.quality / "fasttext"
    work.mkdir(parents=True, exist_ok=True)
    (work / "train.txt").write_text("\n".join(data[n_val:]) + "\n")
    (work / "valid.txt").write_text("\n".join(data[:n_val]) + "\n")
    model = fasttext.train_supervised(str(work / "train.txt"), dim=q["dim"], epoch=q["epoch"], lr=q["lr"],
                                      wordNgrams=q["word_ngrams"], minCount=q["min_count"], thread=32,
                                      verbose=0)
    n, prec, _ = model.test(str(work / "valid.txt"))
    out = P.models / f"quality_fasttext_{P.data.name}.bin"
    model.save_model(str(out))
    write_json(P.quality / "fasttext_train.json", {"n_pos": len(pos), "n_neg": len(neg), "val_n": n,
                                                   "val_accuracy": prec, "model": str(out),
                                                   "seconds": round(time.time() - t0, 1)})
    print(f"[fasttext] val accuracy {prec:.4f} on {n:,}; saved {out}")
    (work / "train.txt").unlink()


class Scorer:
    def __init__(self, model_path: str):
        import fasttext

        fasttext.FastText.eprint = lambda *a, **k: None
        self.m = fasttext.load_model(model_path)

    def __call__(self, batch: dict) -> dict:
        labels, probs = self.m.predict([prep(t) for t in batch["text"]], k=2)
        s = [float(p[list(l).index("__label__hq")]) if "__label__hq" in l else 0.0 for l, p in zip(labels, probs)]
        return {"doc_id": batch["doc_id"], "score_ft": np.array(s, dtype=np.float32)}


def score(cfg: dict, P: Paths) -> None:
    import ray

    model = P.models / f"quality_fasttext_{P.data.name}.bin"
    ray.init(ignore_reinit_error=True, include_dashboard=False)
    files = [str(f) for f in sorted(P.shards.glob("*.parquet"))]
    t0 = time.time()
    ds = ray.data.read_parquet(files, columns=["doc_id", "text", "heur_pass"])
    ds = ds.filter(expr="heur_pass")
    ds = ds.map_batches(Scorer, fn_constructor_args=(str(model),), batch_size=2048,
                        concurrency=int(ray.cluster_resources()["CPU"]) - 2,
                        batch_format="numpy")
    out = P.quality / "score_ft"
    shutil.rmtree(out, ignore_errors=True)
    ds.write_parquet(str(out))
    print(f"[fasttext] scored -> {out} ({time.time()-t0:.0f}s)")


def main():
    cfg, P, args = cli("Stage 3a: DCLM fastText quality classifier",
                       lambda ap: ap.add_argument("cmd", choices=["train", "score"]))
    {"train": train, "score": score}[args.cmd](cfg, P)


if __name__ == "__main__":
    main()
