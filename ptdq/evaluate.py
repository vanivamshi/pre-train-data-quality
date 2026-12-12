"""Stage 6 (GPU): zero-shot evaluation with lm-evaluation-harness.

  python -m ptdq.evaluate --config ... --run a1_langid_s0          # one run
  python -m ptdq.evaluate --config ... --all                       # every finished run without results

Writes results/{run}.json with one headline metric per task (acc_norm where the harness reports it, else acc)
and its stderr, plus the raw harness output under results/raw/.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from .common import cli, write_json

METRIC = {"hellaswag": "acc_norm", "arc_easy": "acc_norm", "arc_challenge": "acc_norm", "piqa": "acc_norm",
          "openbookqa": "acc_norm", "winogrande": "acc", "mmlu": "acc", "sciq": "acc_norm", "lambada_openai": "acc"}


def run_one(cfg, P, run: str, device: str = "cuda:0") -> dict:
    ev = cfg["eval"]
    hf = P.runs / run / "hf"
    raw = P.results / "raw" / run
    raw.mkdir(parents=True, exist_ok=True)
    out = {}
    t0 = time.time()
    groups = [(",".join(ev["tasks"]), ev["num_fewshot"])]
    if ev.get("mmlu"):
        groups.append(("mmlu", 5))
    for tasks, shots in groups:
        cmd = [sys.executable, "-m", "lm_eval", "--model", "hf",
               "--model_args", f"pretrained={hf},dtype=bfloat16",
               "--tasks", tasks, "--num_fewshot", str(shots), "--batch_size", str(ev["batch_size"]),
               "--device", device, "--output_path", str(raw), "--seed", "1234"]
        subprocess.run(cmd, check=True, env={**os.environ, "TOKENIZERS_PARALLELISM": "false"})
    for f in sorted(raw.rglob("results_*.json")):
        res = json.loads(f.read_text())["results"]
        for task, r in res.items():
            m = METRIC.get(task)
            if m and f"{m},none" in r:
                out[task] = {"metric": m, "value": r[f"{m},none"], "stderr": r.get(f"{m}_stderr,none")}
    core = [t for t in ev["tasks"] if t in out]
    summary = {"run": run, "tasks": out, "avg": sum(out[t]["value"] for t in core) / max(len(core), 1),
               "avg_tasks": core, "eval_minutes": round((time.time() - t0) / 60, 1)}
    write_json(P.results / f"{run}.json", summary)
    print(f"[eval] {run}: avg={summary['avg']:.4f} " + " ".join(f"{t}={out[t]['value']:.3f}" for t in core))
    return summary


def main():
    def extra(ap):
        ap.add_argument("--run", default=None)
        ap.add_argument("--all", action="store_true")
        ap.add_argument("--device", default="cuda:0")

    cfg, P, args = cli("Stage 6: lm-eval-harness", extra)
    runs = [args.run] if args.run else [d.name for d in sorted(P.runs.iterdir())
                                         if (d / "done.json").exists() and not (P.results / f"{d.name}.json").exists()]
    for r in runs:
        run_one(cfg, P, r, args.device)


if __name__ == "__main__":
    main()
