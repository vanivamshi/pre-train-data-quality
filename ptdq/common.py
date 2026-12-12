"""Config loading, paths and small shared helpers."""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | os.PathLike) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if "inherit" in cfg:
        base = load_config(path.parent / cfg.pop("inherit"))
        cfg = _merge(base, cfg)
    return cfg


class Paths:
    def __init__(self, cfg: dict):
        d = Path(cfg["data_dir"])
        self.data = d if d.is_absolute() else ROOT / d
        self.tmp = Path(cfg["tmp_dir"])
        self.models = ROOT / "models"            # shared across configs (lid.176, classifiers)
        self.shards = self.data / "shards"        # per-WET-file docs (parquet)
        self.sigs = self.data / "sigs"            # per-WET-file MinHash signatures (npy)
        self.stats = self.data / "stats"          # per-WET-file funnel counts (json)
        self.examples = self.data / "examples"    # rejected-doc examples per rule (jsonl)
        self.dedup = self.data / "dedup"
        self.quality = self.data / "quality"
        self.arms = Path(cfg["arms_dir"]) if cfg.get("arms_dir") else self.data / "arms"
        self.runs = self.data / "runs"
        self.results = self.data / "results"
        self.reports = ROOT / "reports" / self.data.name

    def mk(self):
        for p in vars(self).values():
            Path(p).mkdir(parents=True, exist_ok=True)
        return self


def cli(desc: str, extra=None) -> tuple[dict, Paths, argparse.Namespace]:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    if extra:
        extra(ap)
    args = ap.parse_args()
    cfg = load_config(args.config)
    return cfg, Paths(cfg).mk(), args


def download(url: str, dest: Path, retries: int = 8, timeout: int = 120) -> Path:
    """Download with exponential backoff (Common Crawl returns 503 'Slow Down' under load)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ptdq-research-pipeline/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            part.rename(dest)
            return dest
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise RuntimeError(f"failed to download {url}: {e}") from e
            time.sleep(min(2 ** attempt, 60) * (0.5 + random.random()))
    return dest


def lid_model_path(paths: Paths, cfg: dict) -> Path:
    p = paths.models / "lid.176.bin"
    if not p.exists():
        download(cfg["langid"]["model_url"], p)
    return p


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.rename(path)


_WS = re.compile(r"\s+")


def one_line(text: str) -> str:
    return _WS.sub(" ", text).strip()
