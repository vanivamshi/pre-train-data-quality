"""Stage 7: write-up. Funnel table + chart, per-rule rejection breakdown, filtered-text examples,
dedup cluster examples, classifier score extremes, and the model x benchmark results table.

Output: reports/{data_dir_name}/report.md, funnel.png, funnel.json
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from .common import cli, write_json

BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def funnel(cfg, P):
    import pyarrow.parquet as pq

    stats = [json.loads(f.read_text()) for f in sorted(P.stats.glob("*.json"))]
    stats = [s for s in stats if "records" in s]
    rows = [("Raw WET records", sum(s["records"] for s in stats), None)]
    rows.append((f"English (fastText LID >= {cfg['langid']['threshold']})", sum(s["english"] for s in stats),
                 sum(s["tok_english"] for s in stats)))
    rows.append(("+ Gopher / C4 / FineWeb heuristics", sum(s["heur_pass"] for s in stats),
                 sum(s["tok_heur_pass"] for s in stats)))
    reasons = Counter()
    for s in stats:
        reasons.update(s["reasons"])
    extra = {}
    dd = P.dedup / "dedup.parquet"
    if dd.exists():
        ntok = {}
        for f in sorted(P.shards.glob("*.parquet")):
            t = pq.read_table(f, columns=["doc_id", "n_tok"], filters=[("heur_pass", "==", True)])
            ntok.update(zip(t["doc_id"].to_pylist(), t["n_tok"].to_pylist()))
        d = pq.read_table(dd).to_pandas()
        d["n_tok"] = d.doc_id.map(ntok)
        ex = d[~d.exact_dup]
        rows.append(("+ exact dedup", len(ex), int(ex.n_tok.sum())))
        fz = ex[~ex.fuzzy_dup]
        rows.append(("+ MinHash-LSH fuzzy dedup", len(fz), int(fz.n_tok.sum())))
        kf = cfg["quality"]["keep_frac"]
        for name, sub, col in (("fastText (DCLM)", "score_ft", "score_ft"), ("edu classifier (FineWeb-Edu)",
                                                                             "score_edu", "score_edu")):
            if (P.quality / sub).exists():
                s = pq.read_table(P.quality / sub).to_pandas()
                s = s[s.doc_id.isin(set(fz.doc_id))]
                thr = np.quantile(s[col], 1 - kf)
                k = s[s[col] >= thr]
                rows.append((f"+ top {kf:.0%} by {name}", len(k), int(k.doc_id.map(ntok).sum())))
                extra[sub] = s
    return rows, reasons, extra, len(stats)


def chart(rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r[0] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.55 * len(rows) + 1.4), sharey=True)
    for ax, idx, title, base_i in ((axes[0], 1, "Documents kept", 0), (axes[1], 2, "GPT-2 tokens kept", 1)):
        vals = [r[idx] if r[idx] is not None else np.nan for r in rows]
        base = rows[base_i][idx]
        y = np.arange(len(rows))
        ax.barh(y, vals, height=0.55, color=BLUE, edgecolor="white", linewidth=2)
        for yi, v in zip(y, vals):
            if not np.isnan(v):
                num = f"{v/1e9:.2f}B" if v >= 1e9 else f"{v/1e6:.2f}M" if v >= 1e6 else f"{v/1e3:.1f}k"
                ax.text(v, yi, f"  {num}  ({v/base:.1%})", va="center", ha="left", color=INK, fontsize=9)
        ax.set_title(title + (" (% of raw)" if base_i == 0 else " (% of English)"), color=INK, fontsize=11,
                     loc="left")
        ax.set_xlim(0, np.nanmax(vals) * 1.45)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9, length=0)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1e6:g}M"))
    axes[0].set_yticks(range(len(labels)), labels, color=INK, fontsize=10)
    axes[0].invert_yaxis()  # shared y: invert once, so the funnel reads top-down
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def results_table(cfg, P):
    res = [json.loads(f.read_text()) for f in sorted(P.results.glob("*.json"))]
    if not res:
        return "_No evaluation results yet (run `make train eval`)._\n"
    by_arm = defaultdict(list)
    for r in res:
        by_arm[r["run"].rsplit("_s", 1)[0]].append(r)
    tasks = cfg["eval"]["tasks"]
    order = [a["name"] for a in cfg["arms"] if a["name"] in by_arm]
    base = np.mean([r["avg"] for r in by_arm[order[0]]]) if order else 0
    lines = ["| arm | seeds | " + " | ".join(tasks) + " | **avg** | Δ vs " + order[0] + " |",
             "|---|---|" + "---|" * len(tasks) + "---|---|"]
    for a in order:
        rs = by_arm[a]
        cells = []
        for t in tasks:
            v = [r["tasks"][t]["value"] for r in rs if t in r["tasks"]]
            cells.append(f"{100*np.mean(v):.1f}" if v else "–")
        avgs = [r["avg"] for r in rs]
        sd = f" ± {100*np.std(avgs):.1f}" if len(avgs) > 1 else ""
        lines.append(f"| {a} | {len(rs)} | " + " | ".join(cells) +
                     f" | **{100*np.mean(avgs):.2f}**{sd} | {100*(np.mean(avgs)-base):+.2f} |")
    note = ("\nScores are accuracy ×100 (acc_norm where the harness reports it; WinoGrande acc), 0-shot. "
            "Per-task stderr at this model size is ~1–1.5 points, so average differences below ~0.5 are noise.\n")
    return "\n".join(lines) + "\n" + note


STAGE_PLAIN = {
    "Raw": "every page in the downloaded crawl files",
    "English": "pages a language detector is at least 65% sure are English",
    "+ Gopher": "pages that pass rules for repetitive, spammy, menu-like or too-short text",
    "+ exact": "word-for-word copies removed (one copy kept)",
    "+ MinHash": "near-copies removed, e.g. the same template with a different name (one kept)",
    "+ top 30% by fastText": "the 30% of remaining pages that look most like well-written Q&A / explanations",
    "+ top 30% by edu": "the 30% of remaining pages an AI-trained grader rates most educational",
}
RULE_PLAIN = {
    "fineweb:char_dup_ratio": "too much of the text is repeated lines (menus, footers, product grids)",
    "c4:too_few_sentences": "fewer than 5 real sentences after removing short/boilerplate lines",
    "gopher_rep:dup_line_frac": "more than 30% of lines are duplicates",
    "fineweb:line_punct_ratio": "almost no lines end like a sentence (lists, tables, tag clouds)",
    "gopher_rep:dup_5gram": "the same 5-word phrases repeat over and over",
    "c4:curly_bracket": "contains '{' (usually code or leftover JavaScript/CSS)",
    "fineweb:short_line_ratio": "mostly very short lines (navigation, link lists)",
    "gopher_rep:dup_line_char_frac": "duplicated lines make up >20% of the characters",
    "gopher_q:alpha_words": "fewer than 80% of words contain letters (numbers, symbols, IDs)",
    "c4:lorem_ipsum": "placeholder 'lorem ipsum' text",
}
ARM_PLAIN = {
    "a1_langid": "English only (baseline)", "a2_heuristics": "+ quality rules", "a3_dedup": "+ deduplication",
    "a4_quality_fasttext": "+ fastText quality filter", "a5_quality_edu": "+ educational-quality filter",
}
NOISE = 0.5  # avg-score points; below this, differences between single-seed 125M models are not meaningful


def _fmt_tok(n):
    return f"{n/1e9:g}B" if n >= 1e9 else f"{n/1e6:g}M"


def readme_section(cfg, P, rows, reasons, n_files, title):
    """Plain-language results block, written into README.md between markers."""
    md = [f"### {title}\n",
          f"Input: **{n_files:,} Common Crawl files** from snapshot `{cfg['download']['crawl']}`. "
          f"Model budget: **{_fmt_tok(cfg['train']['tokens'])} tokens per model**, model size {cfg['train']['model']}.\n",
          f"![funnel]({P.reports.relative_to(P.data.parent) / 'funnel.png'})\n",
          "| step | what survives | pages | tokens | % of English tokens |", "|---|---|---:|---:|---:|"]
    for name, d, t in rows:
        plain = next((v for k, v in STAGE_PLAIN.items() if name.startswith(k)), "")
        md.append(f"| {name} | {plain} | {d:,} | {'—' if t is None else f'{t/1e6:,.0f}M'} | "
                  f"{'—' if t is None else f'{t/rows[1][2]:.1%}'} |")
    md.append("\nThe two \"top 30%\" rows are two alternative final filters applied to the same deduplicated pool.\n")
    n_en = rows[1][1]
    top = [(r, c) for r, c in sorted(reasons.items(), key=lambda x: -x[1]) if r not in ("langid", "empty")][:6]
    md += ["**Main reasons English pages were removed** (first rule each page failed):\n",
           "| rule | meaning | % of English pages |", "|---|---|---:|"]
    md += [f"| `{r}` | {RULE_PLAIN.get(r, '')} | {c/n_en:.1%} |" for r, c in top]

    res = [json.loads(f.read_text()) for f in sorted(P.results.glob("*.json"))]
    md.append("")
    if not res:
        md.append("**Benchmark results: not available yet** (models still training). "
                  "This section is rewritten automatically by `make report` when they finish.\n")
        return "\n".join(md)
    by_arm = defaultdict(list)
    for r in res:
        by_arm[r["run"].rsplit("_s", 1)[0]].append(r)
    tasks = cfg["eval"]["tasks"]
    order = [a["name"] for a in cfg["arms"] if a["name"] in by_arm]
    avg = {a: 100 * np.mean([r["avg"] for r in by_arm[a]]) for a in order}
    base = avg[order[0]]
    md += ["**Benchmark results** (zero-shot accuracy %, higher is better; random guessing ≈ 25% on "
           "HellaSwag/ARC/OpenBookQA and 50% on PIQA/WinoGrande, so the chance-level average is ≈ 34):\n",
           "| model trained on | seeds | " + " | ".join(tasks) + " | **average** | vs. baseline |",
           "|---|---|" + "---|" * len(tasks) + "---|---|"]
    for a in order:
        cells = [f"{100*np.mean([r['tasks'][t]['value'] for r in by_arm[a] if t in r['tasks']]):.1f}"
                 for t in tasks]
        d = avg[a] - base
        md.append(f"| {ARM_PLAIN.get(a, a)} (`{a}`) | {len(by_arm[a])} | " + " | ".join(cells) +
                  f" | **{avg[a]:.2f}** | {'—' if a == order[0] else f'{d:+.2f}'} |")
    md += ["", "**What this shows:**\n"]
    at_chance = all(v < 36 for v in avg.values())
    if at_chance:
        md.append("- All models score at chance level (average below 36), so this run "
                  "**cannot tell the datasets apart**. That is expected when models are trained on very few "
                  "tokens: they have not learned enough for the benchmarks to measure anything.")
    for a in order[1:]:
        d = avg[a] - base
        verdict = ("not meaningful: all models are at chance level" if at_chance else
                   "within noise — no measurable difference" if abs(d) < NOISE else
                   "better than the baseline" if d > 0 else "worse than the baseline")
        md.append(f"- {ARM_PLAIN.get(a, a)}: **{d:+.2f}** average points vs. English-only baseline ({verdict}).")
    n_seeds = min(len(v) for v in by_arm.values())
    md.append(f"- Differences under ~{NOISE} points are within run-to-run noise at this model size"
              + (" (only one training seed per dataset so far)." if n_seeds == 1 else f" ({n_seeds} seeds each)."))
    md.append("")
    return "\n".join(md)


def write_readme_section(P, key, text):
    from .common import ROOT

    readme = ROOT / "README.md"
    start, end = f"<!-- RESULTS:{key}:START -->", f"<!-- RESULTS:{key}:END -->"
    s = readme.read_text()
    if start in s and end in s:
        s = s[: s.index(start) + len(start)] + "\n" + text + "\n" + s[s.index(end):]
        readme.write_text(s)
        print(f"[report] updated README section {key}")


def main():
    cfg, P, _ = cli("Stage 7: report")
    P.reports.mkdir(parents=True, exist_ok=True)
    rows, reasons, extra, n_files = funnel(cfg, P)
    chart(rows, P.reports / "funnel.png")
    write_json(P.reports / "funnel.json", [{"stage": r[0], "docs": r[1], "tokens": r[2]} for r in rows])

    md = [f"# Pre-training data quality: {cfg['download']['crawl']}, {n_files} WET files\n",
          "## Funnel\n", "![funnel](funnel.png)\n",
          "| stage | docs | % of previous | tokens | % of English tokens |", "|---|---:|---:|---:|---:|"]
    for i, (name, d, t) in enumerate(rows):
        prev = d if i == 0 else (rows[4][1] if name.startswith("+ top") else rows[i - 1][1])
        md.append(f"| {name} | {d:,} | {d/prev:.1%} | {'' if t is None else f'{t:,}'} | "
                  f"{'' if t is None else f'{t/rows[1][2]:.1%}'} |")
    md.append("\n(quality rows are each relative to the fuzzy-dedup pool; they are alternatives, not sequential)\n")

    md += ["## Why documents were removed (first failing rule)\n", "| rule | docs | % of English |", "|---|---:|---:|"]
    n_en = rows[1][1]
    for r, c in sorted(reasons.items(), key=lambda x: -x[1]):
        if r in ("langid", "empty"):
            continue
        md.append(f"| `{r}` | {c:,} | {c/n_en:.2%} |")
    md.append(f"\nNon-English / low-confidence LID: {reasons['langid']:,} docs; empty: {reasons['empty']:,}.\n")

    md.append("## Examples of filtered text\n")
    seen = set()
    for f in sorted(P.examples.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            e = json.loads(line)
            key = e["reason"].split(":")[0] + ":" + e["reason"].split(":")[1] if ":" in e["reason"] else e["reason"]
            if key in seen or len(seen) >= 14:
                continue
            seen.add(key)
            snippet = e["text"][:500].replace("\n", " ⏎ ").replace("|", "\\|")
            md.append(f"**`{e['reason']}`** — {e['url']}\n\n> {snippet}\n")

    ce = P.dedup / "clusters_examples.jsonl"
    if ce.exists():
        md.append("## Largest near-duplicate clusters (MinHash-LSH)\n")
        for line in ce.read_text().splitlines()[:9]:
            e = json.loads(line)
            md.append(f"- cluster of **{e['cluster_size']}** — {e['url']}: _{e['text'][:160].replace(chr(10), ' ')}_")
        md.append("")
    for name, fn in (("fasttext_train.json", "fastText classifier"), ("edu_train.json", "Edu classifier")):
        p = P.quality / name
        if p.exists():
            md.append(f"**{fn} training:** `{p.read_text().strip()}`\n")

    md += ["## Models trained on each arm (identical architecture and token budget)\n", results_table(cfg, P)]
    (P.reports / "report.md").write_text("\n".join(md))
    key = P.data.name
    title = ("Pilot run (small: tests the pipeline, too few tokens to compare models)" if "pilot" in key
             else "Full run")
    write_readme_section(P, key, readme_section(cfg, P, rows, reasons, n_files, title))
    print(f"[report] wrote {P.reports/'report.md'}")


if __name__ == "__main__":
    main()
