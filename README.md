# Does cleaning web data make a language model better? A measured answer

Large language models learn from text scraped from the web. Most raw web text is junk: navigation menus,
shop listings, spam and endless copies of the same page. This project:

1. **Builds a cleaning pipeline** that turns raw Common Crawl web pages into a training dataset, in the
   style of the pipelines behind FineWeb, DCLM and RedPajama.
2. **Tests whether the cleaning helps** with a controlled experiment. Identical small language models
   are trained on the **same amount of text** from each stage of the pipeline and scored on standard benchmarks.
   If a cleaning step raises the score, the gain comes from the data, because nothing else changed.

> **Status (2026-12-12):** the pilot run is complete and its results are below. The full run (5,000 files, 2B
> tokens per model) is in progress. Its section fills in automatically when `make report` runs at the end.

---

## Results

### How to read these numbers

| term | meaning |
|---|---|
| **page / document** | one web page's extracted text |
| **token** | the unit models read, about ¾ of a word (GPT-2 tokenizer). "2B tokens" ≈ 1.5 billion words |
| **WET file** | Common Crawl's plain-text dump of ~21,000 web pages (~64 MB compressed) |
| **arm** | one version of the dataset (e.g. "English only", "+ dedup"). One model is trained per arm |
| **benchmark score** | % of multiple-choice questions answered correctly with no examples given ("zero-shot") |
| **average** | mean over the 6 benchmarks. Pure guessing scores ≈ 34 |
| **vs. baseline** | average minus the English-only model's average. **Positive means the cleaning helped** |
| **noise** | retraining the same model with a different random seed moves the average by up to ~0.5 points, so smaller differences mean nothing |

<!-- RESULTS:data:START -->
### Full run

**Not finished yet.** This section is written automatically by `make report` when the full run completes.
<!-- RESULTS:data:END -->

<!-- RESULTS:data_pilot:START -->
### Pilot run (small: tests the pipeline, too few tokens to compare models)

Input: **80 Common Crawl files** from snapshot `CC-MAIN-2026-43`. Model budget: **20M tokens per model**, model size 125m.

![funnel](reports/data_pilot/funnel.png)

| step | what survives | pages | tokens | % of English tokens |
|---|---|---:|---:|---:|
| Raw WET records | every page in the downloaded crawl files | 1,696,895 | — | — |
| English (fastText LID >= 0.65) | pages a language detector is at least 65% sure are English | 593,410 | 970M | 100.0% |
| + Gopher / C4 / FineWeb heuristics | pages that pass rules for repetitive, spammy, menu-like or too-short text | 101,702 | 146M | 15.0% |
| + exact dedup | word-for-word copies removed (one copy kept) | 100,361 | 144M | 14.9% |
| + MinHash-LSH fuzzy dedup | near-copies removed, e.g. the same template with a different name (one kept) | 96,081 | 139M | 14.4% |
| + top 30% by fastText (DCLM) | the 30% of remaining pages that look most like well-written Q&A / explanations | 28,825 | 63M | 6.5% |
| + top 30% by edu classifier (FineWeb-Edu) | the 30% of remaining pages an AI-trained grader rates most educational | 28,825 | 50M | 5.1% |

The two "top 30%" rows are two alternative final filters applied to the same deduplicated pool.

**Main reasons English pages were removed** (first rule each page failed):

| rule | meaning | % of English pages |
|---|---|---:|
| `fineweb:char_dup_ratio` | too much of the text is repeated lines (menus, footers, product grids) | 25.0% |
| `c4:too_few_sentences` | fewer than 5 real sentences after removing short/boilerplate lines | 20.7% |
| `gopher_rep:dup_line_frac` | more than 30% of lines are duplicates | 9.1% |
| `fineweb:line_punct_ratio` | almost no lines end like a sentence (lists, tables, tag clouds) | 7.6% |
| `gopher_rep:dup_5gram` | the same 5-word phrases repeat over and over | 5.7% |
| `c4:curly_bracket` | contains '{' (usually code or leftover JavaScript/CSS) | 3.7% |

**Benchmark results** (zero-shot accuracy %, higher is better; random guessing ≈ 25% on HellaSwag/ARC/OpenBookQA and 50% on PIQA/WinoGrande, so the chance-level average is ≈ 34):

| model trained on | seeds | hellaswag | arc_easy | arc_challenge | piqa | winogrande | openbookqa | **average** | vs. baseline |
|---|---|---|---|---|---|---|---|---|---|
| English only (baseline) (`a1_langid`) | 1 | 26.3 | 25.8 | 26.5 | 50.3 | 50.4 | 27.6 | **34.47** | — |
| + quality rules (`a2_heuristics`) | 1 | 26.0 | 26.1 | 25.3 | 50.2 | 50.3 | 27.6 | **34.24** | -0.22 |
| + deduplication (`a3_dedup`) | 1 | 26.0 | 26.1 | 26.1 | 50.5 | 50.5 | 28.0 | **34.55** | +0.08 |
| + fastText quality filter (`a4_quality_fasttext`) | 1 | 25.9 | 26.3 | 25.4 | 49.5 | 48.5 | 28.0 | **33.95** | -0.52 |
| + educational-quality filter (`a5_quality_edu`) | 1 | 26.1 | 27.1 | 24.7 | 49.7 | 48.1 | 29.0 | **34.10** | -0.36 |

**What this shows:**

- All models score at chance level (average below 36), so this run **cannot tell the datasets apart**. That is expected when models are trained on very few tokens: they have not learned enough for the benchmarks to measure anything.
- + quality rules: **-0.22** average points vs. English-only baseline (not meaningful: all models are at chance level).
- + deduplication: **+0.08** average points vs. English-only baseline (not meaningful: all models are at chance level).
- + fastText quality filter: **-0.52** average points vs. English-only baseline (not meaningful: all models are at chance level).
- + educational-quality filter: **-0.36** average points vs. English-only baseline (not meaningful: all models are at chance level).
- Differences under ~0.5 points are within run-to-run noise at this model size (only one training seed per dataset so far).

<!-- RESULTS:data_pilot:END -->

### Takeaways so far (pilot)

* **Only about 1 in 3 crawled pages is English**, and most English pages are not usable prose.
* **The quality rules remove ~85% of English text**, much more than the 20–50% reported in the FineWeb/RefinedWeb
  papers. The cause is the input format. Common Crawl's WET text keeps every menu, footer and button label, so pages
  look repetitive and get rejected, sometimes along with a good article. FineWeb extracted text from raw HTML
  (trafilatura) partly to avoid this. This pipeline reduces the damage by stripping short boilerplate lines before
  judging a page (`filters.c4_first`). The HTML-extraction route is available as `download.source: warc` for a
  "WET vs. HTML extraction" comparison.
* **Duplicates are rare in a small sample** (~6% removed across 80 files) and become more common as the sample grows.
  The biggest cluster was 478 copies of a "this domain is for sale" parking page.
* **The quality filters prefer longer pages.** Keeping the top 30% of pages keeps 36–45% of the tokens.
* **The pilot models cannot be compared.** At 20M tokens each, every model is still at chance level (~34). The pilot
  only shows that the code runs end to end. The full run trains each model on 100× more text.

A deeper report (every rule, example pages that were removed and why, duplicate clusters, classifier stats) is in
[`reports/data_pilot/report.md`](reports/data_pilot/report.md), and in `reports/data/report.md` for the full run.

---

## How the pipeline works

```
Common Crawl WET files
  │ 1. language ID          fastText lid.176: keep English with confidence ≥ 0.65
  │ 2. quality rules        Gopher (repetition, word stats), C4 (boilerplate lines, "lorem ipsum", code),
  │                         FineWeb (duplicate lines, sentence-like lines). Emails/IPs anonymized
  │ 3. exact dedup          hash of normalized text, keep one copy
  │ 4. fuzzy dedup          MinHash-LSH: 5-word shingles, 112 hashes, 14 bands × 8 rows → clusters of near-copies
  │ 5. quality classifier   (a) DCLM-style fastText: "looks like OpenHermes / ELI5 answers" vs. random web text
  │                         (b) FineWeb-Edu-style: frozen text encoder + head trained on Llama-3 "educational
  │                             value" ratings. Runs on the GPUs. Keep the top 30% of pages
  ▼ 6. tokenize             GPT-2 tokens, same token budget for every arm
train identical 125M GPT models (one per arm) → lm-evaluation-harness → report
```

| arm | trained on |
|---|---|
| `a1_langid` | English pages, otherwise raw: **the baseline** |
| `a2_heuristics` | + quality rules |
| `a3_dedup` | + exact and fuzzy dedup |
| `a4_quality_fasttext` | + top 30% by the fastText classifier |
| `a5_quality_edu` | + top 30% by the educational classifier |

Every model has the same architecture (GPT-2 style, 124M parameters), the same hyperparameters and the same
number of training tokens. Each token is seen once (no repetition). Benchmarks: HellaSwag, ARC-Easy,
ARC-Challenge, PIQA, WinoGrande, OpenBookQA.

## Running it

```bash
make setup                  # venv + dependencies
make pilot                  # 80 files (~5 GB): whole data pipeline + report, ~15 min
make pilot-train            # tiny training run of every arm + benchmarks (checks the GPU path)
make all                    # full run: 5,000 files → 5 models × 2B tokens → benchmarks → report
make train SEEDS="1"        # optional second seed, to measure noise
scripts/run_full.sh         # the full run unattended, logging to logs/
```

Every stage can be run alone and resumed (`make extract | dedup | quality | arms | train | eval | report`).
Settings are in [`configs/default.yaml`](configs/default.yaml), and the pilot overrides them in
[`configs/pilot.yaml`](configs/pilot.yaml).

| code | what it does |
|---|---|
| [`ptdq/extract.py`](ptdq/extract.py) | download → language ID → rules → dedup fingerprints → token counts; one Ray worker per file; raw files deleted after use |
| [`ptdq/text_filters.py`](ptdq/text_filters.py) | the Gopher / C4 / FineWeb rules; records the first rule each page fails |
| [`ptdq/minhash.py`](ptdq/minhash.py) | MinHash-LSH written from scratch (numpy + scipy) |
| [`ptdq/dedup.py`](ptdq/dedup.py) | global exact + fuzzy dedup |
| [`ptdq/quality_fasttext.py`](ptdq/quality_fasttext.py) | DCLM-style classifier: train + score |
| [`ptdq/quality_edu.py`](ptdq/quality_edu.py) | FineWeb-Edu-style classifier on GPU: train + score |
| [`ptdq/build_arms.py`](ptdq/build_arms.py) | builds each arm's token file with an identical budget |
| [`ptdq/train.py`](ptdq/train.py) | trains one model (bf16, torch.compile, resumable) |
| [`ptdq/evaluate.py`](ptdq/evaluate.py) | runs lm-evaluation-harness |
| [`ptdq/report.py`](ptdq/report.py) | funnel chart, tables, examples; rewrites the results sections of this README |

## Hardware used, and how it shaped the setup

* **2× NVIDIA L40S (46 GB):** two models train at once, ~82k tokens/s each. One 2B-token model takes ~7 h, so all
  five take ~20 h. The educational classifier is trained and run on both GPUs.
* **27 CPU cores**, not the 128 that `nproc` reports: the container caps CPU at 27.2 cores. All stages size
  themselves from what Ray detects. Processing 5,000 crawl files takes ~3–4 h.
* **47 GB disk:** crawl files are downloaded, processed and deleted one at a time (~320 GB passes through in total).
  Only the cleaned text is kept (~4.7 MB per crawl file). The token files live in RAM-backed `/dev/shm` and are rebuilt
  with `make arms` after a reboot.
* **Why 5,000 files:** after all filtering, each crawl file yields ~0.55–0.68M tokens for the strictest arms. 2B tokens
  per model therefore needs ≥ 3,650 files, and 5,000 leaves margin.

## Limits to keep in mind

* Models are small (124M parameters, 2B tokens). Benchmark gains at this scale are small in absolute terms (often 1–3 points), and
  some benchmarks (ARC-Challenge, WinoGrande) stay near chance. MMLU is off because it is random at this size.
* One seed per arm by default. Run a second seed before trusting differences under ~1 point.
* The baseline is English text from WET files, which is already a cleaned format (no HTML). The gap to truly raw HTML
  would be larger.

## References

FineWeb (Penedo et al., 2024) and its `datatrove` library · DCLM (Li et al., 2024) · Gopher (Rae et al., 2021) ·
C4 (Raffel et al., 2020) · Lee et al., 2021, *Deduplicating Training Data Makes Language Models Better*.
