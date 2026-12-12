# Pre-training data quality pipeline.  `make pilot` (~5 GB, ~15 min + smoke training) then `make all`.
CONFIG ?= configs/default.yaml
SEEDS  ?= 0
VENV   := .venv
PY     := $(VENV)/bin/python
export PY

.PHONY: setup extract dedup quality quality-ft quality-edu arms train eval report all pilot pilot-train clean-pilot

setup:
	python3 -m venv $(VENV) --system-site-packages
	$(PY) -m pip install -r requirements.txt

extract:            ## stage 1: download + langid + heuristics + MinHash sigs (Ray Data, CPU, resumable)
	$(PY) -m ptdq.extract --config $(CONFIG)

dedup:              ## stage 2: exact + MinHash-LSH fuzzy dedup
	$(PY) -m ptdq.dedup --config $(CONFIG)

quality-ft:         ## stage 3a: DCLM-style fastText classifier (CPU)
	$(PY) -m ptdq.quality_fasttext --config $(CONFIG) train
	$(PY) -m ptdq.quality_fasttext --config $(CONFIG) score

quality-edu:        ## stage 3b: FineWeb-Edu-style classifier (GPU)
	$(PY) -m ptdq.quality_edu --config $(CONFIG) train
	$(PY) -m ptdq.quality_edu --config $(CONFIG) score

quality: quality-ft quality-edu

arms:               ## stage 4: tokenize each ablation arm to the same token budget
	$(PY) -m ptdq.build_arms --config $(CONFIG)

train:              ## stages 5+6: train + lm-eval every arm x seed, spread over all GPUs
	scripts/train_all.sh $(CONFIG) "$(SEEDS)"

eval:               ## (re-)evaluate any finished run without results
	$(PY) -m ptdq.evaluate --config $(CONFIG) --all

report:             ## stage 7: funnel chart, rule breakdown, examples, results table
	$(PY) -m ptdq.report --config $(CONFIG)

all: extract dedup quality arms train report

pilot:              ## everything on ~80 files, plus a short GPU training smoke test
	$(MAKE) extract dedup quality arms report CONFIG=configs/pilot.yaml

pilot-train:
	scripts/train_all.sh configs/pilot.yaml 0

clean-pilot:
	rm -rf data_pilot /dev/shm/ptdq_arms_pilot reports/data_pilot
