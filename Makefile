# Clinical Evidence Assistant -- reproduction pipeline.
#
#   make data         rebuild every corpus from the APIs (~15 min, cached)
#   make retrieval    BM25 runs + the title-leak measurement (~1 min)
#   make abstention   gate, risk-coverage, figures (~1 min)
#   make reports      regenerate tables and plots from existing CSVs
#   make test         154 tests, no network or model downloads
#   make all          data -> retrieval -> abstention -> reports
#
# Dense retrieval is NOT in `make all`: encoding the 39k-document index takes
# hours on CPU. Use `make gpu-export`, run the notebooks on a free Kaggle/Colab
# GPU, then `make gpu-import DIR=~/Downloads/gpu_out`.

PY      ?= python3
CONFIG  ?= configs/t2dm.yaml
LIMIT   ?= 50
MODEL   ?= llama3.2:latest
DIR     ?= $(HOME)/Downloads/gpu_out

.PHONY: all data retrieval abstention reports test clean-reports \
        gpu-export gpu-import rerank-export rerank-import endtoend audit demo

all: data retrieval abstention reports

# --- corpora ---------------------------------------------------------------
data:
	$(PY) -m src.ingest.pubmed --config $(CONFIG)
	$(PY) -m src.ingest.pubmedqa --config $(CONFIG) --fetch-gold-abstracts
	$(PY) -m src.ingest.neighbors --config $(CONFIG)
	$(PY) -m src.ingest.health_canada --config $(CONFIG)

# --- retrieval --------------------------------------------------------------
retrieval:
	$(PY) -m src.eval.run_retrieval --config $(CONFIG) --retriever bm25
	$(PY) -m src.eval.run_retrieval --config $(CONFIG) --retriever bm25 --include-title \
		--note "quantifies PubMedQA title leak"

# Dense + hybrid + rerank, once GPU embeddings have been imported.
dense:
	$(PY) -m src.eval.run_retrieval --config $(CONFIG) --retriever bge-small
	$(PY) -m src.eval.run_retrieval --config $(CONFIG) --retriever medcpt
	$(PY) -m src.eval.run_fusion --runs bm25_notitle bge-small_notitle
	$(PY) -m src.eval.run_fusion --runs bm25_notitle medcpt_notitle

# --- free-GPU bridge --------------------------------------------------------
gpu-export:
	$(PY) -m src.retrieval.gpu_export export --config $(CONFIG)

gpu-import:
	$(PY) -m src.retrieval.gpu_export import --config $(CONFIG) --dir $(DIR)

rerank-export:
	$(PY) -m src.retrieval.gpu_export export-candidates --config $(CONFIG) \
		--runs bm25_notitle --depth 50

rerank-import:
	$(PY) -m src.retrieval.gpu_export import-rerank --config $(CONFIG) --dir $(DIR)

# --- abstention / generation ------------------------------------------------
abstention:
	$(PY) -m src.eval.run_abstention --config $(CONFIG) --run bm25_notitle
	$(PY) -m src.eval.run_abstention --config $(CONFIG) --run bm25_notitle \
		--model gbdt --calibration isotonic

endtoend:
	$(PY) -m src.eval.run_endtoend --config $(CONFIG) --limit $(LIMIT) --model $(MODEL) --resume

audit:
	$(PY) -m src.eval.make_audit build --config $(CONFIG) --n $(LIMIT)
	@echo "Fill in reports/audit_sheet.csv, then: make audit-score"

audit-score:
	$(PY) -m src.eval.make_audit score --config $(CONFIG)

# --- reports / demo ---------------------------------------------------------
reports:
	$(PY) -m src.eval.make_report
	$(PY) -m src.eval.make_plots

demo:
	$(PY) -m app.app --config $(CONFIG) --collection eval

test:
	$(PY) -m pytest tests/ -q

clean-reports:
	rm -f reports/*.png reports/*.csv reports/*.md reports/runs/*.parquet
