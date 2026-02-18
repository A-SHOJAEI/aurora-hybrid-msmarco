PYTHON ?= python
CONFIG ?= configs/smoke.yaml
PYTHONPATH := src

.PHONY: setup data train eval report all clean

setup:
	$(PYTHON) -m pip install -r requirements.txt

data:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m aurora_hybrid_msmarco.cli data --config $(CONFIG)

train:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m aurora_hybrid_msmarco.cli train --config $(CONFIG)

eval:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m aurora_hybrid_msmarco.cli eval --config $(CONFIG)

report:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m aurora_hybrid_msmarco.cli report --config $(CONFIG)

all: data train eval

clean:
	rm -rf data/processed data/hf_cache artifacts/results.json artifacts/report.md artifacts/checkpoints artifacts/training_summary.json
