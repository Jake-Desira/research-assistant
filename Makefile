PYTHON ?= .venv/bin/python
CI_MODEL_DIR ?= artifacts/rd2/ci
GATE_POLICY ?= per-category

.PHONY: ci lint test validate gate

ci:
	$(MAKE) lint
	$(MAKE) test
	$(MAKE) validate
	$(MAKE) gate

lint:
	$(PYTHON) -m ruff check --select E4,E7,E9,F src tests scripts

test:
	$(PYTHON) -m pytest -q

validate:
	$(PYTHON) scripts/validate_router_data.py

gate:
	$(PYTHON) -m research_assistant.train --split chronological --output-dir $(CI_MODEL_DIR)
	$(PYTHON) scripts/compare_gate_metrics.py --gate $(GATE_POLICY) --model $(CI_MODEL_DIR)/router.joblib