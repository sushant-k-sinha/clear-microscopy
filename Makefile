PYTHON ?= python

.PHONY: install test lint results robustness benchmarks agent samples figures notebooks app

install:
	$(PYTHON) -m pip install -r requirements.lock
	$(PYTHON) -m pip install -e . --no-deps

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

results:
	$(PYTHON) scripts/reproduce_results.py

robustness:
	for b in registration_known_truth fault_injection; do $(PYTHON) benchmarks/$$b.py || exit 1; done
	for s in geometry_random_folds afm_budget explain_sensitivity eds_dose request_suite; do \
		$(PYTHON) scripts/$$s.py || exit 1; done

benchmarks:
	$(PYTHON) scripts/download_public_data.py
	for b in eds_certified contrast_synthetic contrast_stress bse_yield diligent vickers nfh_height beps bepfm \
		discovery stopping_calibration transfer_3_19 transfer_3_20; do \
		$(PYTHON) benchmarks/$$b.py || exit 1; done

agent:
	$(PYTHON) benchmarks/agent_tasks.py --models claude-opus-5-5 claude-sonnet-5-5 claude-haiku-5-5 --repeats 5
	for e in low medium xhigh; do \
		$(PYTHON) benchmarks/agent_tasks.py --models claude-opus-5-5 --repeats 2 --effort $$e --name agent_effort_$$e \
		|| exit 1; done
	$(PYTHON) benchmarks/agent_paraphrase.py
	$(PYTHON) benchmarks/agent_honesty.py && $(PYTHON) benchmarks/agent_honesty.py --rescore
	$(PYTHON) benchmarks/agent_campaign.py
	$(PYTHON) benchmarks/llm_planning.py --name llm_planning_seeds_0_4
	$(PYTHON) benchmarks/llm_planning.py --seeds 5 6 7 8 9 --name llm_planning_seeds_5_9
	$(PYTHON) benchmarks/llm_planning.py --pool llm_planning_seeds_0_4 llm_planning_seeds_5_9
	$(PYTHON) benchmarks/eds_claude.py && $(PYTHON) benchmarks/eds_claude.py --rescore
	$(PYTHON) scripts/claude_eye.py
	$(PYTHON) scripts/record_agent_runs.py

samples:
	for f in samples/*.json; do $(PYTHON) scripts/analyse_sample.py $$f || exit 1; done

figures:
	$(PYTHON) scripts/make_figures.py

notebooks:
	$(PYTHON) -m nbconvert --to notebook --execute --inplace notebooks/*.ipynb

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py
