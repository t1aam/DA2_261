PY ?= $(HOME)/.venvs/dss_vn30/bin/python
DB ?= data/dss_vn30.duckdb
TODAY := $(shell date +%Y-%m-%d)
JEV_STAMP ?= p8
UNIVERSE ?= historical
RUN = env PYTHONPATH=. DSS_UNIVERSE=$(UNIVERSE) $(PY)
CAFF := $(shell command -v caffeinate >/dev/null 2>&1 && echo "caffeinate -is")

.PHONY: migrate test lint data backup export-parquet all report demo backtest-baseline backtest-proposed experiments metrics stats jev-report final-results

migrate:
	$(PY) -m app.db.migrate $(DB)

test:
	$(PY) -m pytest -q tests

lint:
	$(PY) -m ruff check app tests scripts

data:
	$(PY) -m app.data.jobs run_daily

backup:
	mkdir -p backup
	$(PY) -c "import duckdb; duckdb.connect('$(DB)', read_only=True).execute(\"EXPORT DATABASE 'backup/$(TODAY)' (FORMAT PARQUET)\")"

export-parquet:
	mkdir -p data/processed
	$(PY) -c "import duckdb; c=duckdb.connect('$(DB)', read_only=True); c.execute(\"COPY market.prices_daily TO 'data/processed/prices_daily.parquet' (FORMAT PARQUET)\")"

all: migrate data backtest-baseline backtest-proposed experiments report

report: metrics stats jev-report final-results

backtest-baseline:
	$(CAFF) $(RUN) scripts/run_backtest.py baseline

backtest-proposed:
	$(CAFF) $(RUN) scripts/run_backtest.py proposed

experiments:
	$(CAFF) $(RUN) scripts/run_experiments.py --parts periods,ablation,sensitivity,minvar
	$(CAFF) $(RUN) scripts/run_experiments.py --band
	$(RUN) scripts/compare_window.py

metrics:
	$(RUN) -m app.backtest.report --group all

stats:
	$(RUN) scripts/run_stats.py

jev-report:
	$(RUN) scripts/run_jev_backtest.py --stage report --stamp $(JEV_STAMP)

final-results:
	$(RUN) scripts/final_results.py

demo:
	env PYTHONPATH=. $(dir $(PY))streamlit run app/ui/Home.py
