PYTHON := $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || command -v python3)
PYTEST := $(shell [ -x .venv/bin/pytest ] && echo .venv/bin/pytest || (command -v pytest 2>/dev/null || echo "$(PYTHON) -m pytest"))

.PHONY: dev test qa clean

dev:
	$(PYTHON) -m math_fts.cli --help

test:
	$(PYTEST) -v

qa:
	$(PYTHON) -m compileall -q math_fts tests
	$(PYTHON) -m math_fts.cli bench --count 1000

clean:
	find . -maxdepth 4 -type d \( -name __pycache__ -o -name .pytest_cache -o -name "*.egg-info" \) -prune -exec rm -rf {} +
