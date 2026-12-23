.PHONY: help download download-50m download-500m download-5b typecheck format format-check format-staged

SIZE ?= 50m
DATA_DIR ?= data/raw

help:
	@echo "Targets:"
	@echo "  download        Download dataset of SIZE (default: $(SIZE)) into DATA_DIR (default: $(DATA_DIR))"
	@echo "  download-50m    Download the 50m dataset"
	@echo "  download-500m   Download the 500m dataset"
	@echo "  download-5b     Download the 5b dataset"
	@echo "  typecheck       Run pyright checks"
	@echo "  format          Format all Python files and notebooks with ruff"
	@echo "  format-check    Show files ruff would reformat, without changing them"

download:
	uv run python scripts/download_data.py --size $(SIZE) --local-dir $(DATA_DIR)

download-50m:
	$(MAKE) download SIZE=50m

download-500m:
	$(MAKE) download SIZE=500m

download-5b:
	$(MAKE) download SIZE=5b

typecheck:
	uv run pyright

format:
	uv run ruff format .

format-check:
	uv run ruff format --check .
