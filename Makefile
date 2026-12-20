.PHONY: help download download-50m download-500m download-5b typecheck

SIZE ?= 50m
DATA_DIR ?= data/raw

help:
	@echo "Targets:"
	@echo "  download        Download dataset of SIZE (default: $(SIZE)) into DATA_DIR (default: $(DATA_DIR))"
	@echo "  download-50m    Download the 50m dataset"
	@echo "  download-500m   Download the 500m dataset"
	@echo "  download-5b     Download the 5b dataset"
	@echo "  typecheck       Run pyright checks"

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
