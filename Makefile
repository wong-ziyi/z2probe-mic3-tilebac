# make install && make infer-demo && make replay && make test
PYTHON = python
IMAGE ?=
WEIGHTS ?= runs/1_19_v11/checkpoints/v11_ensemble
DEVICE ?= cpu
OUT ?= runs/infer_out
DASHBOARD_INPUT = runs/replay

.PHONY: install test replay infer-demo infer dashboard clean

install:
	$(PYTHON) -m pip install -e ".[test]"

test:
	$(PYTHON) -m pytest -q

# Offline CPU verification of frozen code, manifests, receipts, synthetic geometry, and Explorer (~4 s).
replay:
	$(PYTHON) scripts/tb_1_19_replay.py --out runs/replay --seed 119 && $(PYTHON) scripts/tb_1_19_replay_v11.py --out runs/replay_v11

# Instant zero-PyTorch CPU demo writing overlay.png, contours, morphometry, and summary.json (< 3 s).
infer-demo:
	$(PYTHON) scripts/tb_1_19_infer.py --demo-synthetic --out runs/infer_demo

# Run autonomous inference on a native 4096x4096 TileBac tile (.mrc/.npy/.tif/.png) using fetched weights.
infer:
	@if [ -z "$(IMAGE)" ]; then echo "Usage: make infer IMAGE=/path/to/native_tile.mrc [WEIGHTS=runs/1_19_v11/checkpoints/v11_ensemble] [DEVICE=cpu|cuda] [OUT=runs/infer_out]" >&2; exit 2; fi
	$(PYTHON) scripts/tb_1_19_infer.py --image "$(IMAGE)" --weights "$(WEIGHTS)" --device "$(DEVICE)" --out "$(OUT)"

dashboard:
	mkdir -p docs/dashboard
	$(PYTHON) scripts/build_review_dashboard.py "$(DASHBOARD_INPUT)" -o docs/dashboard/index.html

clean:
	rm -rf build dist .pytest_cache src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
