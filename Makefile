# LLM Forge Studio developer and training targets.
SHELL := /bin/bash
.SHELLFLAGS := -e -c
.ONESHELL:
.PHONY: help install install-cpu install-gpu install-dev run run-api run-ui train test export clean docker docker-run colab lint format check

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: install-cpu  ## Install a CPU training environment

install-cpu:  ## Install runtime, CPU PyTorch, and optional ML dependencies
	python -m pip install --upgrade pip
	python -m pip install -r requirements.txt
	python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	python -m pip install -r requirements-training.txt

install-gpu:  ## Install runtime, CUDA 12.1 PyTorch, and optional ML dependencies
	python -m pip install --upgrade pip
	python -m pip install -r requirements.txt
	python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
	python -m pip install -r requirements-training.txt bitsandbytes

install-dev:  ## Install the app and development tools in editable mode
	python -m pip install -e ".[dev]"

run:  ## Run API and UI in separate processes
	@echo "API: http://localhost:8000/docs"
	@echo "UI:  http://localhost:7860"
	@python backend/server.py & python app.py

run-api:  ## Run FastAPI only
	python backend/server.py

run-ui:  ## Run Gradio only
	python app.py

train:  ## Run a real one-epoch LoRA smoke run using the locally cached model
	python - <<-'PY'
	from backend.trainer import train_model
	import os
	config = {
	    "model_id": os.environ.get("MODEL_ID", "HuggingFaceTB/SmolLM2-360M"),
	    "epochs": 1,
	    "batch_size": 1,
	    "grad_accum": 1,
	    "lr": 2e-4,
	    "lora_r": 8,
	    "use_lora": True,
	    "use_qlora": False,
	    "precision": "auto",
	    "optimizer": "adamw_torch",
	    "max_seq_len": 256,
	    "validation_split": 0.1,
	    "local_only": True,
	}
	updates = list(train_model(config, "sample_data.csv"))
	errors = [update["error"] for update in updates if update.get("error")]
	if errors:
	    raise SystemExit("Training failed: " + "; ".join(errors))
	if not any(update.get("finished") for update in updates):
	    raise SystemExit("Training did not report completion")
	print("Real training smoke run completed.")
	PY

test:  ## Run compilation and lightweight UI/API smoke tests
	python -m py_compile app.py desktop_launcher.py backend/*.py examples/*.py tests/*.py
	python -m pytest -q

export:  ## Export SafeTensors from the latest completed checkpoint
	python - <<-'PY'
	import json
	import os
	from backend.exporter import export_model
	info_path = "./checkpoints/final_info.json"
	if not os.path.isfile(info_path):
	    raise SystemExit("Train a model before exporting; no completed run was found.")
	with open(info_path, encoding="utf-8") as file:
	    info = json.load(file)
	result = export_model(
	    {"formats": ["safetensors"]},
	    checkpoint_path=info.get("checkpoint_path", "./checkpoints"),
	    base_model_id=info.get("model_id", "Qwen/Qwen2-0.5B-Instruct"),
	)
	print("\n".join(result.get("logs", [])))
	if any(str(row.get("status", "")).startswith("❌") for row in result.get("results", [])):
	    raise SystemExit("Export failed; review the log above.")
	PY

clean:  ## Remove generated checkpoints, exports, and caches
	rm -rf checkpoints/* exports/* scratch_models/* __pycache__ backend/__pycache__ .gradio/
	mkdir -p checkpoints exports scratch_models

docker:  ## Build the Docker image
	docker build -t llm-forge-studio:latest .

docker-run:  ## Start the Docker Compose services
	docker compose up --build

colab:  ## Print the Colab notebook link
	@echo "Open colab.ipynb in Google Colab and run its setup and launch cells."

lint:  ## Run syntax and whitespace checks
	python -m py_compile app.py desktop_launcher.py backend/*.py examples/*.py tests/*.py
	git diff --check

format:  ## Format the Python sources
	black app.py backend/ tests/

check:  ## Run static compilation, tests, dependency check, and diff check
	python -m py_compile app.py desktop_launcher.py backend/*.py examples/*.py tests/*.py
	python -m pytest -q
	python -m pip check
	git diff --check
