# LLM Forge Studio

A local-first Gradio workbench for adapting an existing causal language model or experimenting with a small model initialized from scratch. The UI separates model selection, dataset preparation, training, evaluation, playground testing, and export so the path from data to checkpoint is clear.

The interface uses a restrained dark workbench design with a separate tab for each workflow stage.

## Open source and reuse

The first-party LLM Forge Studio source code is released under the **MIT License**; see [`LICENSE`](LICENSE). You may use, modify, and redistribute the code, including commercially, while retaining the required copyright and license notice. Contributions are welcome—see [`CONTRIBUTING.md`](CONTRIBUTING.md).

MIT applies to this repository's code, not to third-party model weights, datasets, tokenizers, generated checkpoints, or dependencies. Those may have separate access, attribution, and use conditions; check their terms before training, sharing, or deploying them.

## Workflows

### Fine-tune an existing model

1. **Base model** — choose a catalog entry or enter a Hugging Face model ID. Check the model card, license, access requirements, and memory needs.
2. **Dataset** — preview a CSV, JSONL, JSON, or TXT file, or enter a Hugging Face dataset ID. A bounded preview report flags empty/unusable rows and duplicate examples, shows recognized text fields, and estimates split counts. Optionally remove case/whitespace-normalized duplicate examples during fine-tuning, tuning, and scratch runs.
3. **Train & fine-tune** — configure LoRA, QLoRA, or full fine-tuning, gradient/sequence optimizations, and optional validation-based early stopping. With validation data, the best checkpoint by validation loss is restored before saving. Training requires the optional ML runtime.
4. **Evaluation** — review loss values actually reported by the Trainer. Loss is a diagnostic, not a measure of task quality; evaluate on separate examples before deployment.
5. **Playground / Export** — test the selected base model or a saved checkpoint, then export formats supported by the installed conversion tools.

### Create a model from scratch

The **From scratch** tab builds a small GPT-2-style causal model from random initialization and can train a tokenizer from a local corpus. This is an experimental learning and research workflow—not a shortcut to a pretrained, general-purpose foundation model. From-scratch training currently accepts a local dataset file.

## Requirements

- Python 3.10 or 3.11 is recommended.
- The lightweight runtime starts the UI and API without installing PyTorch.
- Real training and model inference need a platform-appropriate PyTorch build plus `requirements-training.txt`.
- QLoRA, 8-bit optimizers, and Flash Attention need compatible CUDA hardware and their optional dependencies. Full fine-tuning can require substantially more memory than adapter training.

### Install and launch the UI

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
python app.py                      # http://localhost:7860
```

To install a CPU training stack:

```bash
make install-cpu
```

For NVIDIA CUDA 12.1, use the provided Make target, or install the matching PyTorch build for your system before the optional training dependencies:

```bash
make install-gpu
```

You can also install a platform-specific PyTorch build yourself, then run:

```bash
python -m pip install -r requirements-training.txt
```

CPU training can be slow. A CUDA-capable GPU is required for QLoRA and the listed 8-bit optimizers; use LoRA with `adamw_torch` on CPU. If PyTorch/Transformers are missing, training stops with an explicit runtime error. Playground and batch responses that cannot use a real model are labelled as demo placeholders; they are not model output or evaluation results.

### Start the API (optional)

Run this in a second terminal:

```bash
python backend/server.py             # http://localhost:8000/docs
```

Both services bind to `0.0.0.0` by default. Configure `GRADIO_SERVER_NAME`, `GRADIO_SERVER_PORT`, `LLM_FORGE_API_HOST`, and `LLM_FORGE_API_PORT` to change the bind address or ports.

### Docker

```bash
docker compose up --build
```

The image installs a CPU PyTorch build and the optional training libraries; it can be large. CPU training remains hardware- and model-dependent. See `docker-compose.yml` for exposed services.

## Dataset formats

The loader recognizes common text fields and formats instruction/output pairs as training text:

- **Plain text:** a `text` column or TXT lines.
- **Instruction data:** `instruction`, optional `input`, and `output`.
- **Prompt/completion:** `prompt` and `completion`.
- **Question/answer:** `question` and `answer`.
- CSV, JSONL, JSON, TXT, and Hugging Face dataset IDs are supported by the fine-tuning loader. From-scratch training currently uses local files.

The included `sample_data.csv` is a small workflow check only. It is not large or representative enough to establish useful model quality. Keep a separate copy of source data and review it for quality, privacy, and licensing before training.

## Training records and checkpoints

The trainer streams measured Trainer logs when available and writes run metadata under `checkpoints/`, including the selected model ID, configuration, history, and checkpoint path. Adapter checkpoints are saved separately from the base model. The Playground and exporter use the saved adapter metadata to resolve its original base model where possible.

A run can fail because of missing packages, model access, unsupported architecture, insufficient memory, or an invalid dataset. Read the run log; a failed run is not reported as a completed checkpoint. Install `HF_TOKEN` in the server environment for gated model access or Hugging Face Hub upload, and do not put tokens in source files.

## Export notes

The Export tab requires a real checkpoint. Available formats include SafeTensors, PyTorch weights, GGUF F16/Q4/Q8, ONNX (Optimum required), and an Ollama Modelfile (requires a GGUF file).

- GGUF conversion uses `llama.cpp`'s Hugging Face converter. Q4/Q8 also require a built `llama-quantize` executable; set `LLAMA_CPP_QUANTIZE` if it is not in the usual build path. Without it, Q4/Q8 export reports a clear error instead of mislabelling F16 weights.
- Hub upload requires `HF_TOKEN`, a valid repository ID, permission to publish, and compliance with the base model's license.
- Model size, hardware requirements, output compatibility, and quality depend on the model and selected conversion settings.

## API examples

The FastAPI service exposes `/api/status`, `/api/models`, `/api/generate`, `/api/batch`, and `/api/export`. Interactive API documentation is available at `/docs` after starting the server.

```bash
curl -X POST http://localhost:8000/api/generate \\
  -H 'Content-Type: application/json' \\
  -d '{"prompt":"Summarize this paragraph.","temperature":0.7,"max_tokens":120}'
```

Without an installed ML runtime or usable checkpoint, inference returns an explicitly labelled demo response. Token counts in the API are simple whitespace-based estimates, not tokenizer counts.

## Development checks

```bash
python -m py_compile app.py backend/*.py
python -m pytest -q
python -m pip check
git diff --check
```

Real end-to-end training is not exercised by the smoke suite because it requires downloading a model and installing PyTorch plus the optional ML dependencies.

## Repository map

- `app.py` — Gradio workbench and workflow callbacks.
- `backend/trainer.py` — fine-tuning, metric streaming, and checkpoint persistence.
- `backend/scratch.py` — experimental randomly initialized GPT-2-style training.
- `backend/tuner.py` — Optuna trials and clearly labelled demo fallback.
- `backend/tester.py` — model loading, playground inference, and batch inference.
- `backend/exporter.py` — checkpoint export and artifact listing.
- `backend/server.py` — FastAPI API.
- `tests/test_smoke.py` — lightweight UI/API and workflow regressions.
- `docs/USER_GUIDE.md` — step-by-step usage guide.

For Colab, open `colab.ipynb`; its setup cell pins the runtime's existing PyTorch build while installing the app and optional training dependencies, then launches the Gradio interface.
