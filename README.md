<div align="center">

# LLM Forge Studio

### A local-first workbench for fine-tuning open-weight language models.

[![CI](https://github.com/arrehmanrehman28-byte/llm-forge-studio/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/arrehmanrehman28-byte/llm-forge-studio/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/arrehmanrehman28-byte/llm-forge-studio)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arrehmanrehman28-byte/llm-forge-studio/blob/main/colab.ipynb)

Build a repeatable workflow for selecting a base model, preparing data, running training, reviewing metrics, testing checkpoints, and exporting artifacts—all from a Gradio UI with a Python backend.

</div>

> **Honest scope:** real model training and inference require a compatible PyTorch runtime, optional ML packages, suitable compute, and model weights. The included six-row `sample_data.csv` is only for checking the workflow. Small from-scratch models are educational experiments, not production foundation models.

## What it includes

- **Fine-tuning:** LoRA, QLoRA 4-bit, and full fine-tuning for supported causal language models.
- **Dataset prep:** local CSV, JSONL, JSON, and TXT by default; optional Hugging Face dataset access only when local-only mode is disabled; bounded quality snapshot and optional duplicate removal.
- **Training controls:** mixed precision, gradient accumulation/checkpointing, sequence packing, supported optimizers, validation-based early stopping, and best-validation-checkpoint restoration.
- **From scratch:** configurable small GPT-2-style models and a tokenizer trained from a local corpus.
- **Evaluation and testing:** recorded Trainer metrics, chat playground, batch prompts, base/checkpoint comparisons, and Optuna search.
- **Export and API:** SafeTensors, PyTorch, GGUF, ONNX/Ollama options where dependencies support them, plus an optional FastAPI service.

Hardware and format support vary. Strict local-only inference reports unavailable runtimes or weights rather than substituting output. If you explicitly disable local-only mode, any demo placeholder is labelled and is not model output or evaluation evidence.

## Quick start: launch the UI

Python 3.10 or 3.11 is recommended (package metadata supports Python 3.9+).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py                      # http://localhost:7860
```

This installs the lightweight UI/API runtime. It does **not** install PyTorch or download model weights.

## Windows portable executable

A native Windows x64 build is created by the [Windows build workflow](.github/workflows/windows-exe.yml) when relevant files change. Branch builds are available as the `LLMForgeStudio-windows-x64` Actions artifact (retained for 30 days). Pushing a version tag such as `v1.0.0` triggers the [Windows release workflow](.github/workflows/windows-release.yml), which builds the ZIP and publishes it to [GitHub Releases](https://github.com/arrehmanrehman28-byte/llm-forge-studio/releases). Extract the ZIP and run `LLMForgeStudio.exe` from inside the extracted folder. The app opens the local UI at `http://127.0.0.1:7860`; keep the console window open while using it. The build is unsigned, so Windows may show a SmartScreen publisher warning.

To build locally on Windows with Python 3.11:

```powershell
py -3.11 -m venv .venv-build
.\.venv-build\Scripts\Activate.ps1
.\packaging\windows\build.ps1
```

The portable build includes the UI runtime and sample data, but does **not** bundle PyTorch, Transformers, training libraries, or model weights. It can launch the interface, but real model training and inference require the Python setup described above. Checkpoints, exports, and scratch models are written to `%LOCALAPPDATA%\LLM Forge Studio`; set `LLM_FORGE_HOME` before launch to use a different writable directory. Keep the extracted bundle together; the `.exe` depends on the adjacent runtime files.

## Enable real training and inference

Install a platform-appropriate PyTorch build and the optional training dependencies. The Makefile provides common setups:

```bash
make install-cpu                   # CPU PyTorch; training may be slow
make install-gpu                   # NVIDIA CUDA 12.1 PyTorch + optional training stack
```

For a different CUDA or accelerator runtime, install its matching PyTorch build first, then install `requirements-training.txt`. QLoRA and the listed 8-bit optimizers need compatible CUDA hardware and optional packages. Full fine-tuning can require substantially more memory than adapter training.

**Strict local-only mode is on by default.** Training, inference, and the user dataset operate on the machine hosting the app, using local data files and model files in a local folder or Hugging Face cache. Hub datasets, model downloads, Hub uploads, and automatic `llama.cpp` clones are blocked in this mode, and Gradio/Hugging Face telemetry is disabled. To use an uncached model, deliberately turn local-only mode off for the download, then turn it back on; the app cannot train from weights that are not present locally. This is an application-level boundary, not a firewall: dependency installation and other host processes are outside it. A Colab runtime or public Gradio link is remote, not your personal computer, so do not use it for data that must stay on your device.

For Google Colab, open [`colab.ipynb`](colab.ipynb). It checks the runtime, refreshes a clean source checkout, pins Colab's existing PyTorch build during setup, and offers an optional timestamped Google Drive backup for generated outputs. Colab executes on Google's servers, so strict local-only mode there means local to that VM—not offline or local to your PC.

> **Colab security:** the UI needs a temporary public Gradio link to reach the Colab runtime. Anyone with the link can interact with the unauthenticated app while the runtime is active. Do not use private data or credentials in a shared session.

## Typical workflow

1. **Base model:** select a catalog model or enter a model ID/local folder; with strict local-only mode on, its weights must already be in the folder or local cache.
2. **Dataset:** preview supported formats. The quality snapshot covers up to the first 100 rows; word counts and split counts are estimates, not tokenizer measurements or a full audit.
3. **Train:** in the Dataset tab, use **Apply beginner setup** to prefill a one-epoch LoRA run with conservative batch/sequence settings, then review and start it yourself. Or customize LoRA, QLoRA, or full fine-tuning settings. Optional deduplication removes examples matching after case/whitespace normalization. Early stopping requires validation data; when validation is available, the best checkpoint by validation loss is restored before saving.
4. **Evaluate:** inspect recorded training signals and use representative held-out prompts. Training loss alone does not establish task quality.
5. **Playground / Export:** test a real checkpoint and export formats supported by the installed conversion tools.

The **From scratch** tab initializes a small model from random weights. It is intended for learning and narrow experiments; it does not inherit the capabilities of a pretrained model.

## Dataset guidance

The fine-tuning loader recognizes common fields:

| Data shape | Fields |
| --- | --- |
| Plain text | `text`, or one text line per TXT row |
| Instruction data | `instruction`, optional `input`, and `output` |
| Prompt/completion | `prompt` and `completion` |
| Question/answer | `question` and `answer` |

Previews show at most 100 rows. CSV, JSONL, and TXT previews read incrementally; Hub preview is available only when strict local-only mode is disabled. A single-document JSON preview still parses the full document, so prefer JSONL for very large files. Training keeps the selected text examples in memory.

Hyperparameter search loads up to the first 256 usable examples once and reuses that sample across trials. CSV, JSONL, and TXT sources are read incrementally for this bounded sample; Hub sources require local-only mode to be disabled. A single-document JSON file must still be parsed in full.

Keep an untouched copy of source data. Review data quality, privacy, provenance, and license terms before training or sharing. The historical corpora in [`examples/datasets/`](examples/datasets/README.md) are retained as format examples; some include outdated or unverified claims. They are not curated training data, benchmarks, or evidence of model quality—review and sanitize them before use.

## Optional API and Docker

Run the API alongside the UI in separate terminals:

```bash
python backend/server.py             # http://localhost:8000/docs
python app.py                        # http://localhost:7860
```

Both services bind to loopback by default; API requests use local-only model access unless an explicit `"local_only": false` is supplied. The API has no authentication by default. Do not expose it to a network without adding an appropriate security boundary.

Or start the Docker Compose services:

```bash
docker compose up --build
```

The local UI and API bind to loopback by default. Docker Compose also publishes both ports on `127.0.0.1` only. To expose a service to other devices, change the bind settings deliberately and protect it with an appropriate network boundary; the app does not provide authentication by default. The Docker image includes a CPU training stack and can be large. See [`docker-compose.yml`](docker-compose.yml) for services and ports.

## Development

```bash
python -m pip install -e ".[dev]"
make check                           # compile, smoke tests, pip check, diff check
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the contribution guide, [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) for step-by-step instructions, and [`SECURITY.md`](SECURITY.md) for vulnerability reporting. Real end-to-end training is not part of the lightweight smoke suite because it requires installing PyTorch and making suitable model weights available locally.

## Open source and licensing

The first-party LLM Forge Studio source code is released under the [MIT License](LICENSE). You may use, modify, and redistribute the code, including commercially, while retaining the license and copyright notice. Contributions are welcome.

The MIT License does not grant rights to third-party model weights, datasets, tokenizers, or dependencies. Check their separate terms, access requirements, and attribution obligations before use or redistribution. Do not commit credentials such as `HF_TOKEN`.

## Repository layout

```text
app.py                    Gradio UI and workflow callbacks
backend/                  training, evaluation, inference, export, and API modules
docs/USER_GUIDE.md        step-by-step user guide
examples/                 runnable examples and illustrative datasets
tests/                    lightweight workflow and API regression tests
colab.ipynb               Colab setup and launch notebook
```
