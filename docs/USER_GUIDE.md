# LLM Forge Studio — User Guide

This guide covers the two model-building paths in the Gradio interface: fine-tuning an existing causal language model, and experimenting with a small model initialized from random weights.

## 1. Install and launch

Install the lightweight app dependencies and launch the UI:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
python app.py
```

Open `http://localhost:7860`. To enable real model training and inference, install a PyTorch build for your platform and then the optional libraries:

```bash
make install-cpu                   # CPU PyTorch; training can be slow
# or, on a supported NVIDIA system:
make install-gpu
```

If you install PyTorch yourself, run `python -m pip install -r requirements-training.txt` afterwards. QLoRA and the 8-bit optimizers require compatible CUDA hardware and optional libraries; a CPU install supports LoRA with `adamw_torch`. Missing training dependencies produce a clear error rather than a fake successful run.

**Strict local-only mode is on by default.** Use a local model folder or a model already in the Hugging Face cache, and upload a local dataset file. This mode blocks Hub dataset access, model downloads, Hub uploads, and automatic `llama.cpp` cloning; Gradio and Hugging Face telemetry are disabled. If you need to acquire weights, turn local-only mode off intentionally, obtain the model, then restore local-only mode before training. Training and inference run on the machine hosting the app. This is an application-level boundary, not a firewall or an offline installer: dependency installation and other host processes are outside it. Colab is hosted by Google; on Colab, “local” means the remote VM, not your PC. Do not expose a public share link for sensitive data.

The API is optional. Start it in a second terminal with `python backend/server.py`; it binds to loopback by default and its interactive docs are at `http://localhost:8000/docs`. The API has no authentication by default. Do not change `LLM_FORGE_API_HOST` to a network-facing address unless you intentionally want other devices to reach it and have secured that access.

## 2. Fine-tune an existing model

### Select a base model

Open **Base model** and select a catalog entry or choose **Custom model ID or local folder**. Enter a repository ID such as `organization/model-name` only when you deliberately allow Hub access, or a local folder such as `./models/my-model` for a fully local workflow. With strict local-only mode on, weights must already be present in that folder or in this machine's Hugging Face cache; a cache miss is reported instead of downloaded. To stage a model before an offline run, you can deliberately download it once in your own environment, for example with `huggingface_hub.snapshot_download(repo_id="organization/model-name")`, then use the returned local directory or the cached repository ID. Check model size before downloading. The app currently trains causal language models. Review the model card separately for supported architecture, license, hardware requirements, and gated access. For gated repositories, authenticate the server environment with Hugging Face only when you intentionally allow online access; never place a token in the UI or source code.

### Load a dataset

Open **Dataset** and upload a local file. This is the supported source while strict local-only mode is on. To use a Hub dataset, deliberately turn local-only mode off at the top of the page, then enter its ID; if both sources are supplied, the local file takes precedence. The preview shows representative rows; the selected source is used for training.

Supported formats and common fields:

| Data shape | Recognized fields |
|---|---|
| Plain text | `text`, or one text line per TXT row |
| Instruction examples | `instruction`, optional `input`, and `output` |
| Prompt/completion | `prompt` and `completion` |
| Question/answer | `question` and `answer` |
| Files / optional online data | CSV, JSONL, JSON, or TXT locally; a Hugging Face dataset ID only when local-only mode is disabled |

The validation slider controls the held-out split when the dataset has enough examples. After loading, the **Dataset quality snapshot** profiles up to the first 100 preview rows: it reports usable/blank examples, duplicate text, recognized field mapping, approximate word lengths, and an estimated preview split. These are not tokenizer counts or a full-dataset audit. The **Remove duplicate examples before training** option drops examples that match after case and whitespace normalization across fine-tuning, hyperparameter trials, and scratch runs; it is opt-in. Use clean, representative examples and keep a separate copy of your source data. The repository's `sample_data.csv` is only for checking the workflow; it is not suitable evidence of model quality.

Dataset previews display up to 100 rows. CSV, JSONL, and TXT previews read incrementally; Hub previews require local-only mode to be disabled. A single-document JSON file must be parsed in full to preview it, so use JSONL for very large files when possible. Training still keeps selected text examples in memory.

For a simpler first run, click **Apply beginner setup** after loading the dataset. It fills the form using the currently selected base model, LoRA, one epoch, batch size 1, and a 512-token limit. It does not start training; review the settings, model requirements, and data rights before clicking **Start training**.

### Configure and run training

In **Train & fine-tune**, choose one of:

- **LoRA adapters** — updates adapter weights while freezing the base model; a common starting point.
- **QLoRA 4-bit** — loads quantized base weights to reduce memory use; requires a compatible CUDA setup and bitsandbytes.
- **Full fine-tuning** — updates all model weights and may need substantially more memory.

Set epochs, per-device batch size, learning rate, validation split, and maximum sequence length. Advanced options include LoRA rank/alpha/dropout, DoRA, rank-stabilized LoRA, packing, precision, optimizer, gradient checkpointing, Flash Attention 2, and NEFTune. Optional early stopping can stop after a chosen number of evaluation epochs without validation-loss improvement. When a validation split is available, the Trainer restores the checkpoint with the best validation loss before saving the final model, even if early stopping is off. A requested option can still fail if the installed library, model architecture, or hardware does not support it.

Click **Start training run** and follow the log. The curve and summary use metrics reported by the Trainer; validation values appear only when a validation split is available. GPU memory is informational and does not guarantee that a particular configuration fits.

A completed run writes checkpoint files and JSON run records under `checkpoints/`. A failed run is not recorded as a completed model. Training can take a long time, and even falling loss does not prove the model is useful.

## 3. Create a model from scratch

Open **From scratch** to initialize a small GPT-2-style model from random weights. Choose a size preset or set custom dimensions, select a tokenizer algorithm, load a local dataset in the **Dataset** tab, and start the run. If you turn off **Train tokenizer from this corpus**, the GPT-2 tokenizer must already be local/cached in strict local-only mode; it will not be downloaded automatically.

This is an experimental educational/research workflow. A randomly initialized model does not inherit the broad capabilities of a pretrained model. Small or narrow datasets are not enough to create a production foundation model. Real runs save under `scratch_models/`; when the optional runtime is unavailable, any fallback is labelled as simulation and does not save a model.

## 4. Evaluation and Playground

The **Evaluation** tab shows the latest completed run's recorded loss history and metadata. Use separate held-out examples for meaningful evaluation. Check task accuracy, factuality, formatting, safety, and failure cases manually; training loss and perplexity alone are not quality scores.

In **Playground**, choose the base model, fine-tuned checkpoint, or from-scratch model and test representative prompts. Fine-tuned adapters use their saved base-model metadata where available. In strict local-only mode, missing runtime, weights, or checkpoints produce an unavailable warning instead of a download or a fake answer. If you deliberately disable local-only mode and the ML runtime is missing, output is an explicitly labelled demo placeholder.

For **Batch prompt evaluation**, upload a CSV with a `prompt`, `text`, `input`, `question`, or `instruction` column. The result includes response mode and measured elapsed time. Strict local-only mode marks missing-runtime/model rows as unavailable and does not substitute demo answers. Demo output is possible only after explicitly disabling local-only mode and should not be treated as a model evaluation.

## 5. Hyperparameter search

The **Hyperparameter search** tab runs short LoRA training trials with Optuna when the optional ML runtime is installed. A search loads up to the first 256 usable examples once and reuses that sample across its trials. CSV, JSONL, and TXT inputs are read incrementally for this bounded sample; Hub input is available only when local-only mode is disabled. A single-document JSON file must still be parsed in full. The objective is based on validation loss when a held-out split is available; otherwise, it uses training loss. Search results are starting points, not guarantees—run and evaluate the chosen settings separately.

If Optuna is missing, the tab can show clearly labelled random demo placeholders. If a real trial fails, the error is shown rather than silently replaced with random results.

## 6. Export a checkpoint

Open **Export** after a real checkpoint has been saved. Available formats include SafeTensors, PyTorch weights, GGUF F16/Q4/Q8, ONNX, and an Ollama Modelfile.

- GGUF conversion uses a local `llama.cpp` checkout (`./llama.cpp` or the directory set in `LLAMA_CPP_DIR`). Strict local-only mode will not clone it. Q4/Q8 also require a built `llama-quantize` executable; configure `LLAMA_CPP_QUANTIZE` if it is not found in a standard build location. F16 conversion does not perform quantization.
- ONNX conversion requires the relevant Optimum/ONNX dependencies.
- The Ollama Modelfile requires an available GGUF artifact.
- Hub upload is disabled in strict local-only mode. If you turn that mode off and explicitly enable publishing, upload requires `HF_TOKEN`, a valid repository ID, publishing permission, and compliance with the model's license.

Check the export log and artifact list. A failed or unavailable conversion should not be treated as a completed export. Output sizes and compatibility depend on the model and target format.

## 7. API

Start the API with:

```bash
python backend/server.py
```

Useful routes include `/api/status`, `/api/models`, `/api/generate`, `/api/batch`, `/api/export`, and `/docs`. API requests default to `local_only: true`; set it to `false` only for an explicit online download/publish workflow. A simple request:

```bash
curl -X POST http://localhost:8000/api/generate \\
  -H 'Content-Type: application/json' \\
  -d '{"prompt":"Summarize this paragraph.","temperature":0.7,"max_tokens":120}'
```

With strict local-only mode enabled (the default), the API returns an unavailable warning if PyTorch/Transformers or the selected local weights are missing; it does not substitute a placeholder answer. A clearly labelled demo placeholder is possible only when you explicitly set `local_only` to `false`. Token usage fields are whitespace-based estimates, not counts from the model tokenizer.

## Troubleshooting

- **Training runtime missing:** install a platform-appropriate PyTorch package and `requirements-training.txt`.
- **Out of memory:** reduce the model size, maximum sequence length, or batch size; use gradient accumulation, LoRA, and a supported quantized setup where appropriate. These adjustments do not guarantee a successful run.
- **Local model/cache miss:** select a valid local model folder or deliberately turn local-only mode off to retrieve permitted weights; check available disk space and the model's license.
- **Gated/private model:** only when online access is intentionally enabled, authenticate the server with Hugging Face and confirm access in the model card.
- **Dataset load error:** verify the file format, column names, and encoding; Hub dataset IDs require local-only mode to be disabled and appropriate access.
- **QLoRA / 8-bit optimizer error:** confirm CUDA availability, supported GPU/software versions, and bitsandbytes installation; use CPU LoRA with `adamw_torch` otherwise.
- **GGUF Q4/Q8 unavailable:** build llama.cpp and set `LLAMA_CPP_QUANTIZE` to the `llama-quantize` binary, or export GGUF F16.

For development checks, run `python -m py_compile app.py backend/*.py`, `python -m pytest -q`, `python -m pip check`, and `git diff --check`.
