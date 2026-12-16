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

The API is optional. Start it in a second terminal with `python backend/server.py`; its interactive docs are at `http://localhost:8000/docs`.

## 2. Fine-tune an existing model

### Select a base model

Open **Base model** and select a catalog entry or choose **Custom Hugging Face model ID** and enter a repository ID such as `organization/model-name`. The app currently trains causal language models. Before loading a model, review its model card for supported architecture, license, hardware requirements, and gated access. For gated repositories, authenticate the server environment with Hugging Face rather than placing a token in the UI or source code.

### Load a dataset

Open **Dataset** and either upload a local file or enter a Hub dataset ID. If both are supplied, the local file takes precedence. The preview shows representative rows; the selected source is used for training.

Supported formats and common fields:

| Data shape | Recognized fields |
|---|---|
| Plain text | `text`, or one text line per TXT row |
| Instruction examples | `instruction`, optional `input`, and `output` |
| Prompt/completion | `prompt` and `completion` |
| Question/answer | `question` and `answer` |
| Files / remote data | CSV, JSONL, JSON, TXT, or a Hugging Face dataset ID |

The validation slider controls the held-out split when the dataset has enough examples. After loading, the **Dataset quality snapshot** profiles up to the first 100 preview rows: it reports usable/blank examples, duplicate text, recognized field mapping, approximate word lengths, and an estimated preview split. These are not tokenizer counts or a full-dataset audit. The **Remove duplicate examples before training** option drops examples that match after case and whitespace normalization across fine-tuning, hyperparameter trials, and scratch runs; it is opt-in. Use clean, representative examples and keep a separate copy of your source data. The repository's `sample_data.csv` is only for checking the workflow; it is not suitable evidence of model quality.

Dataset previews display up to 100 rows. A single-document JSON file must be parsed in full to preview it, so use JSONL for very large files when possible. Training still keeps selected text examples in memory.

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

Open **From scratch** to initialize a small GPT-2-style model from random weights. Choose a size preset or set custom dimensions, select a tokenizer algorithm, load a local dataset in the **Dataset** tab, and start the run.

This is an experimental educational/research workflow. A randomly initialized model does not inherit the broad capabilities of a pretrained model. Small or narrow datasets are not enough to create a production foundation model. Real runs save under `scratch_models/`; when the optional runtime is unavailable, any fallback is labelled as simulation and does not save a model.

## 4. Evaluation and Playground

The **Evaluation** tab shows the latest completed run's recorded loss history and metadata. Use separate held-out examples for meaningful evaluation. Check task accuracy, factuality, formatting, safety, and failure cases manually; training loss and perplexity alone are not quality scores.

In **Playground**, choose the base model, fine-tuned checkpoint, or from-scratch model and test representative prompts. Fine-tuned adapters use their saved base-model metadata where available. If the ML runtime, weights, or checkpoint is missing, responses are explicitly labelled as demo placeholders. They are not generated by the selected model.

For **Batch prompt evaluation**, upload a CSV with a `prompt`, `text`, `input`, `question`, or `instruction` column. The result includes response mode and measured elapsed time. Demo output should not be treated as a model evaluation.

## 5. Hyperparameter search

The **Hyperparameter search** tab runs short LoRA training trials with Optuna when the optional ML runtime is installed. A search loads up to the first 256 usable examples once and reuses that sample across its trials. CSV, JSONL, TXT, and Hub inputs are read incrementally for this bounded sample, while a single-document JSON file must still be parsed in full. The objective is based on validation loss when a held-out split is available; otherwise, it uses training loss. Search results are starting points, not guarantees—run and evaluate the chosen settings separately.

If Optuna is missing, the tab can show clearly labelled random demo placeholders. If a real trial fails, the error is shown rather than silently replaced with random results.

## 6. Export a checkpoint

Open **Export** after a real checkpoint has been saved. Available formats include SafeTensors, PyTorch weights, GGUF F16/Q4/Q8, ONNX, and an Ollama Modelfile.

- GGUF conversion uses `llama.cpp`. Q4/Q8 require a built `llama-quantize` executable; configure `LLAMA_CPP_QUANTIZE` if it is not found in a standard build location. F16 conversion does not perform quantization.
- ONNX conversion requires the relevant Optimum/ONNX dependencies.
- The Ollama Modelfile requires an available GGUF artifact.
- Hub upload requires `HF_TOKEN`, a valid repository ID, publishing permission, and compliance with the model's license.

Check the export log and artifact list. A failed or unavailable conversion should not be treated as a completed export. Output sizes and compatibility depend on the model and target format.

## 7. API

Start the API with:

```bash
python backend/server.py
```

Useful routes include `/api/status`, `/api/models`, `/api/generate`, `/api/batch`, `/api/export`, and `/docs`. A simple request:

```bash
curl -X POST http://localhost:8000/api/generate \\
  -H 'Content-Type: application/json' \\
  -d '{"prompt":"Summarize this paragraph.","temperature":0.7,"max_tokens":120}'
```

Without a usable local model, the API returns a clearly labelled demo response. Token usage fields are whitespace-based estimates, not counts from the model tokenizer.

## Troubleshooting

- **Training runtime missing:** install a platform-appropriate PyTorch package and `requirements-training.txt`.
- **Out of memory:** reduce the model size, maximum sequence length, or batch size; use gradient accumulation, LoRA, and a supported quantized setup where appropriate. These adjustments do not guarantee a successful run.
- **Gated/private model:** authenticate the server with Hugging Face and confirm access in the browser/model card.
- **Dataset load error:** verify the file format, column names, encoding, or Hub dataset split and access permissions.
- **QLoRA / 8-bit optimizer error:** confirm CUDA availability, supported GPU/software versions, and bitsandbytes installation; use CPU LoRA with `adamw_torch` otherwise.
- **GGUF Q4/Q8 unavailable:** build llama.cpp and set `LLAMA_CPP_QUANTIZE` to the `llama-quantize` binary, or export GGUF F16.

For development checks, run `python -m py_compile app.py backend/*.py`, `python -m pytest -q`, `python -m pip check`, and `git diff --check`.
