# Contributing

Thanks for considering a contribution to LLM Forge Studio. Bug reports, documentation fixes, tests, and focused feature changes are welcome.

## Set up a development environment

1. Fork the repository on GitHub, then clone your fork:

   ```bash
   git clone https://github.com/<your-account>/llm-forge-studio.git
   cd llm-forge-studio
   git remote add upstream https://github.com/arrehmanrehman28-byte/llm-forge-studio.git
   ```

2. Use Python 3.10 or 3.11 and install the app plus development tools:

   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   python -m pip install -e ".[dev]"
   ```

   For real model training, install a platform-appropriate PyTorch build and then `requirements-training.txt`. See the [README](README.md) for CPU, CUDA, and Colab notes. The lightweight test suite does not download model weights or run real training.

3. Create a focused branch, make your changes, and run the checks:

   ```bash
   git switch -c fix/short-description
   make check
   ```

   If you change the UI or API, start the relevant service and check it manually. Run these in separate terminals if you need both services at once:

   ```bash
   python app.py                 # Terminal 1: http://localhost:7860
   ```

   ```bash
   python backend/server.py      # Terminal 2: http://localhost:8000/docs
   ```

4. Open a pull request with a concise summary, the reason for the change, and the checks you ran. Include screenshots for visible UI changes when practical.

## Project conventions

- Keep changes focused and preserve clear error messages when optional runtimes or hardware are unavailable.
- Do not present demo placeholders, estimates, or training loss as proof of model quality.
- Add or update regression tests for behavior changes; keep heavyweight model downloads and training out of lightweight tests.
- Run `black app.py backend/ tests/` if formatting Python files. Follow the repository's existing conventions where practical.
- Use clear commit messages (for example, `fix: handle empty validation split` or `docs: clarify local setup`).
- Do not commit credentials, private datasets, downloaded weights, checkpoints, or generated exports.

## Repository layout

```text
app.py                    Gradio interface and workflow callbacks
backend/                  training, evaluation, inference, export, and API modules
docs/                     user documentation
examples/                 backend examples and historical dataset samples
tests/                    lightweight regression tests
.github/                  CI workflow and issue templates
```

## Licensing and third-party content

First-party project code is released under the [MIT License](LICENSE). When contributing code, you agree that your contribution may be distributed under that license. For third-party code, model weights, datasets, tokenizers, or other assets, retain attribution and document the applicable terms and access conditions. The project's MIT License does not override third-party licenses or grant rights to redistribute those materials.

## Report a problem

Please use the [GitHub issue tracker](https://github.com/arrehmanrehman28-byte/llm-forge-studio/issues) for bugs and feature requests. Do not post secrets, private data, or non-public vulnerability details in a public issue; see [SECURITY.md](SECURITY.md) for security reports.
