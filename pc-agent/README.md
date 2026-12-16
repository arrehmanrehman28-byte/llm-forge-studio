# Forge PC Agent

A local, one-action-at-a-time desktop assistant. The default model runs on your PC; the offline demo needs neither a model nor a network connection. This package is independent of the model-training studio in the parent directory.

## Quick start (Python 3.10+)

```sh
cd pc-agent
python -m venv .venv
. .venv/bin/activate  # PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
python -m unittest discover -s tests -v
forge-agent --demo
```

The demo previews a file creation without writing that file. It does create the workspace directory and local audit log. For an entirely offline demo without installation, set `PYTHONPATH=src` and run `python -m agent.cli --demo` from this directory.

## Connect a model

Copy `config.example.yaml` to `config.yaml` and `.env.example` to `.env`. Install Ollama, start its local service (`ollama serve` if not already running), then:

```sh
ollama pull qwen2.5:7b
forge-agent 'List the files in my workspace'
```

Change `model` to another installed chat model if needed. For a keyless OpenAI-compatible server, set `provider: compatible`, `endpoint` to its API base (including `/v1` if required), and the matching model ID. For OpenRouter use `https://openrouter.ai/api/v1`, your chosen model ID and `MODEL_API_KEY` in `.env`. No automatic remote fallback: remote providers receive the goal, OS metadata and tool schema. Tool results stay local. Network or malformed model responses stop the run.

## Execution and boundaries

`agent/loop.py` observes OS metadata, asks `providers/router.py` for one JSON plan, validates exact fields and types in `safety/`, then reports the tool's actual return or error. There is no unattended multi-step execution. `DRY_RUN=false` enables execution **only after typing YES for that exact call**. Review the arguments rather than trusting the model. Shell uses a fixed Python-version probe on every OS, not a general command interpreter; arbitrary commands, elevation and disk utilities have no execution path.

`tools/filesystem.py` lists/searches immediate filenames, reads up to 8 KiB and creates new UTF-8 files without overwriting. Paths are relative to the configured workspace. Use a **private directory** owned by you, not a shared or concurrently modified tree; path checks are not an OS sandbox. No delete or system-settings tool is provided. `tools/launcher.py` hands approved HTTPS URLs to your default browser; verify destinations yourself.

For optional GUI control install `python -m pip install -e '.[desktop]'`, set `desktop: true`, and use an interactive desktop session. Screen capture creates a new `capture.png`; click uses screen coordinates and type accepts printable ASCII only. Check focus and pointer position before approval. macOS may require Accessibility/Screen Recording permissions; Linux generally requires X11 and screenshot support, and Wayland may restrict input. Headless desktops are not supported. Desktop actions and browser navigation are **not confined to the workspace**. A successful dispatch does not verify the visible desktop outcome.

Run as a normal user, ideally inside a disposable VM. Use a trusted launch directory and configuration. `agent-audit.jsonl` stores full plans and results, potentially including sensitive text and file contents: restrict access and rotate/delete it yourself. Never enter secrets in goals. Experimental software, provided without warranty under the MIT License.

## Local HTTP service

After the model setup above, generate a private token (`python -c "import secrets; print(secrets.token_urlsafe(32))"`) and set `FORGE_API_TOKEN` in `.env`. From this directory run `forge-agent-api` (default port 8765). In a second terminal set `FORGE_API_TOKEN` to the same value and request a preview:

```sh
curl http://127.0.0.1:8765/health
curl -X POST http://127.0.0.1:8765/v1/plans \
  -H "Authorization: Bearer $FORGE_API_TOKEN" -H 'Content-Type: application/json' \
  -d '{"goal":"List workspace files"}'
```

`/health` checks the service, not model availability. A successful plan looks like `{"status":"dry-run","plan":{"tool":"list","args":{}}}`. The service processes one request at a time and accepts only goals, not client-selected providers, paths to configuration, or execution flags. Provider calls and local auditing still occur. No PC tool executes over HTTP, even with `DRY_RUN=false`. Use the interactive CLI for approved actions. Keep this local development service on loopback; do not expose or tunnel it to the internet.
