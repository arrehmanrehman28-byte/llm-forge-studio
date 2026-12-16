LLM Forge Studio — Windows portable build

Start
-----
Run LLMForgeStudio.exe from this extracted folder. It opens the local interface
in your default browser at http://127.0.0.1:7860. Keep the console window open
while using the app; press Ctrl+C in that window to stop it. Do not move the EXE
out of this folder because it uses the adjacent _internal runtime directory.

Scope
-----
This bundle contains the Gradio UI runtime and sample data. It does not include
PyTorch, Transformers, optional training packages, model weights, or the
separate FastAPI service. Real model training and inference require the Python
installation described in the repository README.

Files and privacy
-----------------
The app binds to 127.0.0.1 and does not create a public Gradio share link.
Checkpoints, exports, and scratch models are saved under
%LOCALAPPDATA%\LLM Forge Studio by default. Set LLM_FORGE_HOME before launch to
choose another writable directory. The bundled sample_data.csv is copied there
on first launch and is not overwritten if you replace it.

Windows may show a SmartScreen warning because this build is not code-signed.
Only use executable bundles from a source you trust. See the included LICENSE
and the repository for third-party dependency terms and notices.
