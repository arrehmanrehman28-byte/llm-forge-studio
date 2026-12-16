# Security Policy

## Supported versions

The latest published release is [v1.0.0](https://github.com/arrehmanrehman28-byte/llm-forge-studio/releases/tag/v1.0.0). The project does not promise a fixed support window or security backports for any particular release. Please include the version or commit you are using when reporting a security issue. Fixes may land on the active development branch and be included in a future release.

## Reporting a vulnerability

Please do **not** publish exploit details, credentials, private datasets, or proof-of-concept payloads in a public issue.

If GitHub's private vulnerability reporting is available for this repository, use **Security → Report a vulnerability**. Otherwise, contact the repository owner through the [GitHub profile](https://github.com/arrehmanrehman28-byte) and ask for a private reporting channel before sending technical details.

A useful report includes the affected commit or component, a concise description of impact, and safe reproduction steps. Please allow time to investigate and coordinate a fix before public disclosure; no fixed response-time or disclosure deadline is promised.

## Dependency updates

Dependabot version-update checks are configured weekly for Python packages and GitHub Actions. Security alerts and automated security fixes also depend on the repository's GitHub settings.

## Security guidance for users

- Never commit Hugging Face tokens, API keys, or other credentials. Use environment variables or a local secret manager.
- Review model, dataset, tokenizer, and dependency licenses and provenance before use or redistribution.
- Treat uploaded data and model artifacts as untrusted input, and keep private datasets out of public issues and pull requests.
- Use SafeTensors when the model and toolchain support it; avoid loading untrusted pickle-based checkpoints.
- Isolate workflows that process untrusted files, and keep the application dependencies patched.
