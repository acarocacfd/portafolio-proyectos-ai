# Contributing

This repository is primarily a personal portfolio, but focused improvements are welcome.

1. Open an issue describing the change.
2. Keep project dependencies isolated in the project's own requirements file.
3. Add deterministic tests for new behavior; do not require Ollama, browser access or model downloads in unit tests.
4. Do not commit private documents, model caches, screenshots containing sensitive data, credentials or generated vector stores.
5. Run `python -m pytest -q` before opening a pull request.
