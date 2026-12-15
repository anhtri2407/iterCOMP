# Project guidelines for agents

- Manage Python and dependencies exclusively with `uv`. Use `pyproject.toml` and `uv.lock` as the sources of truth; run `uv add`, `uv remove`, `uv sync`, and `uv run` as appropriate. Do not invoke `pip`, `python -m pip`, or `uv pip`, and do not introduce a requirements.txt workflow.
- Use Python 3.10–3.12. Run scripts and tests with `uv run`, for example `uv run python -m unittest discover -s tests -v`.
- The default lockfile uses CPU PyTorch on Linux and Windows. Any CUDA setup must be documented and configured explicitly using uv; do not silently replace the locked CPU dependency.
- Never commit `.env`, API credentials, datasets, model caches, or experiment outputs. Do not print credentials when inspecting environment configuration.
- Gemini calls may incur charges and need the user's own key. Do not run paid or large experiments without authorization; validate offline with tests and small local examples where possible.
- Preserve reproducibility: document changes to datasets, models, prompts, filtering, token counting, or metrics. The current implementation is a paper-inspired reproduction, not the authors' official code; `single` is not RECOMP.
