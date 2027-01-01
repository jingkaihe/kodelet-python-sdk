# kodelet-sdk Python SDK

## Project overview

This repository contains `kodelet-sdk`, a Python SDK for authoring Kodelet extensions. It mirrors the TypeScript SDK protocol shape while using Python idioms: asyncio runtime, decorators, Pydantic schemas, and Jinja2 templates.

## Layout

```text
src/kodelet_sdk/      # SDK source
  api.py              # Extension registration/dispatch API
  context.py          # Tool/command/event context helpers
  runtime.py          # stdio JSON-RPC runtime
  workspace_rpc.py    # Dedicated runner-only RPC for web plugins
  schemas.py          # Pydantic/JSON Schema bridge
  service.py          # Web plugin services (JSON-RPC lines over stdio)
  template.py         # Jinja2 rendering helper
  test_harness.py     # In-process extension test harness
examples/            # Runnable example extensions
  changes/            # Tool card, composer button, and panel template
  history/            # Extension that runs in the Kodelet server
  review/             # Review command extension
  workspace/          # Workspace helper/policy extension
tests/               # pytest coverage
.github/workflows/   # GitHub Actions CI
```

## Tooling

Use `uv` for dependency management and command execution. Do not use raw `pip` or ad-hoc virtualenv commands.

Common commands:

```bash
uv sync
uv run -- ruff check
uv run -- ty check
uv run -- pytest -q
uv build
make check
```

Run all gates before considering a change complete:

```bash
uv run -- ruff check && uv run -- ty check && uv run -- pytest -q && uv build
```

Generated build artifacts under `dist/`, virtualenvs, caches, and `__pycache__` should not be committed.

Run the real-host gate with `KODELET_TEST_BINARY=/absolute/path/to/kodelet uv run -- pytest -q -s tests/test_host_integration.py`. It requires Kodelet `0.10.0` or newer (`0.11.0` for direct and service-bound runner RPC) and local `git`, `rg`, and `fd` binaries, uses isolated state and a deterministic local model endpoint (no provider credentials), and stops its daemons on exit. It works in a temporary folder in your home directory, because resuming a session fails under macOS's `/var` link. Without the binary variable, these tests are skipped.

## Releases

Package versions are sourced from `VERSION.txt` via Hatchling dynamic version metadata. Edit `VERSION.txt` manually, commit it, then use the Makefile helper:

```bash
git add VERSION.txt pyproject.toml uv.lock
git commit -m "chore: release v0.1.0"
make release
```

`make release` runs `make check`, creates the `v$(cat VERSION.txt)` tag, and pushes the branch and tag. The tag push triggers `.github/workflows/release.yml`, which publishes to PyPI through trusted publishing/OIDC (`id-token: write`) and uploads artifacts to the GitHub release.

## Coding conventions

- Keep public APIs documented with useful docstrings and parameter descriptions.
- Prefer asyncio-compatible implementations for runtime/context features.
- Use Pydantic for schema validation and JSON Schema generation.
- Use Jinja2 for template rendering.
- Keep examples importable without side effects; guard runtime startup with `if __name__ == "__main__"`.
- Example entrypoints should be executable `kodelet-extension-*` wrappers; keep importable implementation code in adjacent `*_extension.py` files.
- Prefer SDK re-exports in examples (`from kodelet_sdk import BaseModel, Extension, Field, render_template`) so examples are self-contained.
- When adding public functionality, add focused pytest coverage and keep type/lint checks green.
- Keep each Markdown prose paragraph on one source line; do not hard-wrap prose.

## README guidance

Keep `README.md` focused on users of the SDK: quick start, public API shape, examples, and runtime behavior. Put contributor/agent workflow details here in `AGENTS.md` instead of expanding the README.
