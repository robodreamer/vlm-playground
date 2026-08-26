# Contributing

Contributions that make the experiments more reproducible, inspectable, or easier to run
locally are welcome.

## Before opening a change

- Keep model claims tied to a saved report, fixture, or clearly described manual run.
- Distinguish a smoke test from an evaluation and a frame storyboard from native video
  reasoning.
- Do not commit model weights, raw private media, tokens, caches, or generated `artifacts/`.
- Preserve third-party attribution and license boundaries for any sample media.
- Keep optional heavyweight features lazy-loaded where practical.

## Development setup

```bash
uv sync --extra webapp --group dev
uv run ruff check .
uv run pytest
uv build
```

Tests should avoid checkpoint downloads and GPU requirements. Use small deterministic
fixtures and fake runner/detector objects for control-flow behavior. When a change depends
on real inference, include the resolved model ID, quantization/dtype, context, hardware,
prompt, output, and relevant timing in the pull request.

## Pull requests

Keep each pull request focused. Describe the user-visible effect, tests performed, model or
media provenance, and any remaining limitations. Update the README or linked guide when a
command, supported profile, output path, or trust boundary changes.
